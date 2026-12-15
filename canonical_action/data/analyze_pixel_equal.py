"""Quantify how far geometric-px normalization is from true per-sample pixel-equalization.

Claim under test: "if an action delta projects to the same length on the camera,
its normalized ground-truth length is the same" (i.e. GT length is a function of
on-image pixel length alone). Because build_norm uses ONE scalar scale_s per task
(scale_s = unit_px / px_per_m, px_per_m = median dp_px/dp_m), the map dp_m -> a_norm
is an isotropic constant rescale. So the model's GT translation length is

    gt_px := ||a_norm[:3]|| * unit_px = dp_m * px_per_m            (in 'pixel' units)

while the ACTUAL on-image length of that same delta is dp_px = q * dp_m, with the
per-sample projection factor q = dp_px / dp_m varying with depth and direction.

The per-sample pixel-equalization error is therefore

    e := gt_px / dp_px = px_per_m / q = median(q) / q       (ideal == 1).

This script recomputes (dp_m, dp_px) per sample from parquet (same projection as
build_camera_scale, using each task's recorded calibration_camera + transform),
and reports the spread of e plus a scatter of gt_px vs dp_px.

Usage:
    python -m canonical_action.data.analyze_pixel_equal \
        --camera-scale-json <run>/camera_scale.json \
        --norm-dir <run>/norm_px_80 \
        --root /.../DROID-all-aligned /.../AgibotWorld-Beta-all-aligned /.../LET-all-aligned \
        --per-root 5 --max-episodes 30 --out-prefix <run>/pixel_equal
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import lerobot_data as lr
from .build_camera_scale import _project, _decode_positions


def _task_samples(task, cam, transform, max_episodes, stride):
    """Return per-sample (dp_m, dp_px) for one task using its calibrated camera."""
    k_col = f"camera_intrinsics.{cam}"
    e_col = f"camera_extrinsics.{cam}"
    files = lr.episode_parquets(task)[:max_episodes]
    n_arms = max(1, lr.cartesian_width(task) // 6)
    dpm_all, dppx_all = [], []
    for path in files:
        try:
            df = pd.read_parquet(path, columns=[lr.CARTESIAN_KEY, k_col, e_col])
        except Exception:
            continue
        cart = np.stack(df[lr.CARTESIAN_KEY].values).astype(np.float64)
        if len(cart) <= stride:
            continue
        K = np.asarray(df[k_col].iloc[0], dtype=np.float64).reshape(3, 3)
        E = np.asarray(df[e_col].iloc[0], dtype=np.float64).reshape(4, 4)
        if not (np.all(np.isfinite(K)) and np.all(np.isfinite(E))):
            continue
        if abs(K[0, 0]) <= 10 or abs(K[1, 1]) <= 10:
            continue
        try:
            T = E if transform == "extrinsics" else np.linalg.inv(E)
        except np.linalg.LinAlgError:
            continue
        idx = np.arange(0, len(cart) - stride, stride)
        for arm in range(n_arms):
            pos = _decode_positions(cart, arm)
            p0, p1 = pos[idx], pos[idx + stride]
            uv0, z0 = _project(K, T, p0)
            uv1, z1 = _project(K, T, p1)
            dp_m = np.linalg.norm(p1 - p0, axis=1)
            dp_px = np.linalg.norm(uv1 - uv0, axis=1)
            m = (
                np.isfinite(dp_px) & np.isfinite(dp_m)
                & (dp_m > 1e-5) & (dp_px > 0.05) & (dp_px < 500.0)
                & (z0 > 1e-4) & (z1 > 1e-4)
            )
            dpm_all.append(dp_m[m])
            dppx_all.append(dp_px[m])
    if not dpm_all:
        return np.zeros(0), np.zeros(0)
    return np.concatenate(dpm_all), np.concatenate(dppx_all)


def _q(a, p):
    return float(np.quantile(a, p)) if len(a) else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera-scale-json", required=True)
    ap.add_argument("--norm-dir", required=True)
    ap.add_argument("--root", nargs="+", required=True)
    ap.add_argument("--tasks", nargs="*", default=None, help="explicit task.name subset")
    ap.add_argument("--per-root", type=int, default=5, help="tasks sampled per root if --tasks unset")
    ap.add_argument("--max-episodes", type=int, default=30)
    ap.add_argument("--stride", type=int, default=None, help="default: stride from camera_scale.json")
    ap.add_argument("--unit-px", type=float, default=80.0)
    ap.add_argument("--out-prefix", default=None)
    args = ap.parse_args()

    cam_manifest = json.loads(Path(args.camera_scale_json).read_text())
    cam_tasks = cam_manifest.get("tasks", {})
    stride = args.stride if args.stride is not None else int(cam_manifest.get("stride", 5))
    norm_dir = Path(args.norm_dir)

    # ---- select tasks ----
    selected = []  # (TaskRef, cam, transform, scale_s)
    for root in args.root:
        found = lr.find_tasks(root)
        if args.tasks:
            found = [t for t in found if t.name in set(args.tasks)]
        kept = 0
        for t in found:
            if t.name not in cam_tasks:
                continue
            njson = norm_dir / f"{t.name}.json"
            if not njson.exists():
                continue
            scale_s = float(json.loads(njson.read_text())["scale_s"])
            entry = cam_tasks[t.name]
            selected.append((t, entry["calibration_camera"], entry["transform"], scale_s))
            kept += 1
            if not args.tasks and kept >= args.per_root:
                break

    print(f"selected {len(selected)} task(s); stride={stride} unit_px={args.unit_px:g} "
          f"max_episodes={args.max_episodes}\n")
    header = (f"{'task':52s} {'n':>7s} {'dp_px_p50':>9s} {'gt_px_p50':>9s} "
              f"{'e_p10':>6s} {'e_p50':>6s} {'e_p90':>6s} {'spread':>7s} {'in±25%':>7s}")
    print(header)
    print("-" * len(header))

    rows = []
    pooled_e, pooled_dppx, pooled_gtpx, pooled_root = [], [], [], []
    for t, cam, transform, scale_s in selected:
        dp_m, dp_px = _task_samples(t, cam, transform, args.max_episodes, stride)
        if len(dp_m) < 50:
            print(f"{t.name:52s} {len(dp_m):>7d}  (too few samples)")
            continue
        gt_px = (dp_m / scale_s) * args.unit_px      # model GT length, in pixel units
        e = gt_px / dp_px                            # ideal == 1
        in25 = float(np.mean((e >= 0.8) & (e <= 1.25)))
        spread = _q(e, 0.9) / _q(e, 0.1)
        row = {
            "task": t.name, "root": t.embodiment, "n": int(len(dp_m)),
            "dp_px_p50": _q(dp_px, 0.5), "gt_px_p50": _q(gt_px, 0.5),
            "e_p10": _q(e, 0.1), "e_p50": _q(e, 0.5), "e_p90": _q(e, 0.9),
            "e_spread_p90_p10": spread, "frac_in_25pct": in25,
        }
        rows.append(row)
        pooled_e.append(e); pooled_dppx.append(dp_px); pooled_gtpx.append(gt_px)
        pooled_root.append(np.full(len(e), t.embodiment))
        print(f"{t.name:52s} {row['n']:>7d} {row['dp_px_p50']:>9.1f} {row['gt_px_p50']:>9.1f} "
              f"{row['e_p10']:>6.2f} {row['e_p50']:>6.2f} {row['e_p90']:>6.2f} "
              f"{spread:>7.1f} {in25*100:>6.1f}%")

    if not rows:
        print("\nno usable tasks.")
        return

    e = np.concatenate(pooled_e)
    dppx = np.concatenate(pooled_dppx)
    gtpx = np.concatenate(pooled_gtpx)
    roots = np.concatenate(pooled_root)
    # rank correlation between GT length and actual pixel length (log space)
    lr_p = np.corrcoef(np.log(gtpx), np.log(dppx))[0, 1]

    print("\n================= POOLED (all selected samples) =================")
    print(f"N samples                : {len(e)}")
    print(f"e = gt_px/dp_px ideal 1  : p10={_q(e,0.1):.2f}  p50={_q(e,0.5):.2f}  "
          f"p90={_q(e,0.9):.2f}  p90/p10={_q(e,0.9)/_q(e,0.1):.1f}x")
    print(f"|log2(e)| median         : {float(np.median(np.abs(np.log2(e)))):.2f}  "
          f"(0 = perfect; 1 = off by 2x)")
    print(f"frac within +-25%        : {float(np.mean((e>=0.8)&(e<=1.25)))*100:.1f}%")
    print(f"corr(log gt_px,log dp_px): {lr_p:.3f}  "
          f"(1.0 only if GT length determines pixel length)")

    summary = {
        "params": {"stride": stride, "unit_px": args.unit_px,
                   "max_episodes": args.max_episodes, "n_tasks": len(rows)},
        "per_task": rows,
        "pooled": {
            "n": int(len(e)),
            "e_p10": _q(e, 0.1), "e_p50": _q(e, 0.5), "e_p90": _q(e, 0.9),
            "e_spread_p90_p10": _q(e, 0.9) / _q(e, 0.1),
            "abs_log2_e_median": float(np.median(np.abs(np.log2(e)))),
            "frac_in_25pct": float(np.mean((e >= 0.8) & (e <= 1.25))),
            "corr_loggt_logpx": float(lr_p),
        },
    }
    if args.out_prefix:
        Path(args.out_prefix).parent.mkdir(parents=True, exist_ok=True)
        Path(f"{args.out_prefix}.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
        np.savez_compressed(f"{args.out_prefix}_pooled.npz", e=e, dppx=dppx, gtpx=gtpx, roots=roots)
        print(f"\nwrote summary -> {args.out_prefix}.json")
        print(f"wrote arrays  -> {args.out_prefix}_pooled.npz")
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(1, 2, figsize=(13, 5.5))
            # left: gt_px vs dp_px, colored by dataset
            for rt in sorted(set(roots.tolist())):
                m = roots == rt
                ax[0].scatter(dppx[m], gtpx[m], s=2, alpha=0.15, label=rt)
            lim = [max(1e-1, min(dppx.min(), gtpx.min())), max(dppx.max(), gtpx.max())]
            ax[0].plot(lim, lim, "k--", lw=1, label="ideal gt_px = dp_px")
            ax[0].set_xscale("log"); ax[0].set_yscale("log")
            ax[0].set_xlabel("actual on-image length dp_px (pixels)")
            ax[0].set_ylabel("GT length ||a_norm[:3]||*unit_px (pixels)")
            ax[0].set_title("per-sample: GT vs actual pixel length")
            leg = ax[0].legend(markerscale=4, fontsize=8);
            for lh in leg.legend_handles: lh.set_alpha(1)
            # right: histogram of e
            ax[1].hist(np.log2(e), bins=120, color="steelblue")
            ax[1].axvline(0, color="k", ls="--", lw=1, label="ideal (e=1)")
            ax[1].set_xlabel("log2(e),  e = GT_px / dp_px"); ax[1].set_ylabel("count")
            ax[1].set_title("per-sample pixel-equalization error")
            ax[1].legend(fontsize=8)
            fig.tight_layout()
            fig.savefig(f"{args.out_prefix}.png", dpi=120)
            print(f"wrote scatter   -> {args.out_prefix}.png")
        except Exception as ex:
            print(f"(plot skipped: {ex})")


if __name__ == "__main__":
    main()
