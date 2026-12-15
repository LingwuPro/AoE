"""Offline pose diagnostics on simulator dumps.

Run the public AoE teacher on exterior frames. Difference the two projected
endpoints to obtain the camera-delta representation for the existing fitted
inverse-Jacobian metric. This is an in-sample calibration residual in metres.

    python -m canonical_action.eval_sim.score_sim --dump-root runs/dumps \
        --ckpt checkpoints/AoE-Base/aoe_base.pt --out runs/sim_eval.json
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..core import geometry as geo
from ..core.calibrate import (calibrate_anisotropic, calibrate_jacobian,
                              observability_rank, rotation_residuals)
from .dump_io import iter_episodes, read_meta


from ..predict import load_model


def _resize_u8(arr: np.ndarray, hw) -> torch.Tensor:
    """(N,H,W,3) uint8 -> (N,3,hw,hw) float[0,1] on CPU."""
    t = torch.from_numpy(arr).permute(0, 3, 1, 2).float().div_(255.0)
    if t.shape[-2:] != tuple(hw):
        t = F.interpolate(t, size=tuple(hw), mode="bilinear", align_corners=False)
    return t


def build_pairs(dump_root, stride, img_hw, max_pairs_per_ds, seed=0):
    """Collect frame pairs grouped by dataset tag '<env>/<dataset>'."""
    rng = np.random.default_rng(seed)
    buckets = defaultdict(lambda: {"es": [], "ee": [], "arm": [], "hw": [],
                                   "dp": [], "dR": [], "R0": [], "p0": []})
    for path, z in iter_episodes(dump_root):
        meta = read_meta(z)
        tag = f"{meta['env']}/{meta['dataset']}"
        ext = z["ext"]
        ee_pos, ee_rot = z["ee_pos"].astype(np.float64), z["ee_rot"].astype(np.float64)
        T = ext.shape[0]
        ts = list(range(0, T - stride, stride))
        if not ts:
            continue
        b = buckets[tag]
        for t in ts:
            t1 = t + stride
            b["es"].append(ext[t]);   b["ee"].append(ext[t1])
            b["arm"].append(meta["arm"])
            b["hw"].append(ext.shape[1:3])
            b["dp"].append(ee_pos[t1] - ee_pos[t])
            b["dR"].append(ee_rot[t1] @ ee_rot[t].T)
            b["R0"].append(ee_rot[t]); b["p0"].append(ee_pos[t])
    # stack + subsample
    out = {}
    for tag, b in buckets.items():
        n = len(b["dp"])
        if n == 0:
            continue
        idx = np.arange(n)
        if max_pairs_per_ds and n > max_pairs_per_ds:
            idx = rng.choice(n, size=max_pairs_per_ds, replace=False)
        sel = lambda k: np.stack([b[k][i] for i in idx])
        out[tag] = {
            "ext_start": _resize_u8(sel("es"), img_hw),
            "ext_end":   _resize_u8(sel("ee"), img_hw),
            "arm": sel("arm"),
            "hw": sel("hw"),
            "dp": sel("dp").astype(np.float64),
            "dR": sel("dR").astype(np.float64),
            "R0": sel("R0").astype(np.float64),
            "p0": sel("p0").astype(np.float64),
        }
    return out


# --------------------------------------------------------------------------- #
# predict + score
# --------------------------------------------------------------------------- #
@torch.no_grad()
def _predict(model, pack, device, use_proprio, batch=8):
    from aoe_idm.inference import sample_canonical_action
    n = pack["dp"].shape[0]
    dp_pred, rot6_pred = [], []
    for i in range(0, n, batch):
        sl = slice(i, i + batch)
        es = pack["ext_start"][sl].to(device)
        ee = pack["ext_end"][sl].to(device)
        if use_proprio:
            st = np.concatenate(
                [np.stack([geo.rot6d_encode(R) for R in pack["R0"][sl]]),
                 pack["p0"][sl]], axis=1).astype(np.float32)
            st = torch.from_numpy(st).to(device)
        else:
            st = torch.zeros(es.shape[0], 9, device=device)
        state = torch.cat([st, st], dim=1)
        predictions = sample_canonical_action(model, es, ee, state, seed=i).cpu().numpy()
        out = np.stack([
            geo.absuv_to_camera_delta(pair[slot], height, width)
            for pair, slot, (height, width) in zip(predictions, pack["arm"][sl], pack["hw"][sl], strict=True)
        ])
        dp_pred.append(out[:, :3]); rot6_pred.append(out[:, 3:9])
    return np.concatenate(dp_pred), np.concatenate(rot6_pred)


def score(model, packs, device, use_proprio, action_space="base_delta_m"):
    rows = {}
    camera = action_space == "camera_pixel_dz"
    for tag, pack in sorted(packs.items()):
        dp_gt, dR_gt = pack["dp"], pack["dR"]
        dp_pred, rot6_pred = _predict(model, pack, device, use_proprio)
        n = dp_pred.shape[0]

        if camera:
            # camera_pixel_dz: model outputs (du,dv,dz_norm). Restore physical Δp
            # with a fitted constant inverse Jacobian (口径1, physical meters).
            s_iso = float(np.quantile(np.linalg.norm(dp_gt, axis=1), 0.5)) or 1.0
            rmse_b = rot_res = jcond = None
            if n >= 4 and observability_rank(dp_pred) >= 3:
                J_inv, resid_m, jcond = calibrate_jacobian(dp_pred, dp_gt, check_rank=False)
                rmse_b = float(np.sqrt(np.mean(np.sum(
                    (dp_gt - (J_inv @ dp_pred.T).T) ** 2, axis=1))))
                # rotation is still base-frame rot6d; align with identity R (cross-cam
                # rotation handled separately if needed).
                rot_res = float(rotation_residuals(rot6_pred, np.eye(3), dR_gt).mean())
            rows[tag] = {
                "n": int(n),
                "median_motion_m": float(np.median(np.linalg.norm(dp_gt, axis=1))),
                "rmse_Jinv_m": rmse_b,
                "rmse_Jinv_rel_pct": (None if rmse_b is None else
                                      round(rmse_b / max(s_iso, 1e-9) * 100, 1)),
                "jacobian_cond": (None if jcond is None else round(jcond, 1)),
                "dz_var": float(np.var(dp_pred[:, 2])),
                "rot_residual": rot_res,
            }
            b = "n/a" if rmse_b is None else f"{rmse_b*1000:.2f}mm ({rows[tag]['rmse_Jinv_rel_pct']}%)"
            print(f"  {tag:42s} n={n:>6d}  RMSE-Jinv {b}  cond {('n/a' if jcond is None else f'{jcond:.1f}')}  "
                  f"dz_var {rows[tag]['dz_var']:.4f}")
            continue

        # RMSE-A: isotropic self-scale (median ||dp_gt||)
        s_iso = float(np.quantile(np.linalg.norm(dp_gt, axis=1), 0.5)) or 1.0
        dA = dp_pred * s_iso - dp_gt
        rmse_a = float(np.sqrt(np.mean(np.sum(dA * dA, axis=1))))

        # RMSE-B: anisotropic (R,S) alignment residual
        rmse_b = rot_res = None
        s_diag = None
        if n >= 4 and observability_rank(dp_pred) >= 3:
            res = calibrate_anisotropic(dp_pred, dp_gt, check_rank=False)
            resid = dp_gt - (res.S @ res.R @ dp_pred.T).T
            rmse_b = float(np.sqrt(np.mean(np.sum(resid * resid, axis=1))))
            rot_res = float(rotation_residuals(rot6_pred, res.R, dR_gt).mean())
            s_diag = np.round(np.diag(res.S), 5).tolist()

        rows[tag] = {
            "n": int(n),
            "median_motion_m": float(np.median(np.linalg.norm(dp_gt, axis=1))),
            "rmse_A_isoscale_m": rmse_a,
            "rmse_B_aligned_m": rmse_b,
            "rmse_B_rel_pct": (None if rmse_b is None else
                               round(rmse_b / max(s_iso, 1e-9) * 100, 1)),
            "rot_residual": rot_res,
            "S_diag": s_diag,
        }
        b = "n/a" if rmse_b is None else f"{rmse_b*1000:.2f}mm ({rows[tag]['rmse_B_rel_pct']}%)"
        print(f"  {tag:42s} n={n:>6d}  RMSE-A {rmse_a*1000:6.2f}mm  RMSE-B {b}  "
              f"rot {('n/a' if rot_res is None else f'{rot_res:.3f}')}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump-root", required=True, help="dir of per-env npz dumps")
    ap.add_argument("--ckpt", required=True)

    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--img-hw", type=int, default=224)
    ap.add_argument("--max-pairs-per-ds", type=int, default=2000)
    ap.add_argument("--use-proprio", action="store_true",
                    help="feed real EE pose as proprio state (default: zeros, "
                         "matching the cross-embodiment deploy case)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.stride < 1 or args.max_pairs_per_ds < 0 or args.img_hw < 1:
        ap.error("Expected positive image size and stride, and a nonnegative pair limit")
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model, _ = load_model(args.ckpt, device)
    action_space = "camera_pixel_dz"
    hw = (args.img_hw, args.img_hw)

    print(f"[score] reading dumps from {args.dump_root} (stride={args.stride}) ...")
    packs = build_pairs(args.dump_root, args.stride, hw, args.max_pairs_per_ds, args.seed)
    if not packs:
        raise RuntimeError(f"no episodes found under {args.dump_root}")
    print(f"[score] {len(packs)} dataset group(s); proprio={'real' if args.use_proprio else 'zeros'}")
    rows = score(model, packs, device, args.use_proprio, action_space)

    # overall pooled physical RMSE (key differs by action space)
    rk = "rmse_Jinv_m" if action_space == "camera_pixel_dz" else "rmse_B_aligned_m"
    pooled = [v[rk] for v in rows.values() if v.get(rk) is not None]
    summary = {"ckpt": args.ckpt, "stride": args.stride,
               "action_space": action_space,
               "use_proprio": bool(args.use_proprio), "by_dataset": rows,
               f"{rk}_mean": (float(np.mean(pooled)) if pooled else None)}
    print(f"[score] mean physical RMSE across groups = "
          f"{'n/a' if not pooled else f'{np.mean(pooled)*1000:.2f}mm'}")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(summary, indent=2, ensure_ascii=False))
        print(f"[score] wrote {args.out}")


if __name__ == "__main__":
    main()
