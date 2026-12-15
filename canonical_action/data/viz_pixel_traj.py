"""Visualize the camera_pixel_dz action label that training/eval actually feeds the model.

For each sampled (episode, t0, t1) pair from a raw LeRobot dataset we:
  1. AUTO-PICK the exterior camera that actually SEES the end-effector. The pipeline's
     own _resolve_ext_calib only checks "EE in front of camera" (z>0) and picks the
     camera by candidate-list order -- it does NOT check whether the EE projects
     INSIDE the image (FOV). On multi-exterior datasets (e.g. DROID ext1/ext2) that
     silently picks the wrong camera, so the projected EE flies off-frame and the
     camera_pixel_dz (du,dv) label is garbage. Here we score every exterior camera by
     the fraction of the EE trajectory that lands in-frame and use the best one.
  2. project the EE world xyz across the whole [t0..t1] window -> a pixel polyline,
  3. overlay frame_start and frame_end and draw:
       - the EE pixel trajectory as a connected line (gripper displacement path),
       - large start (cyan) / end (yellow) coordinate markers,
       - a depth-change vector at the end pixel (red=away / blue=toward camera),
       - the (du,dv,dz_norm) action[:3] the model is fed (unit "1" == unit_px px).

Run (PyAV, pandas, Matplotlib):
  python -m canonical_action.data.viz_pixel_traj \
      --roots <DROID> <AgiBot> <LET> \
      --per-dataset 8 --leaves-per-root 2 --stride 5 \
      --out canonical_action/out/viz_pixel_traj
Knobs: --traj-window N draws the EE path over [t0, t0+N] (>=stride) for a visible
line even when per-stride motion is sub-pixel.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ..core import geometry as geo
from .lerobot_eval import _state_xyz_idx
from .video_dataset_fast import _pyav_decode_needed


def _img_hw(ds_dir: str, cam_key: str) -> tuple[int, int]:
    """Native (H, W) of the camera video, so projected pixels line up with the frame."""
    try:
        feats = json.load(open(os.path.join(ds_dir, "meta", "info.json")))["features"]
        sh = feats[cam_key]["shape"]  # [H, W, 3]
        return int(sh[0]), int(sh[1])
    except Exception:
        return 480, 640


def _exterior_cams(feats: dict) -> list[str]:
    """All cameras that carry K/E and are not a wrist/hand cam (-> exterior candidates)."""
    out = []
    for k in feats:
        if not k.startswith("camera_intrinsics."):
            continue
        suf = k.split("camera_intrinsics.")[-1]
        if any(w in suf.lower() for w in ("wrist", "hand", "eye_in_hand")):
            continue
        img = f"observation.images.{suf}"
        if img in feats:
            out.append(suf)
    return out


def _best_ext_cam(ds_dir: str, feats: dict, xyz: list[int], stride: int, max_eps: int = 6):
    """Pick (cam_suffix, K, E_world2cam, in_frame_frac) maximizing the fraction of the
    EE trajectory that projects INSIDE the image. This is the fix for the camera-
    selection bug: choose the camera that actually sees the gripper, not list order."""
    parquets = sorted(glob.glob(os.path.join(ds_dir, "data", "chunk-*", "episode_*.parquet")))[:max_eps]
    cams = _exterior_cams(feats)
    best = None
    for suf in cams:
        H, W = _img_hw(ds_dir, f"observation.images.{suf}")
        k_col, e_col = f"camera_intrinsics.{suf}", f"camera_extrinsics.{suf}"
        # accumulate EE pts + first valid K/E across a few episodes
        K = E = None
        pts = []
        for pq in parquets:
            try:
                df = pd.read_parquet(pq, columns=["observation.state", k_col, e_col])
            except Exception:
                continue
            if k_col not in df.columns or len(df) == 0:
                continue
            Kt = np.asarray(df[k_col].iloc[0], dtype=np.float64).reshape(3, 3)
            Et = np.asarray(df[e_col].iloc[0], dtype=np.float64).reshape(4, 4)
            if not (np.all(np.isfinite(Kt)) and np.all(np.isfinite(Et))) or abs(Kt[0, 0]) <= 10:
                continue
            K, E = Kt, Et
            st = np.stack(df["observation.state"].values).astype(np.float64)
            pts.append(st[:: max(1, stride), xyz])
        if K is None or not pts:
            continue
        pts = np.concatenate(pts, 0)
        # try both extrinsics directions; score in-frame fraction
        bestdir = (-1.0, None)
        for E_try in (E, geo.se3_inverse(E)):
            uvw = (K @ (E_try @ np.c_[pts, np.ones(len(pts))].T)[:3])
            z = uvw[2]
            valid = z > 1e-3
            uv = np.full((len(pts), 2), -1e9)
            uv[valid] = (uvw[:2, valid] / z[valid]).T
            inb = ((uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H) & valid).mean()
            if inb > bestdir[0]:
                bestdir = (inb, E_try)
        if best is None or bestdir[0] > best[3]:
            best = (suf, K, bestdir[1], bestdir[0])
    return best  # (suf, K, E, in_frame_frac) or None


def _find_datasets(root: str) -> list[str]:
    hits = glob.glob(os.path.join(root, "**", "meta", "info.json"), recursive=True)
    return sorted(os.path.dirname(os.path.dirname(p)) for p in hits)


def _draw_panel(ax, blend, path_uv, du, dv, dz_norm, dz_m, in_frac, title):
    """path_uv: (M,2) projected EE pixels over [t0..t1]. First=start, last=end."""
    H, W = blend.shape[:2]
    ax.imshow(blend)
    us, vs = path_uv[0]
    ue, ve = path_uv[-1]
    # EE displacement trajectory: connected polyline through all intermediate frames,
    # colored by time (dark->bright) so direction is readable even for small motion.
    ax.plot(path_uv[:, 0], path_uv[:, 1], "-", color="lime", lw=2.2, zorder=3, alpha=0.9)
    if len(path_uv) > 2:
        ax.scatter(path_uv[:, 0], path_uv[:, 1], c=np.arange(len(path_uv)),
                   cmap="autumn", s=12, zorder=4)
    # arrow head on the start->end direction
    if np.hypot(ue - us, ve - vs) > 1.0:
        ax.annotate("", xy=(ue, ve), xytext=(us, vs),
                    arrowprops=dict(arrowstyle="-|>", color="lime", lw=2.2, mutation_scale=20),
                    zorder=3)
    # large coordinate markers
    ax.plot([us], [vs], "o", color="cyan", ms=14, mec="k", mew=1.6, zorder=5)    # start coord
    ax.plot([ue], [ve], "s", color="yellow", ms=12, mec="k", mew=1.6, zorder=5)  # end coord
    # depth-change vector at end pixel: red=away(+dz) / blue=toward(-dz)
    dz_col = "red" if dz_norm >= 0 else "deepskyblue"
    dlen = float(np.clip(abs(dz_norm), 0, 3.0)) * 26.0 + 8.0
    dsign = 1.0 if dz_norm >= 0 else -1.0
    ax.annotate("", xy=(ue, ve - dsign * dlen), xytext=(ue, ve),
                arrowprops=dict(arrowstyle="-|>", color=dz_col, lw=2.6, mutation_scale=20),
                zorder=6)
    txt = (f"du={du:+.2f} dv={dv:+.2f}\n"
           f"dz_norm={dz_norm:+.2f} (dz={dz_m*100:+.1f}cm)\n"
           f"{'AWAY' if dz_norm>=0 else 'TOWARD'} camera")
    ax.text(0.02, 0.98, txt, transform=ax.transAxes, va="top", ha="left",
            fontsize=8, color="white",
            bbox=dict(facecolor="black", alpha=0.55, pad=2, edgecolor="none"))
    ax.set_title(title, fontsize=8)
    ax.set_xlim(0, W); ax.set_ylim(H, 0)
    ax.set_xticks([]); ax.set_yticks([])


def visualize_dataset(ds_dir: str, n: int, stride: int, unit_px: float,
                      z_scale_coef: float, out_dir: Path, rng: np.random.Generator,
                      traj_window: int = 0):
    name = os.path.basename(ds_dir.rstrip("/"))
    try:
        feats = json.load(open(os.path.join(ds_dir, "meta", "info.json")))["features"]
    except Exception as e:
        print(f"[skip] {name}: no info.json ({e})"); return
    xyz = _state_xyz_idx(ds_dir)
    if xyz is None:
        print(f"[skip] {name}: no eef xyz in state"); return
    pick = _best_ext_cam(ds_dir, feats, xyz, stride)
    if pick is None:
        print(f"[skip] {name}: no exterior K/E"); return
    suf, K, E, in_frac = pick
    ext_cam = f"observation.images.{suf}"
    H, W = _img_hw(ds_dir, ext_cam)
    f_eff = float(np.sqrt(abs(K[0, 0] * K[1, 1])))
    win = max(stride, traj_window)

    parquets = sorted(glob.glob(os.path.join(ds_dir, "data", "chunk-*", "episode_*.parquet")))
    rng.shuffle(parquets)

    panels = []
    for pq in parquets:
        if len(panels) >= n:
            break
        ep = int(os.path.basename(pq).split("_")[-1].split(".")[0])
        vids = glob.glob(os.path.join(ds_dir, "videos", "chunk-*", ext_cam, f"episode_{ep:06d}.mp4"))
        if not vids:
            continue
        try:
            state = np.stack(pd.read_parquet(pq, columns=["observation.state"])
                             ["observation.state"].values).astype(np.float64)
        except Exception:
            continue
        T = len(state)
        if T <= win + 1:
            continue
        t0 = int(rng.integers(0, T - win))          # arbitrary interior pair, not start/end
        t1 = t0 + stride                            # the LABELLED pair (model's du,dv,dz)
        tw = t0 + win                               # window end for the visible polyline
        # project the EE path over [t0 .. tw]
        path_uv = []
        for t in range(t0, tw + 1):
            (u, v), z = geo.project_point(K, E, state[t, xyz])
            if z <= 1e-6:
                path_uv = []
                break
            path_uv.append((u, v))
        if not path_uv:
            continue
        path_uv = np.array(path_uv)
        (us, vs), z_s = geo.project_point(K, E, state[t0, xyz])
        (ue, ve), z_e = geo.project_point(K, E, state[t1, xyz])
        frames = _pyav_decode_needed(vids[0], {t0, t1}, (H, W))
        if t0 not in frames or t1 not in frames:
            continue
        blend = (0.5 * frames[t0].astype(np.float32) + 0.5 * frames[t1].astype(np.float32)).astype(np.uint8)
        z_ref = 0.5 * (z_s + z_e)
        du = (ue - us) / unit_px
        dv = (ve - vs) / unit_px
        dz_norm = (z_e - z_s) * (f_eff / z_ref) / unit_px * z_scale_coef
        # the visible polyline spans [t0..tw]; the labelled segment is its first stride+1 pts
        panels.append(dict(blend=blend, path_uv=path_uv[: stride + 1] if win > stride else path_uv,
                           du=du, dv=dv, dz_norm=dz_norm, dz_m=(z_e - z_s), in_frac=in_frac,
                           title=f"ep{ep} t{t0}->{t1}"))

    if not panels:
        print(f"[skip] {name}: no usable panels"); return

    cols = min(4, len(panels))
    rows = (len(panels) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.4, rows * 3.0), squeeze=False)
    for i, p in enumerate(panels):
        _draw_panel(axes[i // cols][i % cols], **p)
    for j in range(len(panels), rows * cols):
        axes[j // cols][j % cols].axis("off")
    fig.suptitle(f"{name}  cam={suf} (auto, in-frame {in_frac*100:.0f}%)  stride={stride}  unit_px={unit_px}\n"
                 f"cyan=start coord  yellow=end coord  green=EE traj  red=away/blue=toward (depth)",
                 fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_dir.mkdir(parents=True, exist_ok=True)
    out_png = out_dir / f"{name}.png"
    fig.savefig(out_png, dpi=130)
    plt.close(fig)
    print(f"[ok] {name}: cam={suf} in-frame={in_frac*100:.0f}%  {len(panels)} panels -> {out_png}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", nargs="+", required=True)
    ap.add_argument("--per-dataset", type=int, default=8)
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--traj-window", type=int, default=0,
                    help="draw EE path over [t0, t0+N] (>=stride) for a visible line "
                         "even when per-stride motion is sub-pixel; 0 = use stride")
    ap.add_argument("--unit-px", type=float, default=80.0)
    ap.add_argument("--z-scale-coef", type=float, default=1.0)
    ap.add_argument("--leaves-per-root", type=int, default=3)
    ap.add_argument("--out", default="canonical_action/out/viz_pixel_traj")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    out_dir = Path(args.out)
    for root in args.roots:
        leaves = _find_datasets(root)
        if not leaves:
            print(f"[skip root] {root}: no datasets found"); continue
        rng.shuffle(leaves)
        leaves = leaves[: args.leaves_per_root]
        per_leaf = max(1, args.per_dataset // len(leaves))
        for leaf in leaves:
            visualize_dataset(leaf, per_leaf, args.stride, args.unit_px,
                              args.z_scale_coef, out_dir, rng, traj_window=args.traj_window)


if __name__ == "__main__":
    main()
