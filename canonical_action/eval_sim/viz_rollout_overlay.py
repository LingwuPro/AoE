"""Overlay the model's predicted 2D pixel-trajectory AND depth on a GT trajectory
REPLAY (run in canonical_vla). We do NOT let the model drive the sim; we replay the
demo (the bundle = the rendered GT trajectory) and, on those exact frames, draw the
model's per-pair prediction the same way viz_pred_vs_gt_gif --with-depth does:

  * GT pixel path (green) = project(K,E, GT EE xyz)
  * model pixel path (red) = the model's ABSOLUTE uv prediction per consecutive
    (a, a+stride) frame pair (re-anchored each step, no accumulation)
  * depth panel = GT camera-axis depth (green) vs model depth (red), the model dz
    locally anchored on the true depth each step (deploy-faithful, non-drifting view)

Input is a bundle npz from rollout_libero.py --mode dump (ext frames + ee_pos +
ee_rot + K + E + resolution). Output one GIF per bundle.

Usage:
  python -m canonical_action.eval_sim.viz_rollout_overlay \
      --ckpt <run>/dino_groot_vla.pt \
      --bundle-dir .../sim_rollout/libero/bundles \
      --out .../sim_rollout/libero/overlay --stride 5
"""
from __future__ import annotations

import argparse
import glob
import os
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

from ..core import geometry as geo
from ..data import calib_utils as cu
from ..data.viz_pred_vs_gt_gif import (
    load_model, _predict_deltas, _longest_run, _depth_panel_frame,
)


def viz_bundle(model, meta, device, bundle_path, out_dir, stride, arm_slice=0, fps=10):
    name = os.path.splitext(os.path.basename(bundle_path))[0]
    bz = np.load(bundle_path, allow_pickle=True)
    ext = bz["ext"]; P = bz["ee_pos"].astype(np.float64); ee_rot = bz["ee_rot"].astype(np.float64)
    K = bz["K"].astype(np.float64); E = bz["E"].astype(np.float64)
    H = W = int(bz["resolution"]); imsz = int(meta["img_size"])
    up = float(meta["unit_px"]); zsc = float(meta.get("z_scale_coef", 1.0))

    uv, z = cu._project_all(K, E, P)
    T = len(ext)
    in_frame = {t for t in range(T) if z[t] > 1e-6 and 0 <= uv[t, 0] < W and 0 <= uv[t, 1] < H}
    run = _longest_run(in_frame, list(range(0, T - stride, stride)), stride)
    if len(run) < 3:
        print(f"[skip] {name}: in-frame run too short ({len(run)})"); return None
    pairs = [(a, a + stride) for a in run]
    frame_ids = run + [run[-1] + stride]

    prop = np.zeros((T, 9), np.float32)
    for t in range(T):
        prop[t] = np.concatenate([geo.rot6d_encode(ee_rot[t]), P[t]]).astype(np.float32)
    fr = {fid: cv2.resize(np.ascontiguousarray(ext[fid]), (imsz, imsz), interpolation=cv2.INTER_AREA)
          for fid in frame_ids}
    state_np = np.stack([prop[a] for a, _ in pairs])
    raw = _predict_deltas(model, device, fr, fr, pairs, state_np,
                          ncol=geo.ACTION_DIM_ABSUV, dual=True, arm_slot=arm_slice)

    # model abs pixel path (re-anchored each pair) + per-step pixel error
    pred_uv = np.zeros((len(run) + 1, 2)); err = []
    f_eff = float(np.sqrt(K[0, 0] * K[1, 1]))
    gt_z = z[frame_ids].astype(np.float64); pred_z = gt_z.copy(); dz_err = []
    for k, (a, b) in enumerate(pairs):
        pred_uv[k] = geo._denorm_uv(raw[k, 0], raw[k, 1], W, H)
        ue, ve = geo._denorm_uv(raw[k, 2], raw[k, 3], W, H)
        err.append(float(np.hypot(ue - uv[b, 0], ve - uv[b, 1])))
        # depth: model dz -> meters, locally anchored on the true current depth
        z_ref = 0.5 * (z[a] + z[b]); pred_dz_m = float(raw[k, 4]) * up * z_ref / f_eff / zsc
        pred_z[k + 1] = z[a] + pred_dz_m; dz_err.append(pred_dz_m - (z[b] - z[a]))
    pred_uv[len(run)] = geo._denorm_uv(raw[-1, 2], raw[-1, 3], W, H)
    gt_path = uv[frame_ids]
    step_rmse = float(np.sqrt(np.mean(np.square(err))))
    rmse_cm = float(np.sqrt(np.mean(np.square(dz_err))) * 100)
    lo, hi = min(gt_z.min(), pred_z.min()), max(gt_z.max(), pred_z.max())
    m = 0.1 * (hi - lo + 1e-6); yrange = (lo - m, hi + m)

    imgs = []
    n = len(frame_ids)
    for k, fid in enumerate(frame_ids):
        img = Image.fromarray(np.ascontiguousarray(ext[fid])).convert("RGB"); d = ImageDraw.Draw(img)
        d.line([tuple(p) for p in gt_path], fill=(20, 120, 20), width=1)
        if k >= 1:
            d.line([tuple(p) for p in gt_path[:k + 1]], fill=(40, 220, 40), width=3)
            d.line([tuple(p) for p in pred_uv[:k + 1]], fill=(235, 40, 40), width=3)
        gu, gv = gt_path[k]; pu, pv = pred_uv[k]
        d.ellipse([gu - 5, gv - 5, gu + 5, gv + 5], fill=(0, 255, 255), outline=(0, 0, 0), width=2)
        d.ellipse([pu - 5, pv - 5, pu + 5, pv + 5], fill=(255, 0, 255), outline=(0, 0, 0), width=2)
        d.text((6, 6), f"{name} step{k}/{n-1}", fill=(255, 255, 0))
        d.text((6, 20), "GT=green/cyan  model=red/magenta", fill=(255, 255, 0))
        d.text((6, 34), f"pred-vs-GT 2d={step_rmse:.0f}px  depth-RMSE={rmse_cm:.1f}cm", fill=(255, 255, 0))
        panel_h = max(170, int(0.5 * img.height))
        panel = _depth_panel_frame(img.width, panel_h, gt_z, pred_z, k, yrange, rmse_cm, 0.0)
        combo = Image.new("RGB", (img.width, img.height + panel_h), (0, 0, 0))
        combo.paste(img, (0, 0)); combo.paste(panel, (0, img.height))
        imgs.append(combo)

    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{name}_2d{step_rmse:.0f}px_dz{rmse_cm:.1f}cm.gif"
    imgs[0].save(out, save_all=True, append_images=imgs[1:], duration=int(1000 / fps), loop=0)
    print(f"[ok] {name}: steps={len(run)} 2d={step_rmse:.0f}px depth-RMSE={rmse_cm:.1f}cm -> {out.name}")
    return step_rmse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--bundle-dir", required=True)
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--arm", default="left", choices=["left", "right"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--out", default="canonical_action/out/sim_rollout/overlay")
    args = ap.parse_args()
    device = torch.device(args.device)
    model, meta = load_model(args.ckpt, device)
    print(f"[model] step={meta['step']} action_space={meta['action_space']} img_size={meta['img_size']}")
    arm_slice = 1 if args.arm == "right" else 0
    for bp in sorted(glob.glob(os.path.join(args.bundle_dir, "*.npz"))):
        try:
            viz_bundle(model, meta, device, bp, args.out, args.stride, arm_slice, args.fps)
        except Exception as ex:
            import traceback; traceback.print_exc(); print(f"[err] {os.path.basename(bp)}: {ex}")


if __name__ == "__main__":
    main()
