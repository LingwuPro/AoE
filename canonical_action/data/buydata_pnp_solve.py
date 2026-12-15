#!/usr/bin/env python
"""Solve per-leaf base->cam extrinsics from buydata_label_tool hand labels.

Generalizes xingzhi_pnp_solve.py to any supplier: reads the self-contained labels json
(each tag carries its leaf path, cam, HxW, preset, and clicked pts), builds 3D EE points
per the preset, and PnP-solves E (calib_pnp_demo.solve_pnp). Writes recovered_E_<tag>.json
+ a projection-overlay PNG per leaf so the fit can be eyeballed, and a registry json the
training stream consumes.

Presets (3D EE point from state):
  kuavo      : observation.state[ARM_XYZ] + KUAVO_SHOULDER_CENTER   (xingzhi / xingzhi0630)
  cartesian  : observation.state.cartesian_position[arm*6:arm*6+3], no offset  (松灵)

Run (after labeling):
  python -m canonical_action.data.buydata_pnp_solve \
    --labels canonical_action/out/buydata_calib/hand_labels.json \
    --out canonical_action/out/buydata_calib
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

from .calib_pnp_demo import solve_pnp, KUAVO_SHOULDER_CENTER
from .calib_utils import scale_K_to_video
from .video_dataset_fast import _pyav_decode_needed

DEFAULT_LABELS = "canonical_action/out/buydata_calib/hand_labels.json"

# preset -> (cartesian parquet column, per-arm xyz indices, additive offset)
PRESETS = {
    "kuavo":     ("observation.state", {"L": [0, 1, 2], "R": [10, 11, 12]}, KUAVO_SHOULDER_CENTER),
    "cartesian": ("observation.state.cartesian_position", {"L": [0, 1, 2], "R": [6, 7, 8]},
                  np.zeros(3)),
}


def _ee_points(st, pts, preset):
    col, arm_xyz, off = PRESETS[preset]
    obj, img = [], []
    for fi, arm, u, v in pts:
        if fi >= len(st):
            continue
        obj.append(st[fi, arm_xyz[arm]] + off)
        img.append([u, v])
    return np.asarray(obj, float), np.asarray(img, float), arm_xyz, off, col


def _overlay(leaf, cam, ep, H, W, st, arm_xyz, off, Ks, E, pts, tag, out_dir):
    import cv2
    fids = sorted(set(p[0] for p in pts))
    vid = glob.glob(os.path.join(leaf, "videos", "chunk-*",
                                 f"observation.images.{cam}", f"episode_{ep:06d}.mp4"))[0]
    dec = _pyav_decode_needed(vid, set(fids), (H, W))
    by_ff = {(p[0], p[1]): (p[2], p[3]) for p in pts}
    panels = []
    for fi in fids:
        if fi not in dec:
            continue
        im = cv2.cvtColor(dec[fi], cv2.COLOR_RGB2BGR).copy()
        for arm, colr in [("L", (0, 255, 0)), ("R", (255, 0, 255))]:
            P = st[fi, arm_xyz[arm]] + off
            cam3 = (E @ np.r_[P, 1])[:3]
            if cam3[2] > 1e-6:
                uv = (Ks @ cam3)[:2] / cam3[2]
                cv2.drawMarker(im, (int(uv[0]), int(uv[1])), colr, cv2.MARKER_CROSS, 26, 2)
                cv2.circle(im, (int(uv[0]), int(uv[1])), 10, colr, 2)
            if (fi, arm) in by_ff:
                hu, hv = by_ff[(fi, arm)]
                cv2.circle(im, (hu, hv), 5, (0, 255, 255), -1)
        cv2.putText(im, f"f{fi}", (5, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        panels.append(im)
    if not panels:
        return None
    half = (len(panels) + 1) // 2
    rows = [np.concatenate(panels[:half], 1), np.concatenate(panels[half:], 1)] if len(panels) > 1 else [panels[0]]
    w = max(r.shape[1] for r in rows)
    rows = [np.pad(r, ((0, 0), (0, w - r.shape[1]), (0, 0))) for r in rows]
    path = os.path.join(out_dir, f"pnp_overlay_{tag}.png")
    cv2.imwrite(path, np.concatenate(rows, 0))
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default=DEFAULT_LABELS)
    ap.add_argument("--out", default="canonical_action/out/buydata_calib")
    ap.add_argument("--ransac-px", type=float, default=14.0)
    ap.add_argument("--max-rms", type=float, default=12.0,
                    help="registry gate: drop leaves whose (inlier) PnP rms exceeds this")
    ap.add_argument("--min-inlier-frac", type=float, default=0.7,
                    help="registry gate: drop leaves where fewer than this fraction of "
                         "clicked points fit the recovered pose. A low fraction means the "
                         "labels are inconsistent with ANY single camera pose (depth-ill-"
                         "conditioned or wrong 3D convention) — the low inlier-rms is then "
                         "just RANSAC cherry-picking half the points and is NOT a good calib.")
    args = ap.parse_args()

    if not os.path.exists(args.labels):
        raise SystemExit(f"no labels yet at {args.labels} — run buydata_label_tool and "
                         f"click some gripper points first.")
    labels = json.load(open(args.labels))
    os.makedirs(args.out, exist_ok=True)
    print(f"{'tag':22s} {'preset':10s} {'npts':>4} {'inl':>4} {'frac':>5} {'rmsPnP':>8}  overlay")
    registry = {}
    for tag, ent in labels.items():
        leaf, cam, H, W = ent["path"], ent["cam"], ent["H"], ent["W"]
        ep, preset, pts = ent["episode"], ent["preset"], ent.get("pts", [])
        pq = sorted(glob.glob(os.path.join(leaf, "data", "chunk-*", "episode_*.parquet")))[0]
        col, arm_xyz, off = PRESETS[preset]
        df = pd.read_parquet(pq, columns=[col, f"camera_intrinsics.{cam}"])
        st = np.stack(df[col].values).astype(np.float64)
        K = np.asarray(df[f"camera_intrinsics.{cam}"].iloc[0], float).reshape(3, 3)
        Ks = scale_K_to_video(K, H, W)
        obj, img, arm_xyz, off, _ = _ee_points(st, pts, preset)
        if len(obj) < 4:
            print(f"  {tag:20s} {preset:10s} {len(obj):>4}  <4 pts, skip")
            continue
        E, rms, res, inl = solve_pnp(Ks, obj, img, ransac_px=args.ransac_px)
        frac = float(inl.sum()) / len(obj)
        ov = _overlay(leaf, cam, ep, H, W, st, arm_xyz, off, Ks, E, pts, tag, args.out)
        cam_pos = (-E[:3, :3].T @ E[:3, 3])
        rec = {"tag": tag, "leaf": leaf, "cam": cam, "preset": preset,
               "rms_px": rms, "inlier_frac": frac, "n_points": len(obj),
               "n_inliers": int(inl.sum()), "cam_pos_base": cam_pos.tolist(),
               "E_base2cam": E.tolist(), "K_scaled": Ks.tolist(), "HxW": [H, W]}
        json.dump(rec, open(os.path.join(args.out, f"recovered_E_{tag}.json"), "w"), indent=2)
        passed = rms <= args.max_rms and frac >= args.min_inlier_frac
        if passed:
            registry[tag] = {"dir": leaf, "cam": cam, "preset": preset,
                             "K": Ks.tolist(), "E": E.tolist(), "H": H, "W": W,
                             "rms": rms, "inlier_frac": frac}
        flag = "" if passed else "  <-- REJECTED"
        print(f"  {tag:20s} {preset:10s} {len(obj):>4} {int(inl.sum()):>4} {frac:>5.2f} {rms:>8.1f}  "
              f"{os.path.basename(ov) if ov else '-'}{flag}")
    reg_path = os.path.join(args.out, "registry.json")
    json.dump(registry, open(reg_path, "w"), indent=2)
    from collections import Counter
    bycat = Counter(v["preset"] for v in registry.values())
    print(f"\n[done] {len(registry)} leaves pass rms<={args.max_rms}px AND "
          f"inlier-frac>={args.min_inlier_frac} -> {reg_path}  {dict(bycat)}")
    print("Overlays: colored cross/circle = PROJECTED EE (should sit on gripper); "
          "yellow dot = your hand label.")


if __name__ == "__main__":
    main()
