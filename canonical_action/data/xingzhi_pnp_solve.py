#!/usr/bin/env python
"""Solve per-dataset base->cam head extrinsics from hand-labeled gripper pixels.

Reads hand_labels.json (from xingzhi_label_tool), and for each dataset solves a
base->cam E by PnP on (EE 3D point, clicked gripper pixel) pairs, reusing
calib_pnp_demo.solve_pnp (RANSAC + SQPNP). EE 3D = state[arm xyz] + KUAVO shoulder
offset, read from the SAME buy_data episode the frames were labeled on. Writes
recovered_E_<dsid>.json/.npy and renders a projection-overlay sheet per dataset so the
fit can be eyeballed (projected EE marker should sit on the gripper).

Run:
  python -m canonical_action.data.xingzhi_pnp_solve \
    --buy-root /.../buy_data/xingzhi --out canonical_action/out/xingzhi_calibcheck
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

from .calib_pnp_demo import solve_pnp, KUAVO_SHOULDER_CENTER, ARM_XYZ
from .calib_utils import scale_K_to_video
from .video_dataset_fast import _pyav_decode_needed

LABELS_JSON = "canonical_action/out/xingzhi_calibcheck/hand_labels.json"


def _find_dataset(buy_root: str, dsid: str) -> str | None:
    hits = glob.glob(os.path.join(buy_root, "part*", dsid, "lerobot"))
    return hits[0] if hits else None


def _first_episode(dl: str):
    pq = sorted(glob.glob(os.path.join(dl, "data", "chunk-*", "episode_*.parquet")))[0]
    ep = int(os.path.basename(pq).split("_")[-1].split(".")[0])
    feats = json.load(open(os.path.join(dl, "meta", "info.json")))["features"]
    H, W = feats["observation.images.head"]["shape"][:2]
    df = pd.read_parquet(pq, columns=["observation.state", "camera_intrinsics.head"])
    st = np.stack(df["observation.state"].values).astype(np.float64)
    K = np.asarray(df["camera_intrinsics.head"].iloc[0], float).reshape(3, 3)
    return pq, ep, H, W, st, K


def _overlay(dl, ep, H, W, st, Ks, E, pts, dsid, out_dir):
    import cv2
    fids = sorted(set(p[0] for p in pts))
    vid = glob.glob(os.path.join(dl, "videos", "chunk-*",
                                 "observation.images.head", f"episode_{ep:06d}.mp4"))[0]
    dec = _pyav_decode_needed(vid, set(fids), (H, W))
    by_ff = {(p[0], p[1]): (p[2], p[3]) for p in pts}
    panels = []
    for fi in fids:
        if fi not in dec:
            continue
        im = cv2.cvtColor(dec[fi], cv2.COLOR_RGB2BGR).copy()
        for arm, col in [("L", (0, 255, 0)), ("R", (255, 0, 255))]:
            P = st[fi, ARM_XYZ[arm]] + KUAVO_SHOULDER_CENTER
            cam = (E @ np.r_[P, 1])[:3]
            if cam[2] > 1e-6:
                uv = (Ks @ cam)[:2] / cam[2]
                u, v = int(uv[0]), int(uv[1])
                cv2.drawMarker(im, (u, v), col, cv2.MARKER_CROSS, 26, 2)   # PROJECTED
                cv2.circle(im, (u, v), 10, col, 2)
            if (fi, arm) in by_ff:                                          # HAND label
                hu, hv = by_ff[(fi, arm)]
                cv2.circle(im, (hu, hv), 5, (0, 255, 255), -1)             # yellow dot
        cv2.putText(im, f"f{fi}", (5, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        panels.append(im)
    half = (len(panels) + 1) // 2
    rows = [np.concatenate(panels[:half], 1), np.concatenate(panels[half:], 1)]
    w = max(r.shape[1] for r in rows)
    rows = [np.pad(r, ((0, 0), (0, w - r.shape[1]), (0, 0))) for r in rows]
    sheet = np.concatenate(rows, 0)
    path = os.path.join(out_dir, f"pnp_overlay_{dsid}.png")
    cv2.imwrite(path, sheet)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--buy-root",
                    default=os.environ.get("XINGZHI_ROOT", "data/xingzhi"))
    ap.add_argument("--labels", default=LABELS_JSON)
    ap.add_argument("--out", default="canonical_action/out/xingzhi_calibcheck")
    ap.add_argument("--ransac-px", type=float, default=14.0)
    args = ap.parse_args()

    labels = json.load(open(args.labels))
    os.makedirs(args.out, exist_ok=True)
    print(f"{'dataset':22s} {'npts':>4} {'inl':>4} {'rmsPnP':>8} {'rmsVendor':>10}  overlay")
    summary = {}
    for dsid, pts in labels.items():
        dl = _find_dataset(args.buy_root, dsid)
        if dl is None:
            print(f"  {dsid}: NOT FOUND under {args.buy_root}")
            continue
        pq, ep, H, W, st, K = _first_episode(dl)
        Ks = scale_K_to_video(K, H, W)
        obj, img = [], []
        for fi, arm, u, v in pts:
            if fi >= len(st):
                continue
            obj.append(st[fi, ARM_XYZ[arm]] + KUAVO_SHOULDER_CENTER)
            img.append([u, v])
        obj = np.asarray(obj, float)
        img = np.asarray(img, float)
        if len(obj) < 4:
            print(f"  {dsid}: only {len(obj)} pts (<4), skip")
            continue
        # PnP uses the SCALED K (same as training projection).
        E, rms, res, inl = solve_pnp(Ks, obj, img, ransac_px=args.ransac_px)
        # vendor baseline
        Ev = np.asarray(pd.read_parquet(pq, columns=["camera_extrinsics.head"])
                        ["camera_extrinsics.head"].iloc[0]).reshape(4, 4)
        camv = (Ev @ np.c_[obj, np.ones(len(obj))].T)[:3]
        uvv = (Ks @ camv)[:2] / np.where(camv[2] > 1e-6, camv[2], np.nan)
        rms_v = float(np.sqrt(np.nanmean(np.sum((uvv.T - img) ** 2, axis=1))))
        ov = _overlay(dl, ep, H, W, st, Ks, E, pts, dsid, args.out)
        cam_pos = (-E[:3, :3].T @ E[:3, 3])
        json.dump({"dataset_id": dsid, "rms_px": rms, "rms_vendor_px": rms_v,
                   "n_points": len(obj), "n_inliers": int(inl.sum()),
                   "cam_pos_base": cam_pos.tolist(), "E_base2cam": E.tolist(),
                   "K_scaled": Ks.tolist(), "HxW": [H, W]},
                  open(os.path.join(args.out, f"recovered_E_{dsid}.json"), "w"), indent=2)
        np.save(os.path.join(args.out, f"recovered_E_{dsid}.npy"), E)
        summary[dsid] = rms
        print(f"  {dsid:20s} {len(obj):>4} {int(inl.sum()):>4} {rms:>8.1f} {rms_v:>10.0f}  {os.path.basename(ov)}")
    print(f"\n[done] solved {len(summary)} datasets -> {args.out}/recovered_E_*.json")
    print("Read overlays: colored cross/circle = PROJECTED EE (should sit on gripper); "
          "yellow dot = your hand label.")


if __name__ == "__main__":
    main()
