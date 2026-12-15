#!/usr/bin/env python
"""xingzhi head-extrinsics calibration demo (PnP recovery).

The vendor's camera_extrinsics.head is a head_link->cam transform, NOT base->cam:
projecting the base-frame EE with it lands ~hundreds of px off the gripper (RMS
~4000px on hand-labeled points). This recovers a consistent base->cam pose by
solving PnP from a handful of (EE 3D point, gripper pixel) correspondences, then
renders a BEFORE (vendor E) vs AFTER (PnP-recovered E) overlay GIF so the fix is
visible: the projected EE marker should snap onto the real gripper.

Correspondences are hand-labeled per dataset (gripper claw pixel in the head image,
paired with that frame's EE xyz state). They live in LABELS below — add a block per
dataset id. The 3D point is observation.state[arm xyz] + KUAVO shoulder offset (the
kuavo per-arm cartesian is shoulder-relative).

Usage:
  python -m canonical_action.data.calib_pnp_demo \
    --dataset /.../buy_data/xingzhi/part01/2000754527388700672/lerobot \
    --out canonical_action/out/xingzhi_calibcheck/pnp_demo
Outputs: recovered_E.npy/.json, before_after.gif, a residual report to stdout.
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
import cv2
from PIL import Image, ImageDraw

from ..core import geometry as geo
from .video_dataset_fast import _pyav_decode_needed

# kuavo per-arm cartesian xyz is shoulder-center-relative (see calib_utils).
KUAVO_SHOULDER_CENTER = np.array([-0.0175, 0.0, 0.4245], dtype=np.float64)
ARM_XYZ = {"L": [0, 1, 2], "R": [10, 11, 12]}

# Hand-labeled (frame_index, arm, (u_px, v_px)) gripper-claw-CENTER correspondences
# per dataset id. ~15 pts across the episode, both arms, read with one convention
# (guided crops centered on the projected EE). RANSAC drops the few noisy ones.
# NOTE: hand-PnP here is depth-ill-conditioned -> camera position is only pinned to
# ~9 cm (1-sigma bootstrap), reprojection ~20 px. Good enough to confirm the data is
# geometrically recoverable + visually track the gripper, but NOT precise enough for
# training labels (need a calibration target or the vendor base->head_link transform).
LABELS = {
    "2000754527388700672": [
        (60,  "R", (510, 315)), (160, "R", (490, 315)), (240, "R", (488, 318)),
        (420, "R", (385, 325)), (80,  "R", (515, 320)), (40,  "R", (525, 325)),
        (130, "R", (515, 320)), (402, "R", (398, 322)),
        (20,  "L", (180, 320)), (100, "L", (222, 330)), (300, "L", (280, 310)),
        (40,  "L", (155, 320)), (200, "L", (205, 350)), (483, "L", (170, 295)),
        (360, "L", (175, 320)),
    ],
}


def _ee_point(state: np.ndarray, fi: int, arm: str) -> np.ndarray:
    return state[fi, ARM_XYZ[arm]] + KUAVO_SHOULDER_CENTER


def _project(K, E, P):
    """P:(T,3) base -> uv:(T,2), z:(T,) with E = base->cam."""
    hom = np.c_[P, np.ones(len(P))].T
    cam = (E @ hom)[:3]
    z = cam[2]
    uv = (K @ cam)[:2] / np.where(z > 1e-6, z, np.nan)
    return uv.T, z


def solve_pnp(K, obj, img, ransac_px=14.0):
    """Robustly solve base->cam E from 3D-2D pairs.

    RANSAC first to reject mis-labeled points, then refit (SQPNP) on the inliers.
    Returns (E, rms_inliers, per_pt_resid_all, inlier_mask).
    """
    dist = np.zeros(5)
    inl_mask = np.ones(len(obj), bool)
    if len(obj) >= 6:
        ok, rvec, tvec, inl = cv2.solvePnPRansac(
            obj, img, K, dist, reprojectionError=ransac_px,
            iterationsCount=500, flags=cv2.SOLVEPNP_SQPNP)
        if ok and inl is not None and len(inl) >= 4:
            inl_mask = np.zeros(len(obj), bool); inl_mask[inl.ravel()] = True
    # final fit on inliers (or all, if RANSAC found too few)
    oi, ii = obj[inl_mask], img[inl_mask]
    _, rvec, tvec = cv2.solvePnP(oi, ii, K, dist, flags=cv2.SOLVEPNP_SQPNP)
    R, _ = cv2.Rodrigues(rvec)
    E = np.eye(4); E[:3, :3] = R; E[:3, 3] = tvec.ravel()
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)   # residual for ALL points
    res = np.linalg.norm(proj.reshape(-1, 2) - img, axis=1)
    rms_in = float(np.sqrt((res[inl_mask] ** 2).mean()))
    return E, rms_in, res, inl_mask


def _video_head(ds_dir, ep):
    hits = glob.glob(os.path.join(ds_dir, "videos", "chunk-*",
                                  "observation.images.head", f"episode_{ep:06d}.mp4"))
    return hits[0] if hits else None


def _draw(img, uvL, uvR, fi, tag, color_tag=(0, 255, 255), trail=50):
    im = Image.fromarray(img); d = ImageDraw.Draw(im)
    for uv, c, lab in [(uvL, (0, 255, 0), "L"), (uvR, (255, 0, 255), "R")]:
        pts = [(u, v) for u, v in uv[max(0, fi - trail):fi + 1] if np.isfinite(u)]
        if len(pts) >= 2:
            d.line(pts, fill=c, width=2)
        u, v = uv[fi]
        if np.isfinite(u):
            d.line([(u - 14, v), (u + 14, v)], fill=(255, 255, 255), width=3)
            d.line([(u, v - 14), (u, v + 14)], fill=(255, 255, 255), width=3)
            d.ellipse([u - 9, v - 9, u + 9, v + 9], outline=c, width=4)
            d.text((u + 12, v - 6), lab, fill=c)
    d.rectangle([0, 0, 250, 18], fill=(0, 0, 0)); d.text((3, 2), tag, fill=color_tag)
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, help="a xingzhi .../lerobot dataset dir")
    ap.add_argument("--episode", type=int, default=0, help="episode to render in the GIF")
    ap.add_argument("--fps", type=int, default=8)
    ap.add_argument("--max-frames", type=int, default=120)
    ap.add_argument("--out", default="canonical_action/out/xingzhi_calibcheck/pnp_demo")
    args = ap.parse_args()

    ds = args.dataset.rstrip("/")
    dsid = next((k for k in LABELS if k in ds), None)
    if dsid is None:
        raise SystemExit(f"no hand labels for {ds}; add a LABELS[<id>] block first "
                         f"(known: {list(LABELS)})")
    labels = LABELS[dsid]
    os.makedirs(args.out, exist_ok=True)

    # ---- gather correspondences from episode 0 (where labels were made) ----
    pq0 = sorted(glob.glob(os.path.join(ds, "data", "chunk-*", "episode_*.parquet")))[0]
    df0 = pd.read_parquet(pq0)
    K = np.asarray(df0["camera_intrinsics.head"].iloc[0], float).reshape(3, 3)
    E_vendor = np.asarray(df0["camera_extrinsics.head"].iloc[0], float).reshape(4, 4)
    st0 = np.stack(df0["observation.state"].values).astype(np.float64)
    obj = np.array([_ee_point(st0, fi, a) for fi, a, _ in labels])
    img = np.array([uv for *_, uv in labels], float)

    E_pnp, rms, res, inl_mask = solve_pnp(K, obj, img)
    R = E_pnp[:3, :3]; cam_pos = (-R.T @ E_pnp[:3, 3])

    # baseline: vendor E used directly as base->cam
    uvv, _ = _project(K, E_vendor, obj)
    rms_vendor = float(np.sqrt(np.nanmean(np.sum((uvv - img) ** 2, axis=1))))

    print(f"[pnp] dataset id {dsid}: {len(labels)} correspondences, "
          f"{int(inl_mask.sum())} inliers")
    print(f"[pnp] vendor-E reprojection RMS : {rms_vendor:8.0f} px  (head_link->cam, not base->cam)")
    print(f"[pnp] recovered-E RMS (inliers) : {rms:8.1f} px  (label-noise limited)")
    print(f"[pnp] recovered head cam pos (base): {cam_pos.round(3)} m")
    for (fi, a, uv), r, inl in zip(labels, res, inl_mask):
        flag = "" if inl else "  <-- OUTLIER (dropped)"
        print(f"        f{fi}_{a} resid={r:5.0f}px{flag}")

    np.save(os.path.join(args.out, f"recovered_E_{dsid}.npy"), E_pnp)
    json.dump({"dataset_id": dsid, "rms_px": rms, "rms_vendor_px": rms_vendor,
               "cam_pos_base": cam_pos.tolist(), "E_base2cam": E_pnp.tolist(),
               "K": K.tolist(), "n_points": len(labels)},
              open(os.path.join(args.out, f"recovered_E_{dsid}.json"), "w"), indent=2)

    # ---- before/after GIF on the requested episode ----
    pq = sorted(glob.glob(os.path.join(ds, "data", "chunk-*", "episode_*.parquet")))[args.episode]
    ep = int(os.path.basename(pq).split("_")[-1].split(".")[0])
    df = pd.read_parquet(pq)
    st = np.stack(df["observation.state"].values).astype(np.float64)
    K_ep = np.asarray(df["camera_intrinsics.head"].iloc[0], float).reshape(3, 3)
    PL = st[:, ARM_XYZ["L"]] + KUAVO_SHOULDER_CENTER
    PR = st[:, ARM_XYZ["R"]] + KUAVO_SHOULDER_CENTER
    uvL_v, _ = _project(K_ep, E_vendor, PL); uvR_v, _ = _project(K_ep, E_vendor, PR)
    uvL_p, _ = _project(K_ep, E_pnp, PL);    uvR_p, _ = _project(K_ep, E_pnp, PR)

    vid = _video_head(ds, ep)
    if vid is None:
        raise SystemExit(f"no head video for ep{ep}")
    # native head resolution from info.json features (H,W,3)
    info = json.load(open(os.path.join(ds, "meta", "info.json")))
    sh = info["features"]["observation.images.head"]["shape"]
    Hn, Wn = int(sh[0]), int(sh[1])
    T = len(st)
    step = max(1, T // args.max_frames)
    idxs = list(range(0, T, step))
    frames = _pyav_decode_needed(vid, set(idxs), (Hn, Wn))   # native HxW
    out_imgs = []
    for fi in idxs:
        if fi not in frames:
            continue
        before = _draw(frames[fi], uvL_v, uvR_v, fi, f"BEFORE vendor-E  f{fi}", (255, 120, 120))
        after = _draw(frames[fi].copy(), uvL_p, uvR_p, fi, f"AFTER PnP-E  RMS{rms:.0f}px", (120, 255, 120))
        w, h = before.size
        canvas = Image.new("RGB", (w, h * 2))
        canvas.paste(before, (0, 0)); canvas.paste(after, (0, h))
        out_imgs.append(canvas)
    gif = os.path.join(args.out, f"before_after_{dsid}_ep{ep:06d}.gif")
    out_imgs[0].save(gif, save_all=True, append_images=out_imgs[1:],
                     duration=int(1000 / args.fps), loop=0)
    print(f"[pnp] wrote {gif}  ({len(out_imgs)} frames)")


if __name__ == "__main__":
    main()
