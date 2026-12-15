"""EgoDex hand->pixel projection viz (feasibility check for absuv pretraining).

EgoDex raw HDF5 stores, per frame: transforms/camera (4x4 camera->world), transforms/
{left,right}Hand (4x4 hand pose in WORLD), and camera/intrinsic (3x3, sometimes empty ->
falls back to the EgoDex constant fx=fy=736.63, cx=960, cy=540 @ 1920x1080). We project each
hand's world xyz onto every video frame and overlay the pixel trajectory -- mirroring what
canonical_action/data/viz_pred_vs_gt_gif.py does for a robot EE. If the projected marker sits
on the real hand, the data is directly usable to build absuv_dual labels (hand = "gripper").

ARKit camera convention: camera space is +X right, +Y up, -Z forward. We convert to the
OpenCV pinhole (+Z forward, +Y down) as X_cv=x, Y_cv=-y, Z_cv=-z before applying K.

Run (an env with h5py + imageio/cv2 + PIL, e.g. canonical_vla):
  python -m canonical_action.data.viz_egodex_hand_proj \
      --hdf5 .../egodex/part2/basic_pick_place/0.hdf5 --out .../viz_egodex --fps 15
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np

# EgoDex fixed intrinsic (used when camera/intrinsic is empty in a given file)
EGODEX_K = np.array([[736.6339, 0.0, 960.0], [0.0, 736.6339, 540.0], [0.0, 0.0, 1.0]], np.float64)
EGODEX_WH = (1920, 1080)


def _read_video(mp4, want_n):
    """Decode up to want_n frames as a list of (H,W,3) uint8 RGB. imageio -> cv2 fallback."""
    frames = []
    try:
        import imageio.v2 as imageio
        rd = imageio.get_reader(mp4)
        for i, fr in enumerate(rd):
            if want_n and i >= want_n:
                break
            frames.append(np.asarray(fr)[:, :, :3])
        rd.close()
        if frames:
            return frames
    except Exception as e:
        print(f"[video] imageio failed ({e}); trying cv2")
    import cv2
    cap = cv2.VideoCapture(mp4)
    while True:
        ok, bgr = cap.read()
        if not ok or (want_n and len(frames) >= want_n):
            break
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    return frames


def _project(P_world, T_c2w, K, WH):
    """P_world: (T,3) hand world xyz. T_c2w: (T,4,4) camera->world. -> uv (T,2), depth (T,), valid (T,)."""
    T = len(P_world)
    uv = np.full((T, 2), np.nan)
    depth = np.zeros(T)
    W, H = WH
    for t in range(T):
        Tw2c = np.linalg.inv(T_c2w[t])
        pc = Tw2c @ np.array([*P_world[t], 1.0])            # world->cam (already OpenCV-style)
        Xc, Yc, Zc = pc[:3]                                 # +X right, +Y down, +Z forward
        depth[t] = Zc
        if Zc > 1e-6:
            uv[t, 0] = K[0, 0] * Xc / Zc + K[0, 2]
            uv[t, 1] = K[1, 1] * Yc / Zc + K[1, 2]
    valid = (depth > 1e-6) & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
    return uv, depth, valid


def render(hdf5, out_dir, fps, max_frames, wrist_joint, max_width=640):
    import h5py
    from PIL import Image, ImageDraw
    mp4 = hdf5[:-5] + ".mp4"
    if not os.path.isfile(mp4):
        print(f"[skip] no mp4 next to {hdf5}"); return None
    with h5py.File(hdf5, "r") as f:
        cam = f["transforms/camera"][:]                     # (T,4,4) camera->world
        K = f["camera/intrinsic"][:]
        K = np.asarray(K, np.float64) if K.size == 9 else EGODEX_K.copy()
        L = f[f"transforms/{wrist_joint.replace('X','left')}"][:, :3, 3].astype(np.float64)
        R = f[f"transforms/{wrist_joint.replace('X','right')}"][:, :3, 3].astype(np.float64)
        desc = f.attrs.get("llm_description", f.attrs.get("description", ""))
    T = len(cam)
    frames = _read_video(mp4, T)
    if not frames:
        print(f"[skip] no frames decoded from {mp4}"); return None
    n = min(T, len(frames))
    vh, vw = frames[0].shape[:2]
    # scale K if the decoded video resolution differs from the intrinsic's native (cx*2,cy*2)
    natW, natH = float(K[0, 2] * 2), float(K[1, 2] * 2)
    if abs(vw - natW) > 1 or abs(vh - natH) > 1:
        sx, sy = vw / natW, vh / natH
        K = K.copy(); K[0, 0] *= sx; K[0, 2] *= sx; K[1, 1] *= sy; K[1, 2] *= sy
    WH = (vw, vh)
    uvL, _, vL = _project(L[:n], cam[:n], K, WH)
    uvR, _, vR = _project(R[:n], cam[:n], K, WH)
    infrac = f"L={vL.mean()*100:.0f}% R={vR.mean()*100:.0f}%"
    print(f"[proj] {os.path.basename(os.path.dirname(hdf5))}/{os.path.basename(hdf5)} "
          f"frames={n} in-frame {infrac}  '{str(desc)[:60]}'")

    keep = (set(np.linspace(0, n - 1, max_frames).round().astype(int)) if max_frames and n > max_frames
            else set(range(n)))
    imgs = []
    for k in range(n):
        if k not in keep:
            continue
        img = Image.fromarray(np.ascontiguousarray(frames[k])).convert("RGB")
        d = ImageDraw.Draw(img)
        pl = [tuple(uvL[i]) for i in range(k + 1) if vL[i]]
        pr = [tuple(uvR[i]) for i in range(k + 1) if vR[i]]
        if len(pl) > 1:
            d.line(pl, fill=(0, 200, 200), width=3)
        if len(pr) > 1:
            d.line(pr, fill=(220, 0, 220), width=3)
        if vL[k]:
            u, v = uvL[k]; d.ellipse([u-6, v-6, u+6, v+6], fill=(0, 255, 255), outline=(0, 0, 0), width=2)
        if vR[k]:
            u, v = uvR[k]; d.ellipse([u-6, v-6, u+6, v+6], fill=(255, 0, 255), outline=(0, 0, 0), width=2)
        d.text((6, 6), f"{os.path.basename(hdf5)} f{k}/{n-1}  L=cyan R=magenta  in-frame {infrac}",
               fill=(255, 255, 0))
        imgs.append(img)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    tag = os.path.basename(os.path.dirname(hdf5)) + "_" + os.path.basename(hdf5)[:-5]
    op = Path(out_dir) / f"egodex_{tag}_{wrist_joint.replace('X','')}.gif"
    if max_width and imgs[0].width > max_width:
        h = round(imgs[0].height * max_width / imgs[0].width)
        imgs = [im.resize((max_width, h), Image.BILINEAR) for im in imgs]
    imgs[0].save(op, save_all=True, append_images=imgs[1:], duration=int(1000 / fps), loop=0)
    print(f"[ok] -> {op}")
    return str(op)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hdf5", required=True, help="EgoDex episode .hdf5 (mp4 must sit beside it)")
    ap.add_argument("--joint", default="XHand",
                    help="which joint to track, X = left/right placeholder. e.g. XHand (wrist), "
                         "XIndexFingerTip, XThumbTip")
    ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--max-frames", type=int, default=200)
    ap.add_argument("--max-width", type=int, default=640,
                    help="downscale output GIF to this width (0 = native 1920)")
    ap.add_argument("--out", default="canonical_action/out/viz_egodex")
    args = ap.parse_args()
    render(args.hdf5, args.out, args.fps, args.max_frames, args.joint, args.max_width)


if __name__ == "__main__":
    main()
