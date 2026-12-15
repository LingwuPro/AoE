"""InternData-A1 EE->pixel projection viz (absuv feasibility check).

A1 is already LeRobot v2.1 with per-frame camera_intrinsics/extrinsics.{head,hand} +
cartesian_position (pos+quat per arm). We project each arm's EE world xyz onto the HEAD video
and overlay the pixel path -- same idea as viz_egodex_hand_proj / viz_pred_vs_gt_gif. Verified
convention: inv(extrinsics) is world->cam (projecting E as-is puts the EE off-screen).

Run (canonical_vla env: cv2 + pyav + PIL):
  python -m canonical_action.data.viz_interndata_a1 \
      --leaf .../InternData-A1/franka/articulation__close_the_electriccooker \
      --episodes 0 1 --out canonical_action/out/viz_a1
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path

import numpy as np


def _quat_to_R(q):
    x, y, z, w = q
    n = np.sqrt(x * x + y * y + z * z + w * w) or 1.0
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]], np.float64)


def _decode_video(mp4, want_n):
    import av
    frames = []
    c = av.open(mp4)
    for i, fr in enumerate(c.decode(video=0)):
        if want_n and i >= want_n:
            break
        frames.append(fr.to_ndarray(format="rgb24"))
    c.close()
    return frames


def _arm_xyz(cart_row, n_arm):
    """cartesian row -> list of (xyz) per arm. per-arm width = 7 (pos3+quat4)."""
    out = []
    for a in range(n_arm):
        s = cart_row[a * 7:a * 7 + 7]
        out.append(s[:3])
    return out


def render(leaf, ep, out_dir, fps, max_frames, cam="head", max_width=640,
           invert=True, use_offset=False):
    import pandas as pd
    from PIL import Image, ImageDraw
    info = json.load(open(os.path.join(leaf, "meta", "info.json")))
    feats = info["features"]
    cart_w = feats["observation.state.cartesian_position"]["shape"][0]
    n_arm = cart_w // 7
    ik, ek = f"camera_intrinsics.{cam}", f"camera_extrinsics.{cam}"
    if ik not in feats:
        print(f"[skip] {leaf} ep{ep}: no {cam} calib"); return None
    pq = glob.glob(os.path.join(leaf, "data", "chunk-*", f"episode_{ep:06d}.parquet"))
    if not pq:
        print(f"[skip] {leaf} ep{ep}: no parquet"); return None
    df = pd.read_parquet(pq[0])
    cart = np.stack(df["observation.state.cartesian_position"].values).astype(np.float64)
    K = np.stack(df[ik].values).astype(np.float64)          # (T,9) per-frame
    E = np.stack(df[ek].values).astype(np.float64)          # (T,16) per-frame
    off = None
    if use_offset and "observation.state.arm_base_offset" in feats:
        off = np.stack(df["observation.state.arm_base_offset"].values).astype(np.float64)  # (T,16)
    T = len(cart)
    mp4 = glob.glob(os.path.join(leaf, "videos", "chunk-*",
                                 f"observation.images.{cam}", f"episode_{ep:06d}.mp4"))
    if not mp4:
        print(f"[skip] {leaf} ep{ep}: no {cam} video"); return None
    frames = _decode_video(mp4[0], T)
    if not frames:
        print(f"[skip] {leaf} ep{ep}: no frames"); return None
    n = min(T, len(frames))
    vh, vw = frames[0].shape[:2]
    cols = [(0, 255, 255), (255, 0, 255)]                   # arm0 cyan, arm1 magenta
    # world->cam = inv(extrinsics). Verified on franka (marker sits on the gripper). NOTE:
    # do NOT auto-pick by in-frame fraction -- a wrong direction can still land in-frame at
    # the wrong pixel. `invert` can be overridden per embodiment if a leaf proves different.
    def _world2cam(Emat, inv):
        return np.linalg.inv(Emat) if inv else Emat
    def _world2cam(Emat):
        return np.linalg.inv(Emat) if invert else Emat
    # per-arm projected uv + in-frame
    uv = np.full((n_arm, n, 2), np.nan)
    val = np.zeros((n_arm, n), bool)
    for t in range(n):
        Kt = K[t].reshape(3, 3)
        Et = _world2cam(E[t].reshape(4, 4))
        offt = off[t].reshape(4, 4) if off is not None else None
        # scale K if the model/native res differs from the decoded video res
        natW, natH = float(Kt[0, 2] * 2), float(Kt[1, 2] * 2)
        if abs(vw - natW) > 1 or abs(vh - natH) > 1:
            sx, sy = vw / natW, vh / natH
            Kt = Kt.copy(); Kt[0] *= sx; Kt[1] *= sy
        for a, p in enumerate(_arm_xyz(cart[t], n_arm)):
            pw = (offt @ np.array([*p, 1.0]))[:3] if offt is not None else np.asarray(p)
            pc = (Et @ np.array([*pw, 1.0]))[:3]
            if pc[2] > 1e-6:
                u = Kt[0, 0] * pc[0] / pc[2] + Kt[0, 2]
                v = Kt[1, 1] * pc[1] / pc[2] + Kt[1, 2]
                uv[a, t] = (u, v)
                val[a, t] = 0 <= u < vw and 0 <= v < vh
    infr = " ".join(f"arm{a}={val[a].mean()*100:.0f}%" for a in range(n_arm))
    print(f"[proj] {os.path.basename(leaf)} ep{ep} cam={cam} frames={n} "
          f"world2cam={'inv(E)' if invert else 'E'} offset={off is not None} in-frame {infr}")

    keep = (set(np.linspace(0, n - 1, max_frames).round().astype(int)) if max_frames and n > max_frames
            else set(range(n)))
    imgs = []
    for t in range(n):
        if t not in keep:
            continue
        img = Image.fromarray(np.ascontiguousarray(frames[t])).convert("RGB")
        d = ImageDraw.Draw(img)
        for a in range(n_arm):
            path = [tuple(uv[a, i]) for i in range(t + 1) if val[a, i]]
            if len(path) > 1:
                d.line(path, fill=cols[a], width=3)
            if val[a, t]:
                u, v = uv[a, t]
                d.ellipse([u - 6, v - 6, u + 6, v + 6], fill=cols[a], outline=(0, 0, 0), width=2)
        d.text((6, 6), f"{os.path.basename(leaf)[:30]} ep{ep} f{t}/{n-1} {cam} {infr}", fill=(255, 255, 0))
        imgs.append(img)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    emb = os.path.basename(os.path.dirname(leaf.rstrip("/")))   # embodiment (franka/split_aloha/..)
    tag = f"{'invE' if invert else 'E'}{'_off' if off is not None else ''}"
    op = Path(out_dir) / f"a1_{emb}_{os.path.basename(leaf)[:22]}_ep{ep:06d}_{cam}_{tag}.gif"
    if max_width and imgs[0].width > max_width:
        h = round(imgs[0].height * max_width / imgs[0].width)
        imgs = [im.resize((max_width, h), Image.BILINEAR) for im in imgs]
    imgs[0].save(op, save_all=True, append_images=imgs[1:], duration=int(1000 / fps), loop=0)
    print(f"[ok] -> {op}")
    return str(op)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--leaf", required=True, help="an A1 task-leaf dir (has meta/data/videos)")
    ap.add_argument("--episodes", type=int, nargs="+", default=[0])
    ap.add_argument("--cam", default="head", choices=["head", "hand", "hand_left", "hand_right"])
    ap.add_argument("--fps", type=int, default=12)
    ap.add_argument("--max-frames", type=int, default=120)
    ap.add_argument("--max-width", type=int, default=560)
    ap.add_argument("--invert", type=int, default=1, help="1: world->cam=inv(E) (correct); 0: E as-is")
    ap.add_argument("--no-offset", action="store_true",
                    help="skip observation.state.arm_base_offset. DEFAULT applies it (arm-base->"
                         "world): verified correct convention = inv(E) + arm_base_offset for ALL "
                         "embodiments (franka's offset is identity).")
    ap.add_argument("--out", default="canonical_action/out/viz_a1")
    args = ap.parse_args()
    for ep in args.episodes:
        render(args.leaf, ep, args.out, args.fps, args.max_frames, cam=args.cam,
               max_width=args.max_width, invert=bool(args.invert), use_offset=not args.no_offset)


if __name__ == "__main__":
    main()
