"""action -> 2D pixel trajectory GIF, to verify the EE projection tracks the real arm.

ONE job: take a full episode, project the end-effector world xyz into the exterior
camera at EVERY frame, and render a GIF where each frame shows
  - the current EE pixel (white dot),
  - the FUTURE trajectory (current..end) as time-colored dots (blue->red),
  - the PAST trajectory (faint gray line).
If the white dot stays glued to the real gripper across the whole clip, the
action->pixel projection is correct.

Projection fixes baked in (decided empirically, see below):
  * K is calibrated at the ORIGINAL capture resolution but the LeRobot video is a
    downscaled copy, so K must be rescaled to the video size. We assume the principal
    point is ~centered (true for these datasets) => sx = W_video/(2*cx),
    sy = H_video/(2*cy). For DROID this corrects a 1280x720 K onto a 640x480 video;
    for already-native K (AgiBot/LET) sx,sy ~= 1 so it's a no-op.
  * extrinsics direction (E vs E^-1) is chosen to put the EE in front of the camera.
  * the exterior camera is chosen as the one whose EE projection lands in-frame most
    of the time (multi-exterior datasets like DROID list a camera that can't see the
    gripper first).

Run (PyAV and pandas):
  python -m canonical_action.data.viz_traj_gif \
      --dataset <one task-leaf dir, e.g. .../DROID-all-aligned/close__door> \
      --episodes 2 --out canonical_action/out/viz_gif
or point at a parent root and let it pick the first leaf:
  python -m canonical_action.data.viz_traj_gif --root <DROID-all-aligned> --episodes 2
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from ..core import geometry as geo
from .lerobot_eval import _state_xyz_idx
from .video_dataset_fast import _pyav_decode_needed


def _img_hw(ds_dir: str, cam_key: str) -> tuple[int, int]:
    try:
        feats = json.load(open(os.path.join(ds_dir, "meta", "info.json")))["features"]
        sh = feats[cam_key]["shape"]
        return int(sh[0]), int(sh[1])
    except Exception:
        return 480, 640


def _exterior_cams(feats: dict) -> list[str]:
    out = []
    for k in feats:
        if not k.startswith("camera_intrinsics."):
            continue
        suf = k.split("camera_intrinsics.")[-1]
        if any(w in suf.lower() for w in ("wrist", "hand", "eye_in_hand")):
            continue
        if f"observation.images.{suf}" in feats:
            out.append(suf)
    return out


def _scale_K_to_video(K: np.ndarray, H: int, W: int) -> np.ndarray:
    """Rescale a K calibrated at (~2cx x ~2cy) onto the actual (W x H) video.
    Assumes a roughly centered principal point (true for DROID/AgiBot/LET)."""
    K = K.astype(np.float64).copy()
    cx, cy = K[0, 2], K[1, 2]
    if cx <= 1 or cy <= 1:
        return K
    sx = W / (2.0 * cx)
    sy = H / (2.0 * cy)
    K[0, :] *= sx
    K[1, :] *= sy
    return K


def _project_all(K, E, P):
    """P:(T,3) world -> uv:(T,2), z:(T,)."""
    hom = np.c_[P, np.ones(len(P))].T          # (4,T)
    cam = (E @ hom)[:3]                          # (3,T)
    z = cam[2]
    uvw = K @ cam
    uv = np.full((len(P), 2), np.nan)
    ok = z > 1e-6
    uv[ok] = (uvw[:2, ok] / z[ok]).T
    return uv, z


def _arm_candidates(feats: dict, xyz_default: list[int]) -> list[tuple[str, list[int]]]:
    """All (name, xyz_idx) arms. Dual-arm aligned datasets name state axes
    x_left/.../x_right; single-arm just has the default xyz triple. When axis names
    are missing but the state is the 20-d dual-arm layout (per-arm = xyz3 + rot6d6 +
    grip1 = 10), fall back to the known [0:3] (left) / [10:13] (right) convention."""
    names = None
    state_dim = None
    try:
        s = feats["observation.state"]
        state_dim = int(s.get("shape", [0])[0])
        nm = s.get("names")
        names = nm.get("axes") if isinstance(nm, dict) else nm
    except Exception:
        pass
    arms = []
    if isinstance(names, list):
        for tag in ("left", "right"):
            ix = [names.index(f"{a}_{tag}") for a in ("x", "y", "z") if f"{a}_{tag}" in names]
            if len(ix) == 3:
                arms.append((tag, ix))
        if not arms and all(a in names for a in ("x", "y", "z")):
            arms.append(("arm", [names.index("x"), names.index("y"), names.index("z")]))
    if not arms and state_dim == 20:                       # nameless dual-arm layout
        arms = [("left", [0, 1, 2]), ("right", [10, 11, 12])]
    if not arms:
        arms.append(("arm", xyz_default))
    return arms


def _pick_cam(ds_dir, feats, xyz, parquet, H_by_cam):
    """Return (suf, K_scaled, E_eff, xyz_arm, in_frac, arm_name): the (exterior cam,
    extrinsics direction, ARM) whose EE both lands in-frame AND actually moves in
    pixels -- so on dual-arm data we follow the active arm, not always the left one."""
    df = pd.read_parquet(parquet)
    st = np.stack(df["observation.state"].values).astype(np.float64)
    arms = _arm_candidates(feats, xyz)
    best = None  # (..., score)
    for suf in _exterior_cams(feats):
        kc, ec = f"camera_intrinsics.{suf}", f"camera_extrinsics.{suf}"
        if kc not in df.columns:
            continue
        K = np.asarray(df[kc].iloc[0], dtype=np.float64).reshape(3, 3)
        E = np.asarray(df[ec].iloc[0], dtype=np.float64).reshape(4, 4)
        if not (np.all(np.isfinite(K)) and np.all(np.isfinite(E))) or abs(K[0, 0]) <= 10:
            continue
        H, W = H_by_cam[suf]
        Ks = _scale_K_to_video(K, H, W)
        for arm_name, xyz_arm in arms:
            P = st[:, xyz_arm]
            for E_try in (E, geo.se3_inverse(E)):
                uv, z = _project_all(Ks, E_try, P)
                ok = (z > 1e-3) & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
                inb = ok.mean()
                span = np.hypot(*(uv[ok].max(0) - uv[ok].min(0))) if ok.sum() >= 2 else 0.0
                score = inb * (1.0 + min(span, 400.0) / 100.0)  # visible AND moving
                if best is None or score > best[6]:
                    best = (suf, Ks, E_try, xyz_arm, inb, arm_name, score)
    if best is None:
        return None
    return best[:6]


def _jet(t: float):
    """t in [0,1] -> (r,g,b) blue->red jet, matplotlib-free (env has no matplotlib)."""
    t = float(np.clip(t, 0, 1))
    r = np.clip(1.5 - abs(4 * t - 3), 0, 1)
    g = np.clip(1.5 - abs(4 * t - 2), 0, 1)
    b = np.clip(1.5 - abs(4 * t - 1), 0, 1)
    return (int(r * 255), int(g * 255), int(b * 255))


def render_episode_gif(ds_dir, parquet, suf, K, E, xyz, out_path, fps=10, max_frames=160):
    df = pd.read_parquet(parquet, columns=["observation.state"])
    st = np.stack(df["observation.state"].values).astype(np.float64)
    P = st[:, xyz]
    cam_key = f"observation.images.{suf}"
    H, W = _img_hw(ds_dir, cam_key)
    uv, z = _project_all(K, E, P)

    ep = int(os.path.basename(parquet).split("_")[-1].split(".")[0])
    vids = glob.glob(os.path.join(ds_dir, "videos", "chunk-*", cam_key, f"episode_{ep:06d}.mp4"))
    if not vids:
        print(f"  no video for ep{ep}"); return False
    T = len(P)
    # subsample frames to cap GIF length
    step = max(1, T // max_frames)
    idxs = list(range(0, T, step))
    frames = _pyav_decode_needed(vids[0], set(idxs), (H, W))

    out_imgs = []
    for fi in idxs:
        if fi not in frames:
            continue
        img = Image.fromarray(frames[fi]).convert("RGB")
        d = ImageDraw.Draw(img)
        inb = lambda u, v: np.isfinite(u) and 0 <= u < W and 0 <= v < H
        # past trajectory: faint gray line, broken across off-frame gaps (only draw
        # segments where BOTH endpoints are inside the image)
        for a in range(1, fi + 1):
            u0, v0 = uv[a - 1]; u1, v1 = uv[a]
            if inb(u0, v0) and inb(u1, v1):
                d.line([(u0, v0), (u1, v1)], fill=(150, 150, 150), width=1)
        # future trajectory: time-colored dots current..end (only in-frame ones)
        fut = uv[fi:]
        n = len(fut)
        for j in range(0, n, max(1, n // 60)):
            u, v = fut[j]
            if not inb(u, v):
                continue
            c = _jet(j / max(1, n - 1))
            d.ellipse([u - 1.8, v - 1.8, u + 1.8, v + 1.8], fill=c)
        # current EE: white dot if in-frame; else a small arrow at the border pointing
        # to where it went off so the user sees it left the FOV (not a tool failure)
        cu, cv = uv[fi]
        if inb(cu, cv):
            d.ellipse([cu - 4, cv - 4, cu + 4, cv + 4], fill=(255, 255, 255), outline=(0, 0, 0), width=2)
        elif np.isfinite(cu):
            bx = min(max(cu, 4), W - 4); by = min(max(cv, 4), H - 4)
            d.ellipse([bx - 4, by - 4, bx + 4, by + 4], outline=(255, 0, 0), width=2)
        out_imgs.append(img)

    if not out_imgs:
        print(f"  ep{ep}: no renderable frames"); return False
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dur = int(1000 / fps)
    out_imgs[0].save(out_path, save_all=True, append_images=out_imgs[1:], duration=dur, loop=0)
    print(f"  ep{ep}: {len(out_imgs)} frames -> {out_path}")
    return True


def run_on_leaf(ds_dir, n_eps, out_dir, fps, seed):
    name = os.path.basename(ds_dir.rstrip("/"))
    try:
        feats = json.load(open(os.path.join(ds_dir, "meta", "info.json")))["features"]
    except Exception as e:
        print(f"[skip] {name}: {e}"); return
    xyz = _state_xyz_idx(ds_dir)
    if xyz is None:
        print(f"[skip] {name}: no eef xyz"); return
    H_by_cam = {s: _img_hw(ds_dir, f"observation.images.{s}") for s in _exterior_cams(feats)}
    parquets = sorted(glob.glob(os.path.join(ds_dir, "data", "chunk-*", "episode_*.parquet")))
    if not parquets:
        print(f"[skip] {name}: no parquet"); return
    rng = np.random.default_rng(seed)
    rng.shuffle(parquets)
    pick = _pick_cam(ds_dir, feats, xyz, parquets[0], H_by_cam)
    if pick is None:
        print(f"[skip] {name}: no usable exterior K/E"); return
    suf, K, E, xyz_arm, inf, arm_name = pick
    print(f"[{name}] cam={suf} arm={arm_name} in-frame={inf*100:.0f}%  K_scaled fx={K[0,0]:.0f} cx={K[0,2]:.0f}")
    done = 0
    for pq in parquets:
        if done >= n_eps:
            break
        ok = render_episode_gif(ds_dir, pq, suf, K, E, xyz_arm,
                                out_dir / f"{name}_{arm_name}_ep{int(os.path.basename(pq).split('_')[-1].split('.')[0]):06d}.gif",
                                fps=fps)
        done += int(ok)


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--dataset", help="a single task-leaf dir")
    g.add_argument("--root", help="a parent root; first N leaves are used")
    ap.add_argument("--leaves", type=int, default=1, help="leaves to use when --root")
    ap.add_argument("--episodes", type=int, default=2, help="gifs per leaf")
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--out", default="canonical_action/out/viz_gif")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out_dir = Path(args.out)
    if args.dataset:
        run_on_leaf(args.dataset, args.episodes, out_dir, args.fps, args.seed)
    else:
        leaves = sorted(os.path.dirname(os.path.dirname(p))
                        for p in glob.glob(os.path.join(args.root, "**", "meta", "info.json"), recursive=True))
        for leaf in leaves[: args.leaves]:
            run_on_leaf(leaf, args.episodes, out_dir, args.fps, args.seed)


if __name__ == "__main__":
    main()
