"""Visualize CALVIN EE world-xyz as a 2D pixel trajectory on the static camera image,
to gauge whether CALVIN can join the absuv pixel-trajectory pretraining (it needs:
exterior RGB + world EE xyz + a static-camera K/E for projection).

CALVIN static camera (official conf/cameras/static_camera.yaml, verified):
    fov=10 aspect=1 near=0.01 far=10 width=height=200
    look_from (eye) = [2.871459, -2.166602, 2.555160]
    look_at  (tgt)  = [-0.026242, -0.030233, 0.392000]
    up_vector       = [0.404140,  0.226298, 0.886262]
state[15] layout = [ee_pos(3), ee_euler(3), gripper(2), joints(7)] (world/base frame).

This builds the OpenGL view/projection -> OpenCV K + world->cam E (same convention as
eval_sim/_calib), projects the per-frame EE xyz, and renders a GIF: green path + cyan dot.

Run (canonical_vla env):
  python -m canonical_action.data.viz_calvin_traj \
    --root .../LEROBOT_CALVIN_DATA/task_ABC_D --episodes 0 1 2 --out <dir>
"""
from __future__ import annotations
import argparse, glob, os
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from ..data.video_dataset_fast import _pyav_decode_needed

EYE = np.array([2.871459009488717, -2.166602199425597, 2.555159848480571])
TGT = np.array([-0.026242351159453392, -0.0302329882979393, 0.3920000493526459])
UP = np.array([0.4041403970338857, 0.22629790978217404, 0.8862616969685161])
FOV, NEAR, FAR, W, H = 10.0, 0.01, 10.0, 200, 200


def calvin_static_KE():
    """CALVIN static camera -> (OpenCV K 3x3, world->cam OpenCV E 4x4)."""
    # OpenGL lookAt: camera looks down -z, x right, y up
    f = (TGT - EYE); f = f / np.linalg.norm(f)
    s = np.cross(f, UP); s = s / np.linalg.norm(s)
    u = np.cross(s, f)
    R = np.stack([s, u, -f])               # world->cam (GL), rows = cam axes in world
    t = -R @ EYE
    E_gl = np.eye(4); E_gl[:3, :3] = R; E_gl[:3, 3] = t
    # GL (y up, -z fwd) -> CV (y down, +z fwd): flip rows 1,2
    FLIP = np.diag([1.0, -1.0, -1.0, 1.0])
    E_cv = FLIP @ E_gl
    fpix = 0.5 * H / np.tan(0.5 * np.deg2rad(FOV))
    K = np.array([[fpix, 0, W / 2.0], [0, fpix, H / 2.0], [0, 0, 1.0]])
    return K, E_cv


def project(K, E, P):
    Ph = np.concatenate([P, np.ones((len(P), 1))], 1)
    cam = (E @ Ph.T).T[:, :3]
    z = cam[:, 2]
    uv = (K @ cam.T).T
    uv = uv[:, :2] / uv[:, 2:3]
    return uv, z


def _video(root, ep):
    hits = glob.glob(os.path.join(root, "videos", "chunk-*", "image", f"episode_{ep:06d}.mp4"))
    return hits[0] if hits else None


def viz_episode(root, ep, out_dir, fps=10):
    pq = glob.glob(os.path.join(root, "data", "chunk-*", f"episode_{ep:06d}.parquet"))
    if not pq:
        print(f"[skip] ep{ep}: no parquet"); return
    df = pd.read_parquet(pq[0])
    state = np.stack(df["state"].values).astype(np.float64)
    P = state[:, 0:3]
    K, E = calvin_static_KE()
    uv, z = project(K, E, P)
    inf = int(np.sum((z > 1e-6) & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)))
    vp = _video(root, ep)
    T = len(P)
    if vp is None:
        print(f"[note] ep{ep}: no video, plot on blank"); frames = {t: np.full((H, W, 3), 40, np.uint8) for t in range(T)}
    else:
        frames = _pyav_decode_needed(vp, set(range(T)), (H, W))
    imgs = []
    for t in range(T):
        bg = frames.get(t)
        if bg is None: continue
        img = Image.fromarray(np.ascontiguousarray(bg)).convert("RGB"); d = ImageDraw.Draw(img)
        d.line([tuple(uv[i]) for i in range(t + 1)], fill=(40, 220, 40), width=2)
        u, v = uv[t]
        d.ellipse([u - 4, v - 4, u + 4, v + 4], fill=(0, 255, 255), outline=(0, 0, 0))
        d.text((4, 4), f"calvin ep{ep} t{t}/{T-1} in-frame={inf}/{T}", fill=(255, 255, 0))
        imgs.append(img)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    out = os.path.join(out_dir, f"calvin_ep{ep:06d}_inframe{inf}of{T}.gif")
    imgs[0].save(out, save_all=True, append_images=imgs[1:], duration=int(1000 / fps), loop=0)
    print(f"[ok] ep{ep}: T={T} in-frame={inf}/{T} uv_x[{uv[:,0].min():.0f},{uv[:,0].max():.0f}] "
          f"uv_y[{uv[:,1].min():.0f},{uv[:,1].max():.0f}] z[{z.min():.2f},{z.max():.2f}] -> {os.path.basename(out)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--episodes", type=int, nargs="*", default=[0, 1, 2])
    ap.add_argument("--out", default="canonical_action/out/viz_calvin")
    args = ap.parse_args()
    for ep in args.episodes:
        viz_episode(args.root, ep, args.out)


if __name__ == "__main__":
    main()
