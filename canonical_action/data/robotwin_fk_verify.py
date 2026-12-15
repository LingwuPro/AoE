"""RoboTwin FK + head_camera calibration verifier (run in the robotwin conda env).

Loads the aloha-agilex URDF in a headless SAPIEN scene, sets per-frame joint angles
from a training episode's 14-d observation.state, reads the fl_link6 / fr_link6 world
poses (FK), builds the static head_camera OpenCV K/E from task_config (D435 fovy 37,
320x240 -> x2 to the 640x480 video), projects both EE onto the cam_high training
frames, and writes an overlay strip. If the dots track each gripper, FK + calib are
correct and we can label the existing RoboTwin dataset without re-simulating.

state layout (verified): [0:6]=left fl_joint1..6 (rad), [6]=left gripper(norm),
                         [7:13]=right fr_joint1..6, [13]=right gripper(norm).

Run:
  conda_env/robotwin/bin/python -m canonical_action.data.robotwin_fk_verify \
    --task adjust_bottle --split Clean --episode 0 \
    --out canonical_action/out/viz_robotwin_check
(MAE on PYTHONPATH; RoboTwin assets path via --robotwin-root)
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path

import numpy as np

ROBOTWIN_ROOT_DEFAULT = os.environ.get("ROBOTWIN_PATH", "RoboTwin")
DATA_ROOT_DEFAULT = os.environ.get("ROBOTWIN_DATA", "data/RoboTwin")

LEFT_JOINTS = [f"fl_joint{i}" for i in range(1, 7)]
RIGHT_JOINTS = [f"fr_joint{i}" for i in range(1, 7)]
GLOBAL_TRANS = np.diag([1.0, -1.0, -1.0])   # config global_trans_matrix (aloha-agilex)


def build_head_camera_KE(cfg_cam: dict, native_hw=(240, 320), video_hw=(480, 640)):
    """head_camera world->cam OpenCV K(3x3) + E(4x4) from the static_camera config.

    Config gives camera position + forward + left axes in world. SAPIEN camera frame
    (OpenCV): x=right=-left, y=down=-up, z=forward. K from fovy at native res, scaled
    to the video res.
    """
    fovy = np.deg2rad(cfg_cam.get("fovy", 37))
    nH, nW = native_hw
    f = 0.5 * nH / np.tan(0.5 * fovy)
    K = np.array([[f, 0, nW / 2.0], [0, f, nH / 2.0], [0, 0, 1.0]], dtype=np.float64)
    # scale to the actual video resolution
    vH, vW = video_hw
    K[0, :] *= vW / nW
    K[1, :] *= vH / nH

    pos = np.asarray(cfg_cam["position"], dtype=np.float64)
    fwd = np.asarray(cfg_cam["forward"], dtype=np.float64); fwd /= np.linalg.norm(fwd)
    left = np.asarray(cfg_cam["left"], dtype=np.float64); left /= np.linalg.norm(left)
    up = np.cross(fwd, left)
    # OpenCV camera axes in world: x_right = -left, y_down = -up, z = forward
    x_c = -left
    y_c = -up
    z_c = fwd
    R_cam2world = np.stack([x_c, y_c, z_c], axis=1)   # cols = cam axes in world
    cam2world = np.eye(4); cam2world[:3, :3] = R_cam2world; cam2world[:3, 3] = pos
    E = np.linalg.inv(cam2world)                       # world->cam OpenCV
    return K, E


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="adjust_bottle")
    ap.add_argument("--split", default="Clean")
    ap.add_argument("--episode", type=int, default=0)
    ap.add_argument("--robotwin-root", default=ROBOTWIN_ROOT_DEFAULT)
    ap.add_argument("--data-root", default=DATA_ROOT_DEFAULT)
    ap.add_argument("--out", default="canonical_action/out/viz_robotwin_check")
    ap.add_argument("--n-frames", type=int, default=8)
    args = ap.parse_args()

    import sapien
    import pandas as pd
    import yaml
    import cv2
    from canonical_action.data.video_dataset_fast import _pyav_decode_needed

    rt = Path(args.robotwin_root)
    emb = rt / "assets" / "embodiments" / "aloha-agilex"
    cfg = yaml.safe_load((emb / "config.yml").read_text())
    urdf = str(emb / "urdf" / "arx5_description_isaac.urdf")
    robot_pose = cfg["robot_pose"][0]   # [x,y,z, qw,qx,qy,qz]

    # camera config: head_camera entry + its D435 intrinsics
    cam_cfg = next(c for c in cfg["static_camera_list"] if c["name"] == "head_camera")
    cam_types = yaml.safe_load((rt / "task_config" / "_camera_config.yml").read_text())
    cam_cfg = {**cam_cfg, **cam_types[cam_cfg["type"]]}    # merge fovy/w/h

    # ---- headless SAPIEN FK ----
    scene = sapien.Scene()
    loader = scene.create_urdf_loader(); loader.fix_root_link = True
    art = loader.load(urdf)
    art.set_root_pose(sapien.Pose(robot_pose[:3], robot_pose[3:]))
    jnames = [j.get_name() for j in art.get_active_joints()]
    jidx = {n: i for i, n in enumerate(jnames)}
    links = {l.get_name(): l for l in art.get_links()}
    ee = {"left": links["fl_link6"], "right": links["fr_link6"]}

    def fk(state14):
        q = art.get_qpos().copy()
        for jn, v in zip(LEFT_JOINTS, state14[0:6]):
            q[jidx[jn]] = v
        for jn, v in zip(RIGHT_JOINTS, state14[7:13]):
            q[jidx[jn]] = v
        art.set_qpos(q)
        out = {}
        for side in ("left", "right"):
            p = ee[side].get_pose()      # sapien.Pose world
            R = p.to_transformation_matrix()[:3, :3] @ GLOBAL_TRANS
            out[side] = (np.asarray(p.p, dtype=np.float64), R)
        return out

    # ---- load episode state + video ----
    task_dir = Path(args.data_root) / args.split / args.task
    pq = sorted(glob.glob(str(task_dir / "data" / "chunk-*" / f"episode_{args.episode:06d}.parquet")))
    if not pq:
        pq = sorted(glob.glob(str(task_dir / "data" / "chunk-*" / "episode_*.parquet")))
    pq = pq[0]
    df = pd.read_parquet(pq)
    st = np.stack(df["observation.state"].values).astype(np.float64)
    T = len(st)

    ext_key = "observation.images.cam_high"
    vid = glob.glob(str(task_dir / "videos" / "chunk-*" / ext_key / f"episode_{os.path.basename(pq).split('_')[-1].split('.')[0]}.mp4"))
    vid = vid[0]
    import av
    c = av.open(vid); vs = c.streams.video[0]; vH, vW = vs.height, vs.width; c.close()

    K, E = build_head_camera_KE(cam_cfg, native_hw=(cam_cfg["h"], cam_cfg["w"]), video_hw=(vH, vW))
    print(f"[robotwin] task={args.task} ep_parquet={os.path.basename(pq)} T={T} video={vW}x{vH}")
    print(f"[robotwin] K=\n{np.round(K,2)}\nE(world->cam)=\n{np.round(E,4)}")

    # project both EE for all frames
    pos_l = np.array([fk(st[t])["left"][0] for t in range(T)])
    pos_r = np.array([fk(st[t])["right"][0] for t in range(T)])
    def proj(P):
        cam = (E @ np.c_[P, np.ones(len(P))].T)[:3]; z = cam[2]
        uv = (K @ cam)[:2] / np.where(np.abs((K @ cam)[2]) < 1e-9, 1e-9, (K @ cam)[2])
        return uv.T, z
    uvl, zl = proj(pos_l); uvr, zr = proj(pos_r)
    for tag, uv, z in [("left", uvl, zl), ("right", uvr, zr)]:
        inb = ((uv[:,0]>=0)&(uv[:,0]<vW)&(uv[:,1]>=0)&(uv[:,1]<vH)&(z>1e-6))
        print(f"[robotwin] {tag}: z>0={int((z>1e-6).sum())}/{T} in-frame={int(inb.sum())} ({100*inb.mean():.0f}%) uv_mid={np.round(uv[T//2],1)}")

    idxs = list(range(0, T, max(1, T // args.n_frames)))[:args.n_frames]
    fr = _pyav_decode_needed(vid, set(idxs), (vH, vW))
    os.makedirs(args.out, exist_ok=True)
    row = []
    for fi in idxs:
        if fi not in fr: continue
        img = fr[fi][:, :, ::-1].copy()
        ul, vl_ = uvl[fi]; ur, vr_ = uvr[fi]
        if np.isfinite(ul): cv2.drawMarker(img,(int(ul),int(vl_)),(0,220,0),cv2.MARKER_CROSS,14,2)   # left green
        if np.isfinite(ur): cv2.drawMarker(img,(int(ur),int(vr_)),(0,0,230),cv2.MARKER_CROSS,14,2)   # right red
        row.append(img)
    cv2.imwrite(f"{args.out}/{args.task}_ep{args.episode}.png", np.concatenate(row, 1))
    print(f"[robotwin] wrote {args.out}/{args.task}_ep{args.episode}.png  (left=green right=red)")


if __name__ == "__main__":
    main()
