"""CALVIN offline dumper -- run in the calvin conda env (or any env with numpy).

CALVIN's recorded dataset stores everything we need per frame, so this reads the
episode .npz files directly (this IS the realized sim data) -- no pybullet rollout.

Each CALVIN frame npz (episode_XXXXXXX.npz) contains (VERIFY against your copy):
    rgb_static  (200,200,3) uint8   exterior
    rgb_gripper (84,84,3)   uint8   wrist / eye-in-hand
    robot_obs   (15,)       float   [ee_pos(3), ee_euler(3), gripper(2), joints(7)]

Consecutive frames within a contiguous index range form a trajectory; ee pose is
read straight from robot_obs (base/world frame). Episode boundaries come from
scene_info.npy / ep_start_end_ids.npy.

Usage:
    python dump_calvin.py --calvin-data <.../training or validation> \
        --dump-root <dir> --num-episodes 30 --max-len 200
"""
from __future__ import annotations

import argparse
import glob
import os

import numpy as np

try:
    from ._common import write_episode, euler_to_mat
    from ._calib import load_calib_override
except ImportError:  # direct script execution from this directory
    from _common import write_episode, euler_to_mat
    from _calib import load_calib_override


def _episode_ranges(data_dir: str):
    p = os.path.join(data_dir, "ep_start_end_ids.npy")
    if os.path.exists(p):
        return np.load(p)            # (K,2) [start,end] inclusive
    # fallback: contiguous by filename index
    ids = sorted(int(f.split("_")[-1].split(".")[0])
                 for f in os.listdir(data_dir) if f.startswith("episode_"))
    return np.array([[ids[0], ids[-1]]]) if ids else np.zeros((0, 2), int)


def _frame(data_dir, idx):
    return np.load(os.path.join(data_dir, f"episode_{idx:07d}.npz"))


def _read_video(path: str) -> np.ndarray:
    import cv2

    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame[:, :, ::-1])
    cap.release()
    if not frames:
        raise RuntimeError(f"failed to read video frames from {path}")
    return np.ascontiguousarray(np.stack(frames).astype(np.uint8))


def _lerobot_episode_paths(root: str, ep: int):
    chunk = ep // 1000
    return {
        "parquet": os.path.join(root, "data", f"chunk-{chunk:03d}", f"episode_{ep:06d}.parquet"),
        "image": os.path.join(root, "videos", f"chunk-{chunk:03d}", "image", f"episode_{ep:06d}.mp4"),
        "wrist": os.path.join(root, "videos", f"chunk-{chunk:03d}", "wrist_image", f"episode_{ep:06d}.mp4"),
    }


def _dump_lerobot_calvin(args) -> bool:
    data_glob = os.path.join(args.calvin_data, "data", "chunk-*", "episode_*.parquet")
    parquet_files = sorted(glob.glob(data_glob))
    if not parquet_files:
        return False

    import pandas as pd

    ext_K = ext_E = None
    if getattr(args, "cam_calib_json", None):
        (ext_K, ext_E), _ = load_calib_override(args.cam_calib_json)
    for fp in parquet_files[: args.num_episodes]:
        ep = int(os.path.basename(fp).split("_")[1].split(".")[0])
        paths = _lerobot_episode_paths(args.calvin_data, ep)
        if not (os.path.exists(paths["image"]) and os.path.exists(paths["wrist"])):
            print(f"[calvin] SKIP ep{ep}: missing video(s)")
            continue
        df = pd.read_parquet(paths["parquet"])
        state = np.stack(df["state"].to_numpy()).astype(np.float64)
        ext = _read_video(paths["image"])
        wrist = _read_video(paths["wrist"])
        T = min(len(df), ext.shape[0], wrist.shape[0], args.max_len)
        idx = np.arange(0, T, args.frame_skip)
        if len(idx) < 2:
            continue
        ee_pos = state[idx, 0:3].astype(np.float32)
        ee_rot = np.stack([euler_to_mat(r, order="xyz") for r in state[idx, 3:6]])
        grip = state[idx, 6] if state.shape[1] > 6 else np.zeros(len(idx), dtype=np.float32)
        write_episode(
            args.dump_root, env="calvin", dataset="ABCD_D", episode=ep,
            ext=ext[idx], wrist=wrist[idx], ee_pos=ee_pos, ee_rot=ee_rot,
            grip=np.asarray(grip, np.float32), fps=10.0,
            source=os.path.relpath(paths["parquet"], args.calvin_data),
            note="lerobot parquet+mp4", ext_K=ext_K, ext_E=ext_E)
        print(f"[calvin] lerobot episode {ep}: {len(idx)} frames")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calvin-data", required=True, help="dir with episode_*.npz + ep_start_end_ids.npy")
    ap.add_argument("--dump-root", required=True)
    ap.add_argument("--num-episodes", type=int, default=30)
    ap.add_argument("--max-len", type=int, default=200)
    ap.add_argument("--frame-skip", type=int, default=1)
    ap.add_argument("--cam-calib-json", default=None,
                    help="static-camera K/E for CALVIN (world->cam OpenCV); see _calib.load_calib_override. "
                         "CALVIN replays from a dataset (no live PyBullet), so calib must be supplied.")
    args = ap.parse_args()

    if _dump_lerobot_calvin(args):
        return

    ext_K = ext_E = None
    if getattr(args, "cam_calib_json", None):
        (ext_K, ext_E), _ = load_calib_override(args.cam_calib_json)
    ranges = _episode_ranges(args.calvin_data)[: args.num_episodes]
    for ei, (s, e) in enumerate(ranges):
        e = min(e, s + args.max_len - 1)
        ext, wrist, ee_pos, ee_rot, grip = [], [], [], [], []
        for idx in range(int(s), int(e) + 1, args.frame_skip):
            try:
                fr = _frame(args.calvin_data, idx)
            except FileNotFoundError:
                break
            ext.append(np.ascontiguousarray(fr["rgb_static"]))
            wrist.append(np.ascontiguousarray(fr["rgb_gripper"]))
            ro = np.asarray(fr["robot_obs"], dtype=np.float64).reshape(-1)
            ee_pos.append(ro[0:3].astype(np.float32))
            ee_rot.append(euler_to_mat(ro[3:6], order="xyz"))   # CALVIN tcp euler
            grip.append(float(ro[6]))
        if len(ext) < 2:
            continue
        write_episode(
            args.dump_root, env="calvin", dataset="ABCD_D", episode=ei,
            ext=np.stack(ext), wrist=np.stack(wrist),
            ee_pos=np.stack(ee_pos), ee_rot=np.stack(ee_rot),
            grip=np.asarray(grip, np.float32), fps=30.0,
            source=os.path.basename(args.calvin_data.rstrip("/")), note=f"frames[{s},{e}]",
            ext_K=ext_K, ext_E=ext_E)
        print(f"[calvin] episode {ei}: {len(ext)} frames")


if __name__ == "__main__":
    main()
