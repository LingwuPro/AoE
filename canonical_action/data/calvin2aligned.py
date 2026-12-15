"""CALVIN LeRobot -> aligned LeRobot (add cartesian EE + static-camera K/E columns), so
ABC_D and D_D can join the absuv pixel-trajectory pretraining EXTRA_ROOTS.

CALVIN already stores the world EE pose in `state` (verified): state[0:3]=eef xyz (world,m),
state[3:6]=euler-xyz, state[6]=gripper. We add the canonical column names
(cartesian_position / gripper_position) and the FIXED static-camera intrinsics/extrinsics
(CALVIN's static camera is identical across A/B/C/D scenes -- verified by 100%% in-frame
projection in viz_calvin_traj). IO-cheap: rewrite the tiny parquet, symlink the `image`
mp4 as cam_high_rgb (no re-encode). No wrist view (exterior-only absuv run).

CALVIN source layout differs slightly from LIBERO: state key is `state` (not
observation.state); the exterior video key is `image`; episodes span multiple chunks.

Run (canonical_vla env, MAE cwd):
  python -m canonical_action.data.calvin2aligned \
    --src .../LEROBOT_CALVIN_DATA/task_ABC_D --suite-name calvin_ABC_D \
    --out canonical_action/out/sim2aligned/datasets_calvin/calvin_ABC_D
"""
from __future__ import annotations
import argparse, glob, json, os
from pathlib import Path
import numpy as np
import pandas as pd

from .viz_calvin_traj import calvin_static_KE

CART_KEY = "observation.state.cartesian_position"
GRIP_KEY = "observation.state.gripper_position"
EXT_NAME = "cam_high_rgb"
IMG_PREFIX = "observation.images."
SRC_EXT_KEY = "image"           # CALVIN exterior (static) video key


def _ep(p): return int(os.path.basename(p).split("_")[-1].split(".")[0])


def convert(src, out, suite_name, max_episodes=None):
    src, out = Path(src), Path(out)
    K, E = calvin_static_KE()
    Kf = K.reshape(9).astype(np.float32); Ef = E.reshape(16).astype(np.float32)
    info_src = json.loads((src / "meta" / "info.json").read_text())
    fps = float(info_src.get("fps", 30))
    sh = info_src["features"][SRC_EXT_KEY]["shape"]; H, W = int(sh[0]), int(sh[1])

    parquets = sorted(glob.glob(str(src / "data" / "chunk-*" / "episode_*.parquet")))
    if max_episodes:
        parquets = parquets[:max_episodes]
    n_eps = n_frames = 0
    for pq in parquets:
        ep = _ep(pq)
        src_vids = glob.glob(str(src / "videos" / "chunk-*" / SRC_EXT_KEY / f"episode_{ep:06d}.mp4"))
        if not src_vids:
            continue
        df = pd.read_parquet(pq, columns=["state"])
        st = np.stack(df["state"].to_numpy()).astype(np.float64)
        T = len(st)
        cart = np.concatenate([st[:, 0:3], st[:, 3:6]], axis=1).astype(np.float32)  # xyz + euler-xyz
        grip = st[:, 6] if st.shape[1] > 6 else np.zeros(T)
        cols = {
            CART_KEY: [cart[t] for t in range(T)],
            GRIP_KEY: [np.asarray([grip[t]], np.float32) for t in range(T)],
            f"camera_intrinsics.{EXT_NAME}": [Kf for _ in range(T)],
            f"camera_extrinsics.{EXT_NAME}": [Ef for _ in range(T)],
            "timestamp": (np.arange(T, dtype=np.float32) / fps).tolist(),
            "frame_index": list(range(T)),
            "episode_index": [ep] * T,
            "index": [n_frames + t for t in range(T)],
            "task_index": [0] * T,
        }
        out_pq = out / "data" / "chunk-000" / f"episode_{ep:06d}.parquet"
        out_pq.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(cols).to_parquet(out_pq, index=False)
        link = out / "videos" / "chunk-000" / f"{IMG_PREFIX}{EXT_NAME}" / f"episode_{ep:06d}.mp4"
        link.parent.mkdir(parents=True, exist_ok=True)
        if link.exists() or link.is_symlink():
            link.unlink()
        os.symlink(os.path.abspath(src_vids[0]), link)
        n_eps += 1; n_frames += T

    feats = {
        CART_KEY: {"dtype": "float32", "shape": [6], "names": None},
        GRIP_KEY: {"dtype": "float32", "shape": [1], "names": None},
        f"{IMG_PREFIX}{EXT_NAME}": {"dtype": "video", "shape": [H, W, 3],
            "names": ["height", "width", "rgb"],
            "info": {"video.fps": fps, "video.codec": "h264", "video.height": H,
                     "video.width": W, "video.channels": 3, "video.pix_fmt": "yuv420p",
                     "video.is_depth_map": False, "has_audio": False}},
        f"camera_intrinsics.{EXT_NAME}": {"dtype": "float32", "shape": [9], "names": None},
        f"camera_extrinsics.{EXT_NAME}": {"dtype": "float32", "shape": [16], "names": None},
    }
    info = {"codebase_version": "v2.1", "robot_type": "franka",
            "total_episodes": n_eps, "total_frames": n_frames, "total_tasks": 1,
            "total_videos": n_eps, "total_chunks": 1, "chunks_size": 1000,
            "fps": int(round(fps)), "splits": {"train": f"0:{n_eps}"},
            "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
            "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
            "features": feats, "camera_mapping": {"exterior": f"{IMG_PREFIX}{EXT_NAME}"}}
    (out / "meta").mkdir(parents=True, exist_ok=True)
    (out / "meta" / "info.json").write_text(json.dumps(info, indent=1, ensure_ascii=False))
    (out / "meta" / "tasks.jsonl").write_text(
        json.dumps({"task_index": 0, "task": suite_name}, ensure_ascii=False) + "\n")
    print(f"[calvin2aligned] {suite_name}: {n_eps} eps, {n_frames} frames -> {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--suite-name", required=True)
    ap.add_argument("--max-episodes", type=int, default=None)
    args = ap.parse_args()
    convert(args.src, args.out, args.suite_name, args.max_episodes)


if __name__ == "__main__":
    main()
