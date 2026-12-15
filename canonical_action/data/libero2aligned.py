"""LIBERO LeRobot -> aligned LeRobot (add cartesian EE + agentview K/E columns).

LIBERO is already LeRobot, and already stores the world-frame EE pose in
observation.state (verified): state[0:3]=eef xyz (world, m), state[3:6]=rotation vector,
state[6:8]=gripper. The ONLY things missing for the absuv pixel pipeline are
(a) the canonical column names (cartesian_position / gripper_position) and
(b) the exterior camera intrinsics/extrinsics columns. Camera K/E come from a
per-suite calib json produced by extract_libero_calib.py (agentview, OpenCV
world->cam = diag(-1,1,1,1)@inv(c2w), with the x-flip for the mirrored image).

This converter is IO-cheap: it rewrites only the tiny parquet (per-frame poses)
and SYMLINKS the existing exterior mp4 as cam_high_rgb (no re-encode). It does NOT
emit a wrist view -- the dual-arm absuv run uses exterior-only. The resulting task
dir is consumed unchanged by build_camera_scale / build_norm / AlignedEpisodeStream.

Run (canonical_vla env, MAE cwd):
  python -m canonical_action.data.libero2aligned \
    --src .../LEROBOT_LIBERO_DATA/libero_object_no_noops_1.0.0_lerobot \
    --calib canonical_action/out/sim_calib/libero_libero_object_calib.json \
    --out canonical_action/out/sim2aligned/datasets/libero__libero_object \
    --suite-name libero_object
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from .libero_rotation import rotvec_to_euler

CART_KEY = "observation.state.cartesian_position"
GRIP_KEY = "observation.state.gripper_position"
EXT_NAME = "cam_high_rgb"
IMG_PREFIX = "observation.images."
SRC_EXT_KEY = "observation.images.image"   # LIBERO's exterior (agentview) video key


def _ep_index(parquet_path: str) -> int:
    return int(os.path.basename(parquet_path).split("_")[-1].split(".")[0])


def convert(src: str, calib_path: str, out: str, suite_name: str,
            euler_order: str = "xyz", max_episodes: int | None = None) -> None:
    src, out = Path(src), Path(out)
    calib = json.loads(Path(calib_path).read_text())
    K = np.asarray(calib["exterior"]["K"], dtype=np.float32).reshape(9)       # flat 9
    E = np.asarray(calib["exterior"]["E"], dtype=np.float32).reshape(16)      # flat 16

    info_src = json.loads((src / "meta" / "info.json").read_text())
    fps = float(info_src.get("fps", 20))
    feats_src = info_src["features"]
    sh = feats_src[SRC_EXT_KEY]["shape"]                      # [H, W, 3]
    H, W = int(sh[0]), int(sh[1])

    # real per-suite instructions: {task_index -> instruction}. Preserved verbatim so
    # each episode keeps its own language (multi-task suites like libero_10 have 10).
    src_tasks_path = src / "meta" / "tasks.jsonl"
    src_tasks: dict[int, str] = {}
    if src_tasks_path.exists():
        for line in src_tasks_path.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            src_tasks[int(rec["task_index"])] = rec["task"]
    if not src_tasks:
        print("[libero2aligned] WARN: no source tasks.jsonl, falling back to suite name")
        src_tasks = {0: suite_name}

    parquets = sorted(glob.glob(str(src / "data" / "chunk-*" / "episode_*.parquet")))
    if max_episodes:
        parquets = parquets[:max_episodes]

    n_eps = 0
    n_frames = 0
    used_tasks: set[int] = set()
    for pq in parquets:
        ep = _ep_index(pq)
        # source exterior video must exist; we symlink it (no re-encode)
        src_vids = glob.glob(str(src / "videos" / "chunk-*" / SRC_EXT_KEY / f"episode_{ep:06d}.mp4"))
        if not src_vids:
            print(f"[libero2aligned] SKIP ep{ep}: no exterior video")
            continue
        df = pd.read_parquet(pq)
        st = np.stack(df["observation.state"].to_numpy()).astype(np.float64)
        T = len(df)
        pos = st[:, 0:3]
        rotvec = st[:, 3:6]
        grip = st[:, 6] if st.shape[1] > 6 else np.zeros(T)
        # per-episode task_index from the source parquet (constant within an episode);
        # keep it so language stays per-episode. Fall back to 0 if the column is absent.
        if "task_index" in df.columns:
            ti = np.asarray(df["task_index"].to_numpy()).astype(np.int64)
        else:
            ti = np.zeros(T, dtype=np.int64)
        used_tasks.update(int(x) for x in np.unique(ti))
        # The source state is axis-angle while the aligned Cartesian contract is Euler.
        euler = rotvec_to_euler(rotvec, euler_order)
        cart = np.concatenate([pos, euler], axis=1).astype(np.float32)

        # executable head (LIBERO OFT parity): 7-d DELTA EE action
        # [dx,dy,dz, rotation-vector delta, gripper] from the source `action`, + 7-d proprio state
        # [ee_pos(3), rotation vector(3), gripper(1)]. Stored under the generic action.qpos/state.qpos
        # keys so AlignedVLMStream/model consume it identically to RoboTwin (grip dim = 6).
        if "action" in df.columns:
            act = np.stack(df["action"].to_numpy()).astype(np.float32)
        else:
            act = np.zeros((T, 7), np.float32)
        if act.shape[1] != 7:
            a7 = np.zeros((T, 7), np.float32)
            a7[:, : min(7, act.shape[1])] = act[:, :7]
            act = a7
        exec_state = np.concatenate([pos, rotvec, grip[:, None]], axis=1).astype(np.float32)

        cols = {
            CART_KEY: [cart[t] for t in range(T)],
            GRIP_KEY: [np.asarray([grip[t]], dtype=np.float32) for t in range(T)],
            "action.qpos": [act[t] for t in range(T)],
            "observation.state.qpos": [exec_state[t] for t in range(T)],
            f"camera_intrinsics.{EXT_NAME}": [K for _ in range(T)],
            f"camera_extrinsics.{EXT_NAME}": [E for _ in range(T)],
            "timestamp": (np.arange(T, dtype=np.float32) / fps).tolist(),
            "frame_index": list(range(T)),
            "episode_index": [ep] * T,
            "index": [n_frames + t for t in range(T)],
            "task_index": [int(ti[t]) for t in range(T)],
        }
        out_pq = out / "data" / "chunk-000" / f"episode_{ep:06d}.parquet"
        out_pq.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(cols).to_parquet(out_pq, index=False)

        # symlink exterior video as cam_high_rgb
        link = out / "videos" / "chunk-000" / f"{IMG_PREFIX}{EXT_NAME}" / f"episode_{ep:06d}.mp4"
        link.parent.mkdir(parents=True, exist_ok=True)
        if link.exists() or link.is_symlink():
            link.unlink()
        os.symlink(os.path.abspath(src_vids[0]), link)

        n_eps += 1
        n_frames += T

    # info.json (only the fields our pipeline reads + valid LeRobot v2.1 shell)
    feats = {
        CART_KEY: {"dtype": "float32", "shape": [6], "names": None},
        GRIP_KEY: {"dtype": "float32", "shape": [1], "names": None},
        "action.qpos": {"dtype": "float32", "shape": [7], "names": None},
        "observation.state.qpos": {"dtype": "float32", "shape": [7], "names": None},
        f"{IMG_PREFIX}{EXT_NAME}": {
            "dtype": "video", "shape": [H, W, 3], "names": ["height", "width", "rgb"],
            "info": {"video.fps": fps, "video.codec": "h264", "video.height": H,
                     "video.width": W, "video.channels": 3, "video.pix_fmt": "yuv420p",
                     "video.is_depth_map": False, "has_audio": False},
        },
        f"camera_intrinsics.{EXT_NAME}": {"dtype": "float32", "shape": [9], "names": None},
        f"camera_extrinsics.{EXT_NAME}": {"dtype": "float32", "shape": [16], "names": None},
    }
    info = {
        "codebase_version": "v2.1", "robot_type": "franka",
        "total_episodes": n_eps, "total_frames": n_frames, "total_tasks": len(src_tasks),
        "total_videos": n_eps, "total_chunks": 1, "chunks_size": 1000,
        "fps": int(round(fps)), "splits": {"train": f"0:{n_eps}"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": feats,
        "camera_mapping": {"exterior": f"{IMG_PREFIX}{EXT_NAME}"},
    }
    (out / "meta").mkdir(parents=True, exist_ok=True)
    (out / "meta" / "info.json").write_text(json.dumps(info, indent=1, ensure_ascii=False))
    # real per-episode instructions, one line per task_index (verbatim from source).
    with (out / "meta" / "tasks.jsonl").open("w") as f:
        for ti in sorted(src_tasks):
            f.write(json.dumps({"task_index": ti, "task": src_tasks[ti]}, ensure_ascii=False) + "\n")
    print(f"[libero2aligned] {suite_name}: {n_eps} eps, {n_frames} frames, "
          f"{len(src_tasks)} tasks (used {len(used_tasks)}) -> {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="LIBERO suite lerobot dir")
    ap.add_argument("--calib", required=True, help="per-suite agentview calib json")
    ap.add_argument("--out", required=True, help="aligned output task dir")
    ap.add_argument("--suite-name", required=True)
    ap.add_argument("--euler-order", default="xyz")
    ap.add_argument("--max-episodes", type=int, default=None)
    args = ap.parse_args()
    convert(args.src, args.calib, args.out, args.suite_name,
            euler_order=args.euler_order, max_episodes=args.max_episodes)


if __name__ == "__main__":
    main()
