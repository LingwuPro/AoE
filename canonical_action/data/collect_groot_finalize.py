"""Finalize GR00T live-collected episodes into aligned LeRobot (canonical_vla env).

collect_groot.py (robocasa env, no pyarrow) stages per-episode npz (cart 12-d, grip 2-d,
K 9, E 16, success) + already-encoded cam_high_rgb mp4. This stage (canonical_vla, has
pandas+pyarrow) reads the staged npz/run_meta and writes the LeRobot parquet + meta so
the result is a normal aligned task dir consumable by build_camera_scale/build_norm.

Run:
  CV=.../conda_env/canonical_vla/bin/python
  $CV -m canonical_action.data.collect_groot_finalize \
      --root canonical_action/out/sim2aligned/datasets_groot_live --task PnPCanToDrawerClose
  (omit --task to finalize every task dir under --root)
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path

import numpy as np

CART_KEY = "observation.state.cartesian_position"
GRIP_KEY = "observation.state.gripper_position"
EXT_NAME = "cam_high_rgb"
IMG_PREFIX = "observation.images."
RES = 256


def _info(outdir, n_eps, n_frames, fps, vH=RES, vW=RES):
    feats = {
        CART_KEY: {"dtype": "float32", "shape": [12], "names": None},
        GRIP_KEY: {"dtype": "float32", "shape": [2], "names": None},
        f"{IMG_PREFIX}{EXT_NAME}": {"dtype": "video", "shape": [vH, vW, 3],
            "names": ["height", "width", "rgb"],
            "info": {"video.fps": float(fps), "video.codec": "h264", "video.height": vH,
                     "video.width": vW, "video.channels": 3, "video.pix_fmt": "yuv420p",
                     "video.is_depth_map": False, "has_audio": False}},
        f"camera_intrinsics.{EXT_NAME}": {"dtype": "float32", "shape": [9], "names": None},
        f"camera_extrinsics.{EXT_NAME}": {"dtype": "float32", "shape": [16], "names": None},
    }
    return {"codebase_version": "v2.1", "robot_type": "gr1",
            "total_episodes": n_eps, "total_frames": n_frames, "total_tasks": 1,
            "total_videos": n_eps, "total_chunks": 1, "chunks_size": 1000,
            "fps": int(round(fps)), "splits": {"train": f"0:{n_eps}"},
            "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
            "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
            "features": feats, "camera_mapping": {"exterior": f"{IMG_PREFIX}{EXT_NAME}"}}


def finalize_task(task_dir: Path):
    import pandas as pd
    staged = task_dir / "_staged"
    rm = json.loads((staged / "run_meta.json").read_text())
    fps = rm["fps"]
    npzs = sorted(glob.glob(str(staged / "episode_*.npz")))
    n_eps = n_frames = 0
    ep_records = []
    for nf in npzs:
        epi = int(os.path.basename(nf).split("_")[1].split(".")[0])
        d = np.load(nf)
        cart = d["cart"].astype(np.float32); grip = d["grip"].astype(np.float32)
        K = d["K"].astype(np.float32).reshape(9); E = d["E"].astype(np.float32)  # (T,16)
        success = bool(d["success"][0])
        T = len(cart)
        # confirm the mp4 exists (encoded by the collect stage)
        vpath = task_dir / "videos" / "chunk-000" / f"{IMG_PREFIX}{EXT_NAME}" / f"episode_{epi:06d}.mp4"
        if not vpath.exists():
            print(f"[finalize] {task_dir.name} ep{epi}: missing video, skip"); continue
        cols = {
            CART_KEY: [cart[t] for t in range(T)],
            GRIP_KEY: [grip[t] for t in range(T)],
            f"camera_intrinsics.{EXT_NAME}": [K for _ in range(T)],
            f"camera_extrinsics.{EXT_NAME}": [E[t] for t in range(T)],
            "timestamp": (np.arange(T, dtype=np.float32) / fps).tolist(),
            "frame_index": list(range(T)), "episode_index": [epi] * T,
            "index": [n_frames + t for t in range(T)], "task_index": [0] * T,
        }
        opq = task_dir / "data" / "chunk-000" / f"episode_{epi:06d}.parquet"
        opq.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(cols).to_parquet(opq, index=False)
        ep_records.append({"episode_index": epi, "length": T, "success": success})
        n_eps += 1; n_frames += T
    if n_eps == 0:
        print(f"[finalize] {task_dir.name}: no episodes"); return
    (task_dir / "meta").mkdir(parents=True, exist_ok=True)
    (task_dir / "meta" / "info.json").write_text(
        json.dumps(_info(task_dir, n_eps, n_frames, fps), indent=1, ensure_ascii=False))
    (task_dir / "meta" / "tasks.jsonl").write_text(
        json.dumps({"task_index": 0, "task": rm["task"]}, ensure_ascii=False) + "\n")
    (task_dir / "meta" / "episodes.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in ep_records) + "\n")
    n_succ = sum(r["success"] for r in ep_records)
    print(f"[finalize] {task_dir.name}: {n_eps} eps ({n_succ} success), {n_frames} frames", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--task", default=None)
    args = ap.parse_args()
    root = Path(args.root)
    if args.task:
        finalize_task(root / args.task)
    else:
        for d in sorted(root.iterdir()):
            if (d / "_staged" / "run_meta.json").exists():
                finalize_task(d)


if __name__ == "__main__":
    main()
