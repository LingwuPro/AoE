"""openvla LIBERO hdf5 -> aligned LeRobot (no LeRobot intermediate needed).

Same output contract as data/libero2aligned.py, but reads the raw openvla-oft hdf5
directly (obs/agentview_rgb, obs/ee_pos, obs/ee_ori, obs/gripper_states). Used to
build datasets_libero_90 for the simmix_libero90 pretraining run when no LeRobot
mirror of the suite exists.

Verified conventions (vs the existing datasets_libero that run15c trained on):
  * image orientation: agentview_rgb[::-1, ::-1] (corr 0.81 with datasets_libero;
    matches rollout_libero + the calib's FLIP4@inv(c2w) extrinsics).
  * resolution: 256 (the calib principal point is 128 = 256/2); hdf5 is 128 -> upscale.
  * ee_ori is LIBERO axis-angle; cartesian_position stores its equivalent Euler-xyz value.
  * gripper_position = gripper_states[:, 0].
  * K/E: the agentview camera is FIXED across all LIBERO suites (the 4 suite calibs
    are identical to ~1e-6), so one calib json serves libero_90.

Output: <out>/<task_stem>/{data/chunk-000/episode_*.parquet,
        videos/chunk-000/observation.images.cam_high_rgb/episode_*.mp4, meta/*}
one aligned task dir per hdf5 (90 leaves), mirroring datasets_libero's per-suite layout.

Run (canonical_vla env, MAE cwd):
  python -m canonical_action.data.libero_hdf5_to_aligned \
    --datasets <LIBERO datasets dir> --suite libero_90 \
    --calib canonical_action/out/sim_calib/libero_libero_object_calib.json \
    --out canonical_action/out/sim2aligned/datasets_libero_90 --size 256
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path

import cv2
import h5py
import numpy as np
import pandas as pd

from .libero_rotation import rotvec_to_euler

CART_KEY = "observation.state.cartesian_position"
GRIP_KEY = "observation.state.gripper_position"
EXT_NAME = "cam_high_rgb"
IMG_PREFIX = "observation.images."


def _instr(h5):
    try:
        return json.loads(h5["data"].attrs["problem_info"])["language_instruction"].strip()
    except Exception:
        return "libero task"


def _write_mp4(path, frames_u8, fps):
    T, H, W = frames_u8.shape[:3]
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    for f in frames_u8:
        vw.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    vw.release()


def convert_task(hp, calib, out_task, size, fps, max_demos):
    K = np.asarray(calib["exterior"]["K"], dtype=np.float32).reshape(9)
    E = np.asarray(calib["exterior"]["E"], dtype=np.float32).reshape(16)
    out_task = Path(out_task)
    (out_task / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)
    vdir = out_task / "videos" / "chunk-000" / f"{IMG_PREFIX}{EXT_NAME}"
    vdir.mkdir(parents=True, exist_ok=True)
    n_eps = 0
    n_frames = 0
    instr = "libero task"
    with h5py.File(hp, "r") as h:
        instr = _instr(h)
        demos = sorted(h["data"].keys(), key=lambda k: int(k.split("_")[-1]))
        for ep, dk in enumerate(demos[:max_demos] if max_demos else demos):
            o = h["data"][dk]["obs"]
            rgb = o["agentview_rgb"][()][:, ::-1, ::-1, :]        # match datasets_libero
            if rgb.shape[1] != size:
                rgb = np.stack([cv2.resize(f, (size, size), interpolation=cv2.INTER_AREA) for f in rgb])
            pos = o["ee_pos"][()].astype(np.float64)
            rotvec = o["ee_ori"][()].astype(np.float64)
            grip = o["gripper_states"][()].astype(np.float64)[:, 0]
            T = len(rgb)
            euler = rotvec_to_euler(rotvec)
            cart = np.concatenate([pos, euler], axis=1).astype(np.float32)
            # executable head (LIBERO OFT parity): 7-d DELTA EE action
            # [dx,dy,dz, rotation-vector delta, gripper] (openvla-oft `actions`), + 7-d proprio
            # state [ee_pos(3), rotation vector(3), gripper(1)]. Layout mirrors action.qpos so
            # AlignedVLMStream/model consume it identically; grip dim = 6 (see qpos_norm grip_idx).
            try:
                act = h["data"][dk]["actions"][()].astype(np.float32)     # (T,7) delta
            except Exception:
                act = np.zeros((T, 7), np.float32)
            if act.shape[1] != 7:                                        # guard odd formats
                a7 = np.zeros((T, 7), np.float32)
                a7[:, : min(7, act.shape[1])] = act[:, :7]
                act = a7
            exec_state = np.concatenate([pos, rotvec, grip[:, None]], axis=1).astype(np.float32)  # (T,7)
            _write_mp4(vdir / f"episode_{ep:06d}.mp4", np.ascontiguousarray(rgb), fps)
            cols = {
                CART_KEY: [cart[t] for t in range(T)],
                GRIP_KEY: [np.asarray([grip[t]], dtype=np.float32) for t in range(T)],
                "action.qpos": [act[min(t, len(act) - 1)] for t in range(T)],
                "observation.state.qpos": [exec_state[t] for t in range(T)],
                f"camera_intrinsics.{EXT_NAME}": [K for _ in range(T)],
                f"camera_extrinsics.{EXT_NAME}": [E for _ in range(T)],
                "timestamp": (np.arange(T, dtype=np.float32) / fps).tolist(),
                "frame_index": list(range(T)),
                "episode_index": [ep] * T,
                "index": [n_frames + t for t in range(T)],
                "task_index": [0] * T,
            }
            pd.DataFrame(cols).to_parquet(out_task / "data" / "chunk-000" / f"episode_{ep:06d}.parquet", index=False)
            n_eps += 1
            n_frames += T
    feats = {
        CART_KEY: {"dtype": "float32", "shape": [6], "names": None},
        GRIP_KEY: {"dtype": "float32", "shape": [1], "names": None},
        "action.qpos": {"dtype": "float32", "shape": [7], "names": None},
        "observation.state.qpos": {"dtype": "float32", "shape": [7], "names": None},
        f"{IMG_PREFIX}{EXT_NAME}": {"dtype": "video", "shape": [size, size, 3],
            "names": ["height", "width", "rgb"],
            "info": {"video.fps": fps, "video.codec": "h264", "video.height": size,
                     "video.width": size, "video.channels": 3, "video.pix_fmt": "yuv420p",
                     "video.is_depth_map": False, "has_audio": False}},
        f"camera_intrinsics.{EXT_NAME}": {"dtype": "float32", "shape": [9], "names": None},
        f"camera_extrinsics.{EXT_NAME}": {"dtype": "float32", "shape": [16], "names": None},
    }
    info = {"codebase_version": "v2.1", "robot_type": "franka", "total_episodes": n_eps,
            "total_frames": n_frames, "total_tasks": 1, "total_videos": n_eps,
            "total_chunks": 1, "chunks_size": 1000, "fps": int(round(fps)),
            "splits": {"train": f"0:{n_eps}"},
            "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
            "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
            "features": feats, "camera_mapping": {"exterior": f"{IMG_PREFIX}{EXT_NAME}"}}
    (out_task / "meta").mkdir(parents=True, exist_ok=True)
    (out_task / "meta" / "info.json").write_text(json.dumps(info, indent=1, ensure_ascii=False))
    (out_task / "meta" / "tasks.jsonl").write_text(
        json.dumps({"task_index": 0, "task": instr}, ensure_ascii=False) + "\n")
    return n_eps, n_frames, instr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", required=True)
    ap.add_argument("--suite", default="libero_90")
    ap.add_argument("--calib", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--max-demos", type=int, default=None)
    ap.add_argument("--max-tasks", type=int, default=None)
    args = ap.parse_args()
    calib = json.loads(Path(args.calib).read_text())
    hdf5s = sorted(glob.glob(os.path.join(args.datasets, args.suite, "*.hdf5")))
    if args.max_tasks:
        hdf5s = hdf5s[: args.max_tasks]
    tot_e = tot_f = 0
    for i, hp in enumerate(hdf5s):
        stem = os.path.basename(hp).replace("_demo.hdf5", "").replace(".hdf5", "")
        ne, nf, instr = convert_task(hp, calib, os.path.join(args.out, stem), args.size,
                                     args.fps, args.max_demos)
        tot_e += ne
        tot_f += nf
        print(f"[ok {i+1}/{len(hdf5s)}] {stem}: {ne} eps {nf} frames  '{instr[:50]}'")
    print(f"[done] {len(hdf5s)} tasks, {tot_e} eps, {tot_f} frames -> {args.out}")


if __name__ == "__main__":
    main()
