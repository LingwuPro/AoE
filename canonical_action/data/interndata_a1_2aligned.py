"""InternData-A1 -> aligned LeRobot (absuv_dual) via per-frame CAMERA-frame baking.

A1 is already LeRobot v2.1 with per-frame camera_intrinsics/extrinsics.{head,hand_*} +
cartesian_position (per arm 7 = pos(3)+quat(4)) + arm_base_offset(4x4) + gripper + real
tasks.jsonl/task_index. absuv needs the EE projected to HEAD pixels. Verified convention
(by viz, marker on the gripper): EE_world = arm_base_offset @ EE_armbase; world->cam =
inv(camera_extrinsics.head).

To make the fixed-E aligned pipeline exact WITHOUT relying on its extrinsic-direction guesser,
we BAKE (same trick as egodex2aligned): express each arm's EE in THAT FRAME'S head camera
coords, T_cam_ee = inv(E_head) @ arm_base_offset @ T_armbase_ee, and store IDENTITY extrinsics
+ the head K. Then projecting any row's baked EE with identity E + K is the correct per-frame
head pixel -- camera motion / base offset fully absorbed, so pair start/end frames both project
right. cartesian stored as [pos(3), euler_xyz(3)] per arm (lr._decode_arm layout). gripper kept.

Output = standard aligned leaf per A1 task, discovered like the sim2aligned sets. Two arms:
franka is single-arm (n_arm=1); genie1/lift2/split_aloha are dual (n_arm=2). Head camera only.

Run (canonical_vla env: pandas + scipy + av):
  python -m canonical_action.data.interndata_a1_2aligned \
    --src .../InternData-A1/franka --out canonical_action/out/interndata_a1_2aligned/a1_franka --workers 32
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

EXT_NAME = "head"
IMG_PREFIX = "observation.images."
CART_KEY = "observation.state.cartesian_position"
GRIP_KEY = "observation.state.gripper_position"
OFFSET_KEY = "observation.state.arm_base_offset"
SRC_INTR = "camera_intrinsics.head"
SRC_EXTR = "camera_extrinsics.head"
SRC_HEAD_VIDEO = "observation.images.head"
E_IDENT = np.eye(4, dtype=np.float32).reshape(-1)


def _quatR(q):
    x, y, z, w = q
    n = np.sqrt(x * x + y * y + z * z + w * w) or 1.0
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]], np.float64)


def _episode(pq):
    """Read one A1 episode parquet -> (T, cart_baked(T,6*n_arm), grip(T,n_arm), K9, ep_ti)."""
    import pandas as pd
    from scipy.spatial.transform import Rotation as Rot
    df = pd.read_parquet(pq)
    cart = np.stack(df[CART_KEY].values).astype(np.float64)          # (T, 7*n_arm)
    n_arm = cart.shape[1] // 7
    grip = np.stack(df[GRIP_KEY].values).astype(np.float64)          # (T, n_arm)
    off = np.stack(df[OFFSET_KEY].values).astype(np.float64)         # (T, 16)
    E = np.stack(df[SRC_EXTR].values).astype(np.float64)            # (T, 16) head extrinsics
    K = np.stack(df[SRC_INTR].values).astype(np.float32)            # (T, 9)
    ti = int(df["task_index"].iloc[0]) if "task_index" in df.columns else 0
    T = len(cart)
    baked = np.zeros((T, 6 * n_arm), np.float32)
    for t in range(T):
        offT = off[t].reshape(4, 4)
        w2c = np.linalg.inv(E[t].reshape(4, 4))                     # world->cam (head)
        for a in range(n_arm):
            s = cart[t, a * 7:a * 7 + 7]
            Tee = np.eye(4); Tee[:3, :3] = _quatR(s[3:7]); Tee[:3, 3] = s[:3]
            Tcam = w2c @ offT @ Tee                                 # EE in head-camera frame
            baked[t, a * 6:a * 6 + 3] = Tcam[:3, 3]
            baked[t, a * 6 + 3:a * 6 + 6] = Rot.from_matrix(Tcam[:3, :3]).as_euler("xyz")
    return T, baked, grip.astype(np.float32), K, ti


def _convert_episode(args):
    hdf5_ignore, pq, leaf, src_leaf = args
    import pandas as pd
    ep = int(os.path.basename(pq).split("_")[-1].split(".")[0])
    src_vid = glob.glob(os.path.join(src_leaf, "videos", "chunk-*",
                                     SRC_HEAD_VIDEO, f"episode_{ep:06d}.mp4"))
    if not src_vid:
        return (-1, ep)
    out_pq = os.path.join(leaf, "data", "chunk-000", f"episode_{ep:06d}.parquet")
    if os.path.exists(out_pq):
        return (0, ep)
    try:
        T, baked, grip, K, ti = _episode(pq)
    except Exception as e:
        return (-2, ep)
    cols = {
        CART_KEY: [baked[t] for t in range(T)],
        GRIP_KEY: [grip[t] for t in range(T)],
        f"camera_intrinsics.{EXT_NAME}": [K[t] for t in range(T)],
        f"camera_extrinsics.{EXT_NAME}": [E_IDENT for _ in range(T)],
        "task_index": [ti] * T,
        "timestamp": (np.arange(T, dtype=np.float32) / 30.0).tolist(),
        "frame_index": list(range(T)),
        "episode_index": [ep] * T,
        "index": list(range(T)),
    }
    os.makedirs(os.path.dirname(out_pq), exist_ok=True)
    pd.DataFrame(cols).to_parquet(out_pq, index=False)
    link = os.path.join(leaf, "videos", "chunk-000", f"{IMG_PREFIX}{EXT_NAME}", f"episode_{ep:06d}.mp4")
    os.makedirs(os.path.dirname(link), exist_ok=True)
    if not (os.path.exists(link) or os.path.islink(link)):
        os.symlink(os.path.abspath(src_vid[0]), link)
    return (T, ep)


def _head_hw(src_leaf):
    info = json.load(open(os.path.join(src_leaf, "meta", "info.json")))
    sh = info["features"][SRC_HEAD_VIDEO]["shape"]
    return int(sh[0]), int(sh[1])


def _write_meta(leaf, src_leaf, n_eps, n_frames, n_arm):
    H, W = _head_hw(src_leaf)
    cart_dim, grip_dim = 6 * n_arm, n_arm
    feats = {
        f"{IMG_PREFIX}{EXT_NAME}": {"dtype": "video", "shape": [H, W, 3], "names": ["h", "w", "c"],
            "info": {"video.fps": 30.0, "video.codec": "h264", "video.height": H, "video.width": W,
                     "video.channels": 3, "video.pix_fmt": "yuv420p", "video.is_depth_map": False,
                     "has_audio": False}},
        CART_KEY: {"dtype": "float32", "shape": [cart_dim], "names": None},
        GRIP_KEY: {"dtype": "float32", "shape": [grip_dim], "names": None},
        f"camera_intrinsics.{EXT_NAME}": {"dtype": "float32", "shape": [9], "names": None},
        f"camera_extrinsics.{EXT_NAME}": {"dtype": "float32", "shape": [16], "names": None},
    }
    # tasks.jsonl copied verbatim from the source (real instructions, task_index preserved)
    src_tasks = os.path.join(src_leaf, "meta", "tasks.jsonl")
    n_tasks = 1
    os.makedirs(os.path.join(leaf, "meta"), exist_ok=True)
    if os.path.isfile(src_tasks):
        shutil.copyfile(src_tasks, os.path.join(leaf, "meta", "tasks.jsonl"))
        n_tasks = sum(1 for _ in open(src_tasks) if _.strip())
    info = {"codebase_version": "v2.1", "robot_type": "interndata_a1", "fps": 30,
            "total_episodes": n_eps, "total_frames": int(n_frames), "total_tasks": n_tasks,
            "total_videos": n_eps, "total_chunks": 1, "chunks_size": 1000,
            "a1_camera_baked": True,          # EE baked into per-frame head-cam frame, identity E
            "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
            "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
            "features": feats, "camera_mapping": {"exterior": f"{IMG_PREFIX}{EXT_NAME}"}}
    open(os.path.join(leaf, "meta", "info.json"), "w").write(json.dumps(info, indent=1, ensure_ascii=False))


def convert(src, out, workers, max_tasks=0, max_eps=0):
    src = src.rstrip("/"); out = out.rstrip("/")
    task_dirs = sorted(d for d in glob.glob(os.path.join(src, "*")) if os.path.isdir(d)
                       and os.path.isfile(os.path.join(d, "meta", "info.json")))
    if max_tasks:
        task_dirs = task_dirs[:max_tasks]
    print(f"[a1] {os.path.basename(src)}: {len(task_dirs)} task leaves -> {out} ({workers} workers)")
    grand_eps = grand_frames = 0
    for td in task_dirs:
        tname = os.path.basename(td)
        leaf = os.path.join(out, tname)
        pqs = sorted(glob.glob(os.path.join(td, "data", "chunk-*", "episode_*.parquet")),
                     key=lambda p: int(os.path.basename(p).split("_")[-1].split(".")[0]))
        if max_eps:
            pqs = pqs[:max_eps]
        if not pqs:
            continue
        # n_arm from the first parquet
        import pandas as pd
        n_arm = np.stack(pd.read_parquet(pqs[0], columns=[CART_KEY])[CART_KEY].values).shape[1] // 7
        jobs = [(None, pq, leaf, td) for pq in pqs]
        n_ok = n_frames = 0
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for fut in as_completed([ex.submit(_convert_episode, j) for j in jobs]):
                nf, ep = fut.result()
                if nf > 0:
                    n_ok += 1; n_frames += nf
                elif nf == 0:
                    n_ok += 1                          # resumed
        if n_ok == 0:
            continue
        n_files = len(glob.glob(os.path.join(leaf, "data", "chunk-000", "*.parquet")))
        _write_meta(leaf, td, n_files, n_frames, n_arm)
        grand_eps += n_files; grand_frames += n_frames
        print(f"[a1] {tname}: {n_files} eps, {n_frames} frames, n_arm={n_arm}", flush=True)
    print(f"[a1] DONE {os.path.basename(src)}: {grand_eps} eps, {grand_frames} frames -> {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="A1 embodiment dir (contains <task>/meta,data,videos)")
    ap.add_argument("--out", required=True, help="output root for this embodiment (a1_<emb>)")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--max-tasks", type=int, default=0)
    ap.add_argument("--max-episodes-per-task", type=int, default=0)
    args = ap.parse_args()
    convert(args.src, args.out, args.workers, args.max_tasks, args.max_episodes_per_task)


if __name__ == "__main__":
    main()
