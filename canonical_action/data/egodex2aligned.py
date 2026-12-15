"""EgoDex -> aligned LeRobot format for absuv_dual pretraining.

EgoDex (human_ego_data/egodex) is EGOCENTRIC: the head camera moves every frame
(transforms/camera is per-frame cam->world). The absuv pipeline reads ONE camera E per
episode and projects both endpoints of a pair with it -- wrong for a moving camera. Fix
WITHOUT touching the core: express each hand pose in THAT FRAME'S camera coordinates
(T_cam_hand = inv(cam_i) @ hand_world_i) and store IDENTITY extrinsics + the fixed EgoDex
intrinsic. Then projecting any row's baked point with identity E + K gives the correct
per-frame gripper pixel -- the camera motion is fully absorbed into the point, so the
existing fixed-E-per-episode projection is exact for both a pair's start and end frames.

Output = standard aligned leaf (meta/info.json, data/chunk-000/episode_*.parquet, video
symlink), discovered by lerobot_data.find_tasks like DROID/calvin. Two arms: arm0=left
hand, arm1=right hand (wrist pose = EE; gripper = thumb-tip<->index-tip distance).

STRICTLY READ-ONLY on source (parquet is written under OUR out/, mp4 is symlinked).

  python -m canonical_action.data.egodex2aligned \
    --src /.../human_ego_data/egodex/part1 --out canonical_action/out/egodex2aligned/egodex_part1 \
    --max-tasks 0 --max-episodes-per-task 0
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

import h5py
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation as Rot

EXT_NAME = "head"
IMG_PREFIX = "observation.images."
CART_KEY = "observation.state.cartesian_position"
GRIP_KEY = "observation.state.gripper_position"

# EgoDex fixed intrinsic for 1920x1080 (camera/intrinsic is empty in the files);
# validated empirically (projected wrist lands on the hand, 0.81-1.00 in-frame).
W_NAT, H_NAT = 1920, 1080
K = np.array([736.6, 0.0, 960.0, 0.0, 736.6, 540.0, 0.0, 0.0, 1.0], dtype=np.float32)
E_IDENT = np.eye(4, dtype=np.float32).reshape(-1)

ARMS = [("left", "transforms/leftHand", "transforms/leftThumbTip", "transforms/leftIndexFingerTip"),
        ("right", "transforms/rightHand", "transforms/rightThumbTip", "transforms/rightIndexFingerTip")]


def _episode(hdf5: str):
    with h5py.File(hdf5, "r") as h:
        cam = np.asarray(h["transforms/camera"], np.float64)          # (T,4,4) cam->world
        arms = []
        for _, wristk, thumbk, idxk in ARMS:
            Tw = np.asarray(h[wristk], np.float64)                     # (T,4,4) hand->world
            thumb = np.asarray(h[thumbk], np.float64)[:, :3, 3]
            idx = np.asarray(h[idxk], np.float64)[:, :3, 3]
            arms.append((Tw, np.linalg.norm(thumb - idx, axis=1)))     # (Tw, grip-aperture m)
    T = len(cam)
    Winv = np.linalg.inv(cam)                                          # (T,4,4) world->cam
    cart = np.zeros((T, 12), np.float64)
    grip = np.zeros((T, 2), np.float64)
    for a, (Tw, ap) in enumerate(arms):
        Tc = Winv @ Tw                                                # hand in THIS frame's cam
        cart[:, a * 6:a * 6 + 3] = Tc[:, :3, 3]
        cart[:, a * 6 + 3:a * 6 + 6] = Rot.from_matrix(Tc[:, :3, :3]).as_euler("xyz")
        grip[:, a] = ap
    return T, cart, grip


def _convert_episode(args):
    """Worker: convert ONE episode's hdf5 -> parquet + video symlink. Returns (frames, instr)
    or (-1, "") on skip. task_index is stamped 0 here and remapped by instruction in convert()."""
    hdf5, leaf = args
    ep = int(os.path.basename(hdf5).split(".")[0])
    mp4 = hdf5.replace(".hdf5", ".mp4")
    out_pq = os.path.join(leaf, "data", "chunk-000", f"episode_{ep:06d}.parquet")
    if not os.path.exists(mp4):
        return (-1, "")
    # per-episode instruction (EgoDex llm_description; fall back to description / task folder)
    try:
        with h5py.File(hdf5, "r") as h:
            instr = h.attrs.get("llm_description") or h.attrs.get("description") or ""
        instr = str(instr).strip()
    except Exception:
        instr = ""
    if not instr:
        instr = os.path.basename(leaf).replace("_", " ")
    if os.path.exists(out_pq):
        return (0, instr)                                    # resume: already done
    try:
        T, cart, grip = _episode(hdf5)
    except Exception:
        return (-1, "")
    pd.DataFrame({
        CART_KEY: [cart[t].astype(np.float32) for t in range(T)],
        GRIP_KEY: [grip[t].astype(np.float32) for t in range(T)],
        f"camera_intrinsics.{EXT_NAME}": [K for _ in range(T)],
        f"camera_extrinsics.{EXT_NAME}": [E_IDENT for _ in range(T)],
        "task_index": [0] * T,
    }).to_parquet(out_pq, index=False)
    link = os.path.join(leaf, "videos", "chunk-000", f"{IMG_PREFIX}{EXT_NAME}", f"episode_{ep:06d}.mp4")
    if not (os.path.exists(link) or os.path.islink(link)):
        os.symlink(os.path.abspath(mp4), link)
    return (T, instr)


def _write_info(leaf, n, n_tasks, n_frames):
    feats = {
        f"{IMG_PREFIX}{EXT_NAME}": {"dtype": "video", "shape": [H_NAT, W_NAT, 3], "names": ["h", "w", "c"]},
        CART_KEY: {"dtype": "float32", "shape": [12], "names": None},
        GRIP_KEY: {"dtype": "float32", "shape": [2], "names": None},
        f"camera_intrinsics.{EXT_NAME}": {"dtype": "float32", "shape": [9], "names": None},
        f"camera_extrinsics.{EXT_NAME}": {"dtype": "float32", "shape": [16], "names": None},
    }
    info = {"codebase_version": "v2.1", "robot_type": "egodex_hands", "fps": 30,
            "total_episodes": n, "total_frames": int(n_frames), "total_tasks": int(n_tasks),
            "total_videos": n, "total_chunks": 1, "chunks_size": 1000,
            # cart/extrinsics are baked into the per-frame CAMERA frame (identity E), so the
            # fixed-E-per-episode projection is exact even though the head camera moves.
            "egodex_camera_baked": True,
            "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
            "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
            "features": feats, "camera_mapping": {"exterior": f"{IMG_PREFIX}{EXT_NAME}"}}
    os.makedirs(os.path.join(leaf, "meta"), exist_ok=True)
    open(os.path.join(leaf, "meta", "info.json"), "w").write(json.dumps(info, indent=1))


def convert(src: str, out: str, max_tasks: int, max_eps: int, workers: int = 16) -> None:
    tasks = sorted(d for d in glob.glob(os.path.join(src, "*")) if os.path.isdir(d))
    if max_tasks:
        tasks = tasks[:max_tasks]
    outp = out.rstrip("/")
    jobs = []
    leaves = {}
    job_leaf = {}                                          # hdf5 -> leaf (to group results)
    for tdir in tasks:
        tname = os.path.basename(tdir)
        eps = sorted(glob.glob(os.path.join(tdir, "*.hdf5")),
                     key=lambda p: int(os.path.basename(p).split(".")[0]))
        if max_eps:
            eps = eps[:max_eps]
        leaf = os.path.join(outp, tname)
        os.makedirs(os.path.join(leaf, "data", "chunk-000"), exist_ok=True)
        os.makedirs(os.path.join(leaf, "videos", "chunk-000", f"{IMG_PREFIX}{EXT_NAME}"), exist_ok=True)
        leaves[leaf] = [e for e in eps if os.path.exists(e.replace(".hdf5", ".mp4"))]
        for e in eps:
            jobs.append((e, leaf)); job_leaf[e] = leaf
    print(f"[egodex] {len(tasks)} tasks, {len(jobs)} episodes -> {outp} ({workers} workers)")
    done = total_frames = 0
    # per-leaf: {ep -> instr}, and running frame count
    leaf_ep_instr: dict[str, dict[int, str]] = {lf: {} for lf in leaves}
    leaf_frames: dict[str, int] = {lf: 0 for lf in leaves}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        fut2meta = {ex.submit(_convert_episode, j): j for j in jobs}
        for i, f in enumerate(as_completed(fut2meta)):
            hdf5, leaf = fut2meta[f]
            ep = int(os.path.basename(hdf5).split(".")[0])
            nf, instr = f.result()
            if nf >= 0:
                done += 1; total_frames += nf; leaf_frames[leaf] += nf
                leaf_ep_instr[leaf][ep] = instr
            if (i + 1) % 2000 == 0:
                print(f"  {i+1}/{len(jobs)} episodes ({done} written)", flush=True)
    # per-leaf: dedup instructions -> task_index, stamp parquet, write tasks.jsonl + info
    for leaf in leaves:
        ep_instr = leaf_ep_instr[leaf]
        if not ep_instr:
            continue
        instr2idx: dict[str, int] = {}
        for ep in sorted(ep_instr):
            ins = ep_instr[ep]
            if ins not in instr2idx:
                instr2idx[ins] = len(instr2idx)
        for ep, ins in ep_instr.items():
            pq = os.path.join(leaf, "data", "chunk-000", f"episode_{ep:06d}.parquet")
            try:
                df = pd.read_parquet(pq)
                ti = instr2idx[ins]
                if not (df["task_index"] == ti).all():
                    df["task_index"] = ti
                    df.to_parquet(pq, index=False)
            except Exception as e:
                print(f"[egodex] stamp {leaf} ep{ep} FAIL: {e}")
        os.makedirs(os.path.join(leaf, "meta"), exist_ok=True)
        with open(os.path.join(leaf, "meta", "tasks.jsonl"), "w") as fjs:
            for ins, idx in sorted(instr2idx.items(), key=lambda kv: kv[1]):
                fjs.write(json.dumps({"task_index": idx, "task": ins}, ensure_ascii=False) + "\n")
        n = len(glob.glob(os.path.join(leaf, "data", "chunk-000", "*.parquet")))
        _write_info(leaf, n, len(instr2idx), leaf_frames[leaf])
    print(f"[egodex] done: {done} episodes, {total_frames} frames -> {outp}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="egodex part dir (contains <task>/<ep>.hdf5)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tasks", type=int, default=0, help="0 = all")
    ap.add_argument("--max-episodes-per-task", type=int, default=0, help="0 = all")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    convert(args.src, args.out, args.max_tasks, args.max_episodes_per_task, args.workers)
