"""Precompute a RAM (/dev/shm) frame cache for near-zero-cost training IO.

Why: at 8-GPU scale, 56 decode workers contending on shared beegfs + CPUs made
data-time ~97% (GPU-starved). The Agibot_G1 keyframe set is only ~13 GB at
224x224 — it fits entirely in RAM. We decode every needed frame ONCE into a
uint8 memmap on /dev/shm, precompute all labels, then training reads pure memory.

Artifacts (written to <cache_dir>, default /dev/shm/canon_cache_<tag>):
    frames.uint8        memmap (N_frames, H, W, 3)
    meta.npz            arrays: start_idx, end_idx (into frames), action (M,10),
                        state (M,9), scale (M,), task_id (M,), + task_names
This is built once per (tasks, stride, img_hw) combo; reused across runs.

Strictly READ-ONLY on the dataset root.
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from ..core import geometry as geo
from ..core import normalize as nz
from . import lerobot_data as lr
from .video_dataset_fast import _video_path, _ep_index_of, CAM_HIGH


def _plan_episode(args):
    """Worker: return (parquet, ep, frame_indices_needed, pairs) for one episode."""
    import pandas as pd
    task_path, task_name, arm, stride, parquet, ep = args
    df = pd.read_parquet(parquet, columns=[lr.CARTESIAN_KEY, lr.GRIPPER_KEY])
    cart = np.stack(df[lr.CARTESIAN_KEY].values).astype(np.float64)
    grip = np.stack(df[lr.GRIPPER_KEY].values).astype(np.float64) if lr.GRIPPER_KEY in df.columns else None
    T = len(cart)
    return (parquet, ep, T, cart, grip)


def build_cache(
    root: str,
    tasks: list[str] | None,
    norm_dir: str,
    out_dir: str,
    arm: int = 0,
    stride: int = 5,
    img_hw=(224, 224),
    max_episodes_per_task: int | None = 40,
    cam: str = CAM_HIGH,
    decode_workers: int = 32,
    action_space: str = "base_delta_m",
    unit_px: float = 80.0,
    z_scale_coef: float = 1.0,
):
    all_tasks = lr.find_tasks(root)
    if tasks:
        want = set(tasks)
        all_tasks = [t for t in all_tasks if f"{t.embodiment}/{t.task}" in want or t.task in want]
    all_tasks = [t for t in all_tasks if arm < max(1, lr.cartesian_width(t) // 6)]
    task_names = [t.name for t in all_tasks]
    tname2id = {n: i for i, n in enumerate(task_names)}

    # per-task scale
    norm_dir = Path(norm_dir)
    scale = {}
    for t in all_tasks:
        jp = norm_dir / f"{t.name}.json"
        scale[t.name] = float(json.loads(jp.read_text())["scale_s"]) if jp.exists() else 1.0

    # camera label spaces: resolve per-task exterior K/E + extrinsics ambiguity once.
    # Tasks without usable calibration are dropped from this cache.
    ext_calib: dict = {}
    camera_space = action_space in ("camera_pixel_dz", "camera_pixel_absuv_dz")
    if camera_space:
        from .video_dataset_fast import _resolve_ext_calib
        ext_video_key = cam if cam.startswith("observation.images.") else f"observation.images.{cam}"
        keep = []
        for t in all_tasks:
            ec = _resolve_ext_calib(t, ext_video_key, stride)
            if ec is not None:
                ext_calib[t.name] = ec
                keep.append(t)
        dropped = len(all_tasks) - len(keep)
        if dropped:
            print(f"[cache] camera_pixel_dz: dropped {dropped} task(s) lacking K/E")
        all_tasks = keep
        task_names = [t.name for t in all_tasks]
        tname2id = {n: i for i, n in enumerate(task_names)}

    # gather episode list
    ep_jobs = []
    for t in all_tasks:
        files = lr.episode_parquets(t)
        if max_episodes_per_task:
            files = files[:max_episodes_per_task]
        for f in files:
            ep = _ep_index_of(f)
            if _video_path(t, ep, cam) is not None:
                ep_jobs.append((t, f, ep))
    print(f"[cache] {len(ep_jobs)} episodes across {len(all_tasks)} tasks; decoding into {out_dir}")

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # First pass: count frames + pairs to size the memmap
    H, W = img_hw
    # decode each episode -> append its needed frames; build labels
    # we do this episode-by-episode with a process pool for decode parallelism.
    def decode_one(job):
        import decord
        t, parquet, ep = job
        import pandas as pd
        df = pd.read_parquet(parquet, columns=[lr.CARTESIAN_KEY, lr.GRIPPER_KEY])
        cart = np.stack(df[lr.CARTESIAN_KEY].values).astype(np.float64)
        grip = np.stack(df[lr.GRIPPER_KEY].values).astype(np.float64) if lr.GRIPPER_KEY in df.columns else None
        Tn = len(cart)
        vpath = _video_path(t, ep, cam)
        vr = decord.VideoReader(vpath, height=H, width=W, num_threads=2)
        nfr = len(vr)
        usable = min(Tn, nfr)
        if usable <= stride:
            return None
        ts = list(range(0, usable - stride, stride))
        need = sorted(set([x for x in ts] + [x + stride for x in ts]))
        frames = vr.get_batch(need).asnumpy().astype(np.uint8)  # (len(need),H,W,3)
        pos = {idx: k for k, idx in enumerate(need)}
        sl = slice(arm * 6, arm * 6 + 6)
        s = scale[t.name]
        ec = ext_calib.get(t.name) if camera_space else None
        labels = []
        for x in ts:
            x1 = x + stride
            T0 = lr._decode_arm(cart[x, sl]); T1 = lr._decode_arm(cart[x1, sl])
            g1 = float(grip[x1, arm]) if (grip is not None and grip.shape[1] > arm) else 0.0
            if ec is not None:
                K, E_eff, _tr = ec
                try:
                    if action_space == "camera_pixel_absuv_dz":
                        a = geo.abs_pair_to_absuv_dz(T0, T1, g1, K, E_eff, H, W, unit_px, z_scale_coef)
                    else:
                        a = geo.abs_pair_to_camera_delta(T0, T1, g1, K, E_eff, unit_px, z_scale_coef)
                except ValueError:
                    continue
            else:
                a = nz.self_normalize(geo.abs_pair_to_delta(T0, T1, g1), s)
            st = np.concatenate([geo.rot6d_encode(T0[:3, :3]), T0[:3, 3]])
            labels.append((pos[x], pos[x1], a.astype(np.float32), st.astype(np.float32),
                           np.float32(s), np.int64(tname2id[t.name])))
        return frames, labels

    # Decode episodes in parallel threads (decord releases GIL during decode).
    from concurrent.futures import ThreadPoolExecutor
    all_frames = []
    start_idx, end_idx, acts, states, scales, tids = [], [], [], [], [], []
    frame_offset = 0
    done = 0
    with ThreadPoolExecutor(max_workers=decode_workers) as ex:
        futs = {ex.submit(decode_one, job): job for job in ep_jobs}
        for fut in as_completed(futs):
            r = fut.result()
            done += 1
            if r is None:
                continue
            frames, labels = r
            all_frames.append(frames)
            base = frame_offset
            frame_offset += frames.shape[0]
            for (si, ei, a, st, s, tid) in labels:
                start_idx.append(base + si); end_idx.append(base + ei)
                acts.append(a); states.append(st); scales.append(s); tids.append(tid)
            if done % 100 == 0:
                print(f"[cache] decoded {done}/{len(ep_jobs)} episodes, "
                      f"{frame_offset} frames, {len(acts)} pairs", flush=True)

    frames_all = np.concatenate(all_frames, axis=0)  # (N,H,W,3) uint8
    print(f"[cache] total {frames_all.shape[0]} frames "
          f"({frames_all.nbytes/1e9:.1f} GB), {len(acts)} pairs")

    # write memmap + meta
    mm = np.memmap(out / "frames.uint8", dtype=np.uint8, mode="w+", shape=frames_all.shape)
    mm[:] = frames_all[:]
    mm.flush()
    np.savez(out / "meta.npz",
             shape=np.array(frames_all.shape),
             start_idx=np.array(start_idx, dtype=np.int64),
             end_idx=np.array(end_idx, dtype=np.int64),
             action=np.stack(acts), state=np.stack(states),
             scale=np.array(scales, dtype=np.float32),
             task_id=np.array(tids, dtype=np.int64),
             task_names=np.array(task_names),
             scale_map=np.array([scale[n] for n in task_names], dtype=np.float32))
    print(f"[cache] wrote {out}/frames.uint8 + meta.npz  (pairs={len(acts)})")
    return str(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--tasks", nargs="*", default=None)
    ap.add_argument("--norm-dir", default="canonical_action/out/norm")
    ap.add_argument("--out", default="/dev/shm/canon_cache_agibot")
    ap.add_argument("--arm", type=int, default=0)
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--max-episodes", type=int, default=40)
    ap.add_argument("--decode-workers", type=int, default=32)
    args = ap.parse_args()
    build_cache(args.root, args.tasks, args.norm_dir, args.out, arm=args.arm,
                stride=args.stride, max_episodes_per_task=args.max_episodes,
                decode_workers=args.decode_workers)


if __name__ == "__main__":
    main()
