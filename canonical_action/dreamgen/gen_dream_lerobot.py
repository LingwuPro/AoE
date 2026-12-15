"""DreamGen consumer #1 (the canonical one): label dream videos with per-stride
RELATIVE delta pseudo-actions via the canonical-action model as IDM, and pack them
into a LeRobot neural-trajectory dataset for downstream policy co-training.

This mirrors DreamGen's IDM_dump/dump_idm_actions.py but swaps its GR00T IDM for our
canonical-action model, and writes the action that model is *good* at: a per-frame
base-frame EE delta (dp 3 + rot6d 6 + grip 1 = 10-d, the spec action), NOT an absolute
pose. Relative deltas are exactly where the IDM is strong (~16mm lateral) and don't
suffer the monocular-depth drift that absolute-pose servo does -- so this is the right
consumer for the "dream as training data" path.

Per DreamGen convention the task string is prefixed "<DREAM>" so downstream training
can weight/identify neural trajectories.

Input: neural-trajectory npz (make_neural_traj.py). Output: a LeRobot v2.1 dataset
    <out>/
      data/chunk-000/episode_{i:06d}.parquet   # observation.state(0), action(10-d delta), timestamp, ...
      videos/chunk-000/observation.images.agentview/episode_{i:06d}.mp4
      meta/{info.json, episodes.jsonl, tasks.jsonl, modality.json}

Usage (canonical_vla env):
    python -m canonical_action.dreamgen.gen_dream_lerobot \
        --ckpt <run>/dino_groot_vla.pt \
        --traj-dir <dir of neural-traj npz> --arm left --stride 5 \
        --out canonical_action/out/dreamgen/lerobot/libero_spatial
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..core import geometry as geo
from ..data.viz_pred_vs_gt_gif import load_model, _predict_deltas, _longest_run
from ..eval_sim.gen_model_actions import _resize_u8

ACTION_DIM = 10                     # dp(3) + rot6d(6) + grip(1); the spec base-frame delta
CHUNK = 1000


def _write_mp4(path, frames_u8, fps=16):
    """H.264 / yuv420p via PyAV -- universally playable (browsers, QuickTime) and
    decodable by LeRobot/torchvision loaders. cv2's mp4v (FMP4) is neither."""
    import av
    T, H, W = frames_u8.shape[:3]
    container = av.open(path, mode="w")
    stream = container.add_stream("libx264", rate=fps)
    stream.width, stream.height = W, H
    stream.pix_fmt = "yuv420p"
    stream.options = {"crf": "18"}
    for f in frames_u8:
        frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(f), format="rgb24")
        for pkt in stream.encode(frame):
            container.mux(pkt)
    for pkt in stream.encode():          # flush
        container.mux(pkt)
    container.close()


def label_deltas(model, meta, device, traj_path, stride, arm_slice, grip_src="model",
                 grip_thresh=0.5):
    """dream npz -> (per-frame 10-d delta action array, frames, instruction)."""
    z = np.load(traj_path, allow_pickle=True)
    frames = z["frames"]
    H, W = int(frames.shape[1]), int(frames.shape[2])
    up = float(meta["unit_px"]); imsz = int(meta["img_size"])
    instr = str(z["instruction"]) if "instruction" in z else os.path.basename(traj_path)
    gt_grip = z["gt_grip"].astype(np.float64) if "gt_grip" in z else None
    T = int(frames.shape[0])

    anchors = list(range(0, T - stride, stride))
    if len(anchors) < 2:
        return None
    pairs = [(a, a + stride) for a in anchors]
    fids = sorted(set(anchors) | {a + stride for a in anchors})
    fr = {f: _resize_u8(np.ascontiguousarray(frames[f]), imsz) for f in fids}
    state_np = np.zeros((len(pairs), 9), np.float32)
    raw = _predict_deltas(model, device, fr, fr, pairs, state_np,
                          ncol=geo.ACTION_DIM_ABSUV, dual=True, arm_slot=arm_slice)  # (M,12)

    # per-PAIR base-frame delta: (du,dv)->image-plane, dz, rot6d, grip. We keep the
    # RELATIVE camera-plane delta (du,dv,dz) + rot6d + grip as the pseudo-action. No
    # absolute anchoring / depth integration -> no drift; this is the IDM's strong signal.
    # The action for frame b (the pair's end) is the delta that produced it.
    act = np.zeros((T, ACTION_DIM), np.float32)
    for k, (a, b) in enumerate(pairs):
        a10 = geo.absuv_to_camera_delta(raw[k], H, W, up)      # [du,dv,dz,rot6d(6),grip]
        du, dv, dz = a10[0], a10[1], a10[2]
        rot6 = a10[3:9]
        if grip_src == "gt" and gt_grip is not None:
            g = 1.0 if float(gt_grip[min(b, len(gt_grip) - 1)]) > 0 else 0.0
        else:
            g = 1.0 if float(a10[9]) > grip_thresh else 0.0
        act[b] = np.concatenate([[du, dv, dz], rot6, [g]]).astype(np.float32)
    # frames without a prediction (before first anchor / non-grid) keep zero delta (hold).
    return act, frames, instr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--traj-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arm", default="left", choices=["left", "right"])
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--grip-src", default="model", choices=["model", "gt"])
    ap.add_argument("--fps", type=int, default=16)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--dream-tag", default="<DREAM>", help="task-string prefix (DreamGen convention)")
    args = ap.parse_args()

    device = torch.device(args.device)
    model, meta = load_model(args.ckpt, device)
    arm_slice = 1 if args.arm == "right" else 0
    out = Path(args.out)
    (out / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)
    vid_key = "observation.images.agentview"
    (out / "videos" / "chunk-000" / vid_key).mkdir(parents=True, exist_ok=True)
    (out / "meta").mkdir(parents=True, exist_ok=True)

    task_to_idx = {}
    episodes = []
    total_frames = 0
    ep = 0
    for tp in sorted(glob.glob(os.path.join(args.traj_dir, "*.npz"))):
        r = label_deltas(model, meta, device, tp, args.stride, arm_slice, grip_src=args.grip_src)
        if r is None:
            print(f"[skip] {os.path.basename(tp)}: too short"); continue
        act, frames, instr = r
        task = f"{args.dream_tag}{instr}"
        if task not in task_to_idx:
            task_to_idx[task] = len(task_to_idx)
        Tlen = len(frames)
        df = pd.DataFrame({
            "observation.state": [np.zeros(9, np.float32)] * Tlen,
            "action": list(act),
            "timestamp": [i / args.fps for i in range(Tlen)],
            "frame_index": list(range(Tlen)),
            "episode_index": [ep] * Tlen,
            "index": list(range(total_frames, total_frames + Tlen)),
            "task_index": [task_to_idx[task]] * Tlen,
        })
        df.to_parquet(out / "data" / "chunk-000" / f"episode_{ep:06d}.parquet")
        _write_mp4(str(out / "videos" / "chunk-000" / vid_key / f"episode_{ep:06d}.mp4"),
                   np.ascontiguousarray(frames), args.fps)
        episodes.append({"episode_index": ep, "tasks": [task], "length": Tlen})
        total_frames += Tlen; ep += 1
        print(f"[ok] ep{ep-1}: T={Tlen} '{task}' |act|med={np.median(np.linalg.norm(act[:, :3], axis=1)):.3f}")

    # meta files
    with open(out / "meta" / "tasks.jsonl", "w") as f:
        for t, i in task_to_idx.items():
            f.write(json.dumps({"task_index": i, "task": t}) + "\n")
    with open(out / "meta" / "episodes.jsonl", "w") as f:
        for e in episodes:
            f.write(json.dumps(e) + "\n")
    info = {
        "robot_type": "dream_canonical", "codebase_version": "v2.1",
        "total_episodes": ep, "total_frames": total_frames,
        "total_tasks": len(task_to_idx), "total_videos": ep,
        "chunks_size": CHUNK, "total_chunks": 1, "fps": args.fps,
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": {
            "observation.state": {"dtype": "float32", "shape": [9]},
            "action": {"dtype": "float32", "shape": [ACTION_DIM],
                       "names": ["du", "dv", "dz", "r0", "r1", "r2", "r3", "r4", "r5", "grip"]},
            vid_key: {"dtype": "video", "shape": [meta["img_size"], meta["img_size"], 3]},
        },
    }
    (out / "meta" / "info.json").write_text(json.dumps(info, indent=2))
    # canonical-action modality: single agentview video, 9-d state, 10-d delta action
    modality = {
        "state": {"ee": {"start": 0, "end": 9}},
        "action": {"delta": {"start": 0, "end": ACTION_DIM}},
        "video": {vid_key: {"original_key": vid_key}},
        "annotation": {"human.task_description": {}},
    }
    (out / "meta" / "modality.json").write_text(json.dumps(modality, indent=2))
    print(f"[done] {ep} neural trajectories, {total_frames} frames, {len(task_to_idx)} tasks -> {out}")


if __name__ == "__main__":
    main()
