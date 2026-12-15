"""Prepare a LIBERO suite's demos as Cosmos-Predict2 GR00T training data.

Reads LIBERO demo hdf5 (openvla-oft format: obs/agentview_rgb + problem_info
language) and writes the Cosmos benchmark_train layout:

    <out>/<suite>/videos/<task>__demo<i>.mp4     (square, matches rollout orientation)
    <out>/<suite>/metas/<task>__demo<i>.txt      (language instruction)

then run scripts.get_t5_embeddings_from_groot_dataset to add t5_xxl/*.pickle.

Frames are flipped [::-1, ::-1] to match eval_sim/rollout_libero.py's live
agentview convention, so a Cosmos model trained here consumes the SAME orientation
as the reset init-frame it will later be prompted with (and that the canonical-action
IDM was trained on). Square resize keeps the pinhole K isotropic for MAE back-projection.

Run in the canonical_vla env (h5py + cv2). Usage:
    python -m canonical_action.dreamgen.prep_libero_cosmos \
        --suite libero_goal --max-demos 30 --size 480 --fps 16 \
        --datasets <LIBERO datasets dir> \
        --out <cosmos-predict2>/datasets/benchmark_train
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


def _instruction(h5) -> str:
    pi = h5["data"].attrs.get("problem_info")
    if pi is not None:
        try:
            return json.loads(pi)["language_instruction"]
        except Exception:
            pass
    return ""


def _write_mp4(path, frames_u8, fps):
    T, H, W = frames_u8.shape[:3]
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    for f in frames_u8:
        vw.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    vw.release()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="libero_goal")
    ap.add_argument("--datasets", required=True, help="LIBERO datasets dir (has <suite>/*.hdf5)")
    ap.add_argument("--out", required=True, help="cosmos benchmark_train dir")
    ap.add_argument("--max-demos", type=int, default=30, help="demos per task (<=50)")
    ap.add_argument("--size", type=int, default=480, help="square output side")
    ap.add_argument("--fps", type=int, default=16)
    ap.add_argument("--min-frames", type=int, default=93, help="skip demos shorter than this")
    args = ap.parse_args()

    src = os.path.join(args.datasets, args.suite)
    hdf5s = sorted(glob.glob(os.path.join(src, "*.hdf5")))
    if not hdf5s:
        raise RuntimeError(f"no hdf5 under {src}")
    vid_dir = Path(args.out) / args.suite / "videos"
    meta_dir = Path(args.out) / args.suite / "metas"
    vid_dir.mkdir(parents=True, exist_ok=True); meta_dir.mkdir(parents=True, exist_ok=True)

    n_vid = 0; n_skip = 0
    csv_rows = ["video_filename,prompt"]
    for hp in hdf5s:
        stem = os.path.basename(hp).replace("_demo.hdf5", "").replace(".hdf5", "")
        with h5py.File(hp, "r") as h:
            instr = _instruction(h)
            demos = sorted(h["data"].keys(), key=lambda k: int(k.split("_")[-1]))
            for di, dk in enumerate(demos[: args.max_demos]):
                rgb = h["data"][dk]["obs"]["agentview_rgb"][()]        # (T,128,128,3) u8
                if len(rgb) < args.min_frames:
                    n_skip += 1; continue
                rgb = rgb[:, ::-1, ::-1, :]                             # match rollout orientation
                if rgb.shape[1] != args.size:
                    rgb = np.stack([cv2.resize(f, (args.size, args.size),
                                    interpolation=cv2.INTER_AREA) for f in rgb])
                name = f"{stem}__demo{di}"
                _write_mp4(str(vid_dir / f"{name}.mp4"), np.ascontiguousarray(rgb), args.fps)
                (meta_dir / f"{name}.txt").write_text(instr)
                csv_rows.append(f"{name}.mp4,{instr}")
                n_vid += 1
        print(f"[ok] {stem}: instr='{instr}'  demos<= {args.max_demos}")
    # metadata.csv is what scripts.get_t5_embeddings_from_groot_dataset actually reads.
    (Path(args.out) / args.suite / "metadata.csv").write_text("\n".join(csv_rows) + "\n")
    print(f"[done] {n_vid} videos, {n_skip} skipped (<{args.min_frames} frames) -> {vid_dir.parent}")


if __name__ == "__main__":
    main()
