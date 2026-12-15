"""Build the neural-trajectory npz that gen_dream_targets consumes.

Two sources:

  from-bundle : a LIBERO demo bundle (rollout_libero.py --mode dump) reused as a
                *perfect dream* -- real rendered frames stand in for a Cosmos video.
                This is the validation path: it exercises the whole GT-pose-free
                labelling + closed-loop servo without a video world model, so any
                success drop vs. the GT-pose bundle path isolates exactly what the
                dream integration costs.

  from-mp4    : a Cosmos-Predict2 dream video (.mp4) + an init sidecar npz that
                carries the scene's true frame-0 EE pose and fixed camera (dumped
                once from the LIBERO reset of the held-out task). This is the real
                cross-task path.

Output npz schema (see gen_dream_targets):
    frames (T,H,W,3) u8 | K (3,3) | E (4,4) world->cam | anchor_pos (3,)
    anchor_rot (3,3) | resolution int | anchor_grip float | instruction str

Usage:
    # validation (no world model): every held-out demo bundle -> a "dream"
    python -m canonical_action.dreamgen.make_neural_traj from-bundle \
        --bundle-dir <task>/bundles --out <task>/dream_traj

    # real: cosmos dream mp4 + init sidecar -> a neural trajectory
    python -m canonical_action.dreamgen.make_neural_traj from-mp4 \
        --mp4 dream.mp4 --init init_<task>.npz --out <task>/dream_traj
"""
from __future__ import annotations

import argparse
import glob
import os
from pathlib import Path

import numpy as np


def _read_mp4(path: str) -> np.ndarray:
    """Decode an mp4 to (T,H,W,3) uint8 RGB. cv2 is always present in canonical_vla."""
    import cv2
    cap = cv2.VideoCapture(path)
    out = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        out.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    if not out:
        raise RuntimeError(f"no frames decoded from {path}")
    return np.stack(out)


def calibration_hw(init, frames):
    """Original pinhole dimensions before any full-frame resize."""
    if "calibration_hw" in init:
        return np.asarray(init["calibration_hw"], dtype=np.int64)
    if "resolution_hw" in init:
        return np.asarray(init["resolution_hw"], dtype=np.int64)
    if "resolution" in init:
        return np.repeat(int(init["resolution"]), 2)
    return np.asarray(frames.shape[1:3], dtype=np.int64)


def _save(out_dir, name, frames, K, E, anchor_pos, anchor_rot, anchor_grip, instruction,
          gt_grip=None, camera_hw=None):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / f"{name}.npz"
    payload = dict(frames=frames.astype(np.uint8), K=np.asarray(K, np.float64),
                   E=np.asarray(E, np.float64), anchor_pos=np.asarray(anchor_pos, np.float64),
                   anchor_rot=np.asarray(anchor_rot, np.float64),
                   resolution=int(frames.shape[1]), anchor_grip=float(anchor_grip),
                   calibration_hw=frames.shape[1:3] if camera_hw is None else camera_hw,
                   instruction=str(instruction))
    if gt_grip is not None:                      # per-frame GT gripper (validation only)
        payload["gt_grip"] = np.asarray(gt_grip, np.float64)
    np.savez(p, **payload)
    print(f"[ok] {name}: T={frames.shape[0]} {frames.shape[1]}x{frames.shape[2]} -> {p.name}")


def from_bundle(args):
    for bp in sorted(glob.glob(os.path.join(args.bundle_dir, "*.npz"))):
        name = os.path.splitext(os.path.basename(bp))[0]
        b = np.load(bp, allow_pickle=True)
        ext = b["ext"]
        ee_pos = b["ee_pos"].astype(np.float64); ee_rot = b["ee_rot"].astype(np.float64)
        # LIBERO OSC gripper command lives in gt_actions[:,6] (+1 close / -1 open);
        # the demo's frame-0 gripper is (near) open.
        g0 = float(np.sign(b["gt_actions"][0, 6])) if "gt_actions" in b else -1.0
        instr = str(b["lang"]) if "lang" in b else name
        gg = None
        if "gt_actions" in b:
            gg = np.sign(b["gt_actions"][:, 6]).astype(np.float64); gg[gg == 0] = -1.0
        _save(args.out, name, ext, b["K"], b["E"], ee_pos[0], ee_rot[0], g0, instr, gt_grip=gg)


def from_mp4(args):
    frames = _read_mp4(args.mp4)
    init = np.load(args.init, allow_pickle=True)
    name = args.name or os.path.splitext(os.path.basename(args.mp4))[0]
    instr = args.instruction or (str(init["instruction"]) if "instruction" in init else name)
    g0 = float(init["anchor_grip"]) if "anchor_grip" in init else -1.0
    _save(args.out, name, frames, init["K"], init["E"],
          init["anchor_pos"], init["anchor_rot"], g0, instr, camera_hw=calibration_hw(init, frames))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("from-bundle")
    b.add_argument("--bundle-dir", required=True)
    b.add_argument("--out", required=True)
    b.set_defaults(func=from_bundle)

    m = sub.add_parser("from-mp4")
    m.add_argument("--mp4", required=True)
    m.add_argument("--init", required=True, help="sidecar npz: K,E,anchor_pos,anchor_rot[,anchor_grip,instruction]")
    m.add_argument("--name", default=None)
    m.add_argument("--instruction", default=None)
    m.add_argument("--out", required=True)
    m.set_defaults(func=from_mp4)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
