"""Shared on-disk schema for offline sim-eval (numpy-only, cross-conda safe).

Two-stage design: each simulator's eval runs in its OWN conda env (libero ->
openvla-oft, robotwin -> robotwin, ...), replays demos, and DUMPS per-episode
trajectories here. A separate scorer (``score_sim.py``, run in the model's
``canonical_vla`` env) loads these dumps, runs the VLA, and computes RMSE.

This module is imported by the per-env dumpers, which live in foreign conda
envs, so it must stay pure-numpy with NO torch / no heavy deps. (Importing
``canonical_action`` only pulls ``core`` = pure numpy, which is safe everywhere.)

One ``.npz`` per replayed episode:
    ext     (T, H, W, 3) uint8   exterior / 3rd-person RGB
    wrist   (T, H, W, 3) uint8   eye-in-hand RGB (mounted in-sim if the env lacks one)
    ee_pos  (T, 3)       float32 end-effector position in the robot BASE frame (meters)
    ee_rot  (T, 3, 3)    float32 end-effector rotation matrix in the base frame
    grip    (T,)         float32 gripper state (optional; 0 if unavailable)
    meta    (json bytes)         {env, dataset, arm, episode, fps, source, note}

GT translation delta over a stride window is ``ee_pos[t+stride] - ee_pos[t]``;
rotation delta is ``ee_rot[t+stride] @ ee_rot[t].T``. These are the realized
"arm change" read straight from the sim, independent of whether the env's native
ACTION was absolute pose, relative delta, or joint angles -- the per-env dumper
is responsible for decoding native action/state into this base-frame EE pose.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

SCHEMA_VERSION = "1.0"


def write_episode(
    dump_root: str | Path,
    env: str,
    dataset: str,
    episode: int,
    ext: np.ndarray,
    wrist: np.ndarray,
    ee_pos: np.ndarray,
    ee_rot: np.ndarray,
    grip: np.ndarray | None = None,
    arm: int = 0,
    fps: float = 0.0,
    source: str = "",
    note: str = "",
    ext_K: np.ndarray | None = None,
    ext_E: np.ndarray | None = None,
    wrist_K: np.ndarray | None = None,
    wrist_E: np.ndarray | None = None,
) -> Path:
    """Write one replayed episode. Returns the npz path.

    Shapes are validated and lengths cross-checked so a malformed dump fails here
    (in the sim env) rather than silently later in the scorer.

    Optional camera calibration (``ext_K``/``ext_E``/``wrist_K``/``wrist_E``) is
    stored when provided so ``canonical_action.data.sim2aligned`` can emit a
    *calibrated* aligned-LeRobot dataset for training. ``ee_pos`` and the
    extrinsics MUST share one frame (record the EE pose in the camera's world
    frame). Intrinsics are OpenCV 3x3; extrinsics are world->cam 4x4, either
    constant (T,) or per-frame (T,4,4) for eye-in-hand wrists. Omitting them keeps
    the dump eval-only and fully back-compatible with the scorer.
    """
    ext = np.ascontiguousarray(ext, dtype=np.uint8)
    wrist = np.ascontiguousarray(wrist, dtype=np.uint8)
    ee_pos = np.ascontiguousarray(ee_pos, dtype=np.float32)
    ee_rot = np.ascontiguousarray(ee_rot, dtype=np.float32)
    T = ext.shape[0]
    if not (wrist.shape[0] == ee_pos.shape[0] == ee_rot.shape[0] == T):
        raise ValueError(
            f"length mismatch: ext={ext.shape[0]} wrist={wrist.shape[0]} "
            f"ee_pos={ee_pos.shape[0]} ee_rot={ee_rot.shape[0]}")
    if ext.ndim != 4 or ext.shape[-1] != 3:
        raise ValueError(f"ext must be (T,H,W,3), got {ext.shape}")
    if wrist.ndim != 4 or wrist.shape[-1] != 3:
        raise ValueError(f"wrist must be (T,H,W,3), got {wrist.shape}")
    if ee_pos.shape[1:] != (3,):
        raise ValueError(f"ee_pos must be (T,3), got {ee_pos.shape}")
    if ee_rot.shape[1:] != (3, 3):
        raise ValueError(f"ee_rot must be (T,3,3), got {ee_rot.shape}")
    if grip is None:
        grip = np.zeros(T, dtype=np.float32)
    grip = np.ascontiguousarray(grip, dtype=np.float32).reshape(T)

    meta = {
        "schema": SCHEMA_VERSION, "env": env, "dataset": dataset,
        "episode": int(episode), "arm": int(arm), "fps": float(fps),
        "source": source, "note": note, "T": int(T),
        "img_hw": [int(ext.shape[1]), int(ext.shape[2])],
        "has_calib": bool(ext_K is not None and ext_E is not None),
    }
    out = Path(dump_root) / env / dataset / f"ep_{int(episode):06d}_arm{int(arm)}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    arrays = dict(
        ext=ext, wrist=wrist, ee_pos=ee_pos, ee_rot=ee_rot, grip=grip,
        meta=np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8))
    for nm, val in (("ext_K", ext_K), ("ext_E", ext_E),
                    ("wrist_K", wrist_K), ("wrist_E", wrist_E)):
        if val is not None:
            arrays[nm] = np.ascontiguousarray(val, dtype=np.float32)
    np.savez_compressed(out, **arrays)
    return out


def read_meta(npz) -> dict:
    raw = npz["meta"]
    return json.loads(bytes(raw.tolist()).decode("utf-8"))


def iter_episodes(dump_root: str | Path):
    """Yield (path, np.load handle) for every episode npz under dump_root."""
    for p in sorted(Path(dump_root).rglob("ep_*.npz")):
        with np.load(p, allow_pickle=False) as z:
            yield p, z
