"""Shared helpers for the canonical-action OFFLINE sim-eval dumpers.

Each dumper runs in its simulator's OWN conda env (libero->openvla-oft,
robotwin->robotwin, ...). This module only needs numpy, so it imports fine in
all of them. It puts the MAE repo on sys.path and re-exports the pure-numpy dump
writer, plus small rotation helpers, so the per-env dumpers stay short.

The dumper's ONE job: replay demos in the sim, and for every frame emit
(exterior_rgb, wrist_rgb, ee_pos, ee_rot) in the robot BASE frame. How the env
represents its native action (abs pose / delta / joints) is irrelevant here --
we record the *realized* end-effector pose, which is what the scorer compares
against.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

# --- put the MAE repo (canonical_action package) on path -------------------- #
MAE_ROOT = os.environ.get(
    "MAE_ROOT",
    str(Path(__file__).resolve().parents[3]))
if MAE_ROOT not in sys.path:
    sys.path.insert(0, MAE_ROOT)

from canonical_action.eval_sim.dump_io import write_episode  # noqa: E402  (pure numpy)

__all__ = ["write_episode", "quat_xyzw_to_mat", "quat_wxyz_to_mat",
           "axisangle_to_mat", "euler_to_mat", "MAE_ROOT"]


def quat_xyzw_to_mat(q) -> np.ndarray:
    """Quaternion [x,y,z,w] -> 3x3 rotation matrix (robosuite / mujoco-xyzw)."""
    x, y, z, w = np.asarray(q, dtype=np.float64).reshape(4)
    n = x * x + y * y + z * z + w * w
    if n < 1e-12:
        return np.eye(3)
    s = 2.0 / n
    return np.array([
        [1 - s * (y * y + z * z), s * (x * y - z * w),     s * (x * z + y * w)],
        [s * (x * y + z * w),     1 - s * (x * x + z * z), s * (y * z - x * w)],
        [s * (x * z - y * w),     s * (y * z + x * w),     1 - s * (x * x + y * y)],
    ])


def quat_wxyz_to_mat(q) -> np.ndarray:
    """Quaternion [w,x,y,z] -> 3x3 (sapien / many sim conventions)."""
    w, x, y, z = np.asarray(q, dtype=np.float64).reshape(4)
    return quat_xyzw_to_mat([x, y, z, w])


def axisangle_to_mat(aa) -> np.ndarray:
    """Axis-angle vector (3,) (angle = ||aa||) -> 3x3 rotation via Rodrigues."""
    aa = np.asarray(aa, dtype=np.float64).reshape(3)
    th = np.linalg.norm(aa)
    if th < 1e-9:
        return np.eye(3)
    k = aa / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)


def euler_to_mat(rpy, order="xyz") -> np.ndarray:
    """Euler angles -> 3x3 (intrinsic 'xyz' = roll,pitch,yaw by default)."""
    r, p, y = np.asarray(rpy, dtype=np.float64).reshape(3)

    def Rx(a): return np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    def Ry(a): return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    def Rz(a): return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    m = {"x": Rx(r), "y": Ry(p), "z": Rz(y)}
    out = np.eye(3)
    for ax in order:
        out = out @ m[ax]
    return out
