"""Train (forward) and deploy (reverse) pipelines (spec §5, §6).

Train forward  (§5):  raw absolute trajectories -> normalized (obs, a_norm) samples.
Deploy reverse (§6):  model dimensionless delta + calib (R,S) -> next absolute pose.

These are the data-side glue around geometry.py / normalize.py / calibrate.py.
Image loading / the actual VLA forward pass live in model.py; here ``rgb`` slots
are kept as opaque handles (paths / arrays) so this module is testable without
images or GPUs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import numpy as np

from . import geometry as geo
from . import normalize as nz


# --------------------------------------------------------------------------- #
# data containers
# --------------------------------------------------------------------------- #
@dataclass
class Frame:
    """One trajectory frame: absolute pose in base + gripper + opaque rgb handle."""
    T: np.ndarray          # 4x4 absolute pose in {B}
    g: float               # gripper state (absolute)
    rgb: Any = None        # path or array; opaque to this module
    rgb_wrist: Any = None   # optional eye-in-hand view (§4.5)
    K: np.ndarray | None = None         # 3x3 exterior intrinsics (camera_pixel_dz)
    E: np.ndarray | None = None         # 4x4 world->cam extrinsics (already resolved)


@dataclass
class Sample:
    """A (start, end) -> single delta training sample (spec §2.4, §5 Stage 5)."""
    rgb_start: Any
    rgb_end: Any
    a_norm: np.ndarray          # normalized 10-d label
    proprio_start: np.ndarray | None = None
    rgb_wrist_start: Any = None
    rgb_wrist_end: Any = None


# --------------------------------------------------------------------------- #
# proprioception encoding (spec §5 Stage 5 note)
# --------------------------------------------------------------------------- #
def pose_repr(T: np.ndarray) -> np.ndarray:
    """Absolute pose -> [ rot6d(R)(6) | p(3) ] for proprio token (spec §5/§11)."""
    R, p = geo.split_se3(T)
    return np.concatenate([geo.rot6d_encode(R), p])


# --------------------------------------------------------------------------- #
# §5 train forward: trajectory -> un-normalized deltas (two passes for stats)
# --------------------------------------------------------------------------- #
def trajectory_deltas(frames: Sequence[Frame], stride: int = 1,
                      action_space: str = "base_delta_m",
                      unit_px: float = 80.0, z_scale_coef: float = 1.0,
                      rot_frame: str = "base"
                      ) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Differencing pass (spec §5 Stage 2-3): keyframe pairs -> un-normalized a (N,10).

    Returns (deltas, pairs) where pairs[i] = (t, t+stride) index pair.
    action_space="camera_pixel_dz" produces camera-frame (du,dv,dz_norm) labels
    (already image-equalized, so the pass-2 self_normalize is skipped); requires
    frames to carry K/E. rot_frame selects the SO(3) increment frame for the
    camera label ("camera" = full CE-relative, "base" = legacy half-CE).
    """
    deltas = []
    pairs = []
    for t in range(0, len(frames) - stride, stride):
        fs, fe = frames[t], frames[t + stride]
        if action_space == "camera_pixel_dz":
            if fs.K is None or fs.E is None:
                continue
            try:
                a = geo.abs_pair_to_camera_delta(fs.T, fe.T, fe.g, fs.K, fs.E,
                                                 unit_px, z_scale_coef, rot_frame=rot_frame)
            except ValueError:
                continue
        else:
            a = geo.abs_pair_to_delta(fs.T, fe.T, fe.g)
        deltas.append(a)
        pairs.append((t, t + stride))
    return (np.asarray(deltas, dtype=np.float64) if deltas else np.zeros((0, geo.ACTION_DIM))), pairs


def build_samples(
    trajectories: Iterable[Sequence[Frame]],
    scale_mode: str = "per-source",
    scale_q: float = 0.5,
    stride: int = 1,
    include_proprio: bool = True,
    source_of=None,
    action_space: str = "base_delta_m",
    unit_px: float = 80.0,
    z_scale_coef: float = 1.0,
    rot_frame: str = "base",
) -> tuple[list[Sample], nz.NormStats]:
    """Full §5 forward pipeline -> normalized samples + norm_stats.

    Two passes (spec §5 Stage 4): pass 1 collects per-source ||dp|| to estimate
    scale_s; pass 2 normalizes.

    action_space="camera_pixel_dz": labels are camera-frame (du,dv,dz_norm), already
    image-equalized -> scale_s is forced to 1.0 (no per-source self-norm) and the
    NormStats carries the camera fingerprint.

    Args:
        scale_mode: 'per-source' (§4.1) | 'per-episode' (§4.4-A) | 'global'.
        source_of:  callable(traj_index)->source_key; defaults to per-trajectory.
    """
    trajs = [list(tr) for tr in trajectories]
    camera = action_space == "camera_pixel_dz"

    # ---- pass 1: deltas + scale statistics -------------------------------- #
    per_traj_deltas = [trajectory_deltas(tr, stride, action_space, unit_px, z_scale_coef, rot_frame)[0]
                       for tr in trajs]

    def key_for(i):
        if source_of is not None:
            return source_of(i)
        return f"traj_{i}"

    scales: dict[str, float] = {}
    if camera:
        for i in range(len(trajs)):
            scales[key_for(i)] = 1.0     # labels already image-equalized
    elif scale_mode == "per-source":
        buckets: dict[str, list[np.ndarray]] = {}
        for i, d in enumerate(per_traj_deltas):
            if len(d):
                buckets.setdefault(key_for(i), []).append(d)
        for k, lst in buckets.items():
            scales[k] = nz.source_scale(np.concatenate(lst), q=scale_q)
    elif scale_mode == "per-episode":
        for i, d in enumerate(per_traj_deltas):
            scales[key_for(i)] = nz.episode_scale(d) if len(d) else 1.0
    elif scale_mode == "global":
        alld = np.concatenate([d for d in per_traj_deltas if len(d)]) if per_traj_deltas else np.zeros((0, 10))
        scales["__global__"] = nz.source_scale(alld, q=scale_q) if len(alld) else 1.0
    else:
        raise ValueError(f"unknown scale_mode: {scale_mode}")

    # ---- pass 2: normalize + assemble samples ----------------------------- #
    samples: list[Sample] = []
    for i, tr in enumerate(trajs):
        _, pairs = trajectory_deltas(tr, stride, action_space, unit_px, z_scale_coef, rot_frame)
        deltas = per_traj_deltas[i]
        if camera or scale_mode in ("per-source", "per-episode"):
            s = scales[key_for(i)]
        else:
            s = scales["__global__"]
        for j, (t0, t1) in enumerate(pairs):
            a_norm = deltas[j] if camera else nz.self_normalize(deltas[j], s)
            samples.append(Sample(
                rgb_start=tr[t0].rgb,
                rgb_end=tr[t1].rgb,
                a_norm=a_norm,
                proprio_start=pose_repr(tr[t0].T) if include_proprio else None,
                rgb_wrist_start=tr[t0].rgb_wrist,
                rgb_wrist_end=tr[t1].rgb_wrist,
            ))

    if camera:
        stats = nz.NormStats(
            scale_mode="camera-pixel-dz",
            dim_layout=list(geo.DIM_LAYOUT_CAMERA),
            per_source_scale=scales,
            action_space="camera_pixel_dz",
            unit_px=unit_px,
            z_scale_coef=z_scale_coef,
            rot_frame=rot_frame,
        )
    else:
        stats = nz.NormStats(
            scale_mode={"per-source": "per-source-self-norm",
                        "per-episode": "episode-range",
                        "global": "global-self-norm"}[scale_mode],
            per_source_scale=scales,
        )
    return samples, stats


# --------------------------------------------------------------------------- #
# §6 deploy reverse: model delta -> next absolute pose
# --------------------------------------------------------------------------- #
def deploy_step(
    a_norm: np.ndarray,
    T_curr: np.ndarray,
    R: np.ndarray | None = None,
    S: np.ndarray | None = None,
    dp_mean: np.ndarray | None = None,
    dp_std: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """One control-cycle reverse map (spec §6 Steps 2-4).

    Optionally inverts global-std standardization first (§4.3), then applies the
    (R,S) calibration and base-frame search-back. R=S=None -> identity (case 1).
    """
    a = np.asarray(a_norm, dtype=np.float64).copy()
    if dp_mean is not None and dp_std is not None:
        a[0:3] = nz.global_std_destandardize(a[0:3], np.asarray(dp_mean), np.asarray(dp_std))
    return geo.delta_to_abs(a, T_curr, R, S)
