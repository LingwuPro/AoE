"""Scale-invariant self-normalization (spec §4).

Only translation is made dimensionless; rotation (6D) and gripper are already
dimensionless and are left untouched (spec §4.2).

Ways to pin "one normalized move":
    * per-source self-norm   -> scale_s = quantile(||dp||, q)        (§4.1)
    * episode range  (A)     -> scale_E = quantile(||dp||, 0.95)     (§4.4-A)
    * fixed metric unit      -> scale_s = L0 meters
    * geometric grounding(B) -> scale_s = unit_px / px_per_m         (§4.4-B)

IMPORTANT (matches the spec's own caveats, §4.3 + §14.2):
    The training-side ``scale_s`` is a *source-internal unit*; it is used only to
    wash the training data and is NOT shipped for deployment. Absolute physical
    scale is injected at deploy time by the calibrated S (see calibrate.py / §12).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np

from .geometry import DIM_LAYOUT


# --------------------------------------------------------------------------- #
# §4.1 per-source / per-trajectory scale factor
# --------------------------------------------------------------------------- #
def translation_norms(deltas: np.ndarray) -> np.ndarray:
    """||dp|| for an array of un-normalized actions (N, 10) or translations (N, 3)."""
    deltas = np.asarray(deltas, dtype=np.float64)
    dp = deltas[:, 0:3] if deltas.shape[-1] >= 3 else deltas
    return np.linalg.norm(dp, axis=-1)


def source_scale(deltas: np.ndarray, q: float = 0.5) -> float:
    """scale_s = quantile(||dp||, q)  (spec §4.1; q=0.5 median = "typical move").

    A small floor guards against degenerate all-static sources.
    """
    norms = translation_norms(deltas)
    s = float(np.quantile(norms, q))
    return max(s, 1e-12)


def episode_scale(deltas: np.ndarray, mode: str = "q95") -> float:
    """Episode-range unit (spec §4.4-A, method A).

    mode='max' -> max range = 1 ; mode='q95' -> robust 95th percentile = 1.
    """
    norms = translation_norms(deltas)
    if mode == "max":
        s = float(np.max(norms))
    elif mode == "q95":
        s = float(np.quantile(norms, 0.95))
    else:
        raise ValueError(f"unknown episode-scale mode: {mode}")
    return max(s, 1e-12)


def geometric_unit_px(px_per_m: float, L0: float = 0.10) -> float:
    """Geometric grounding (spec §4.4-B, method B): unit_px = L0 * px_per_m.

    Ties "1" to a fixed physical length L0 (meters) -> true zero-shot anchor.
    px_per_m is measured from a known-size reference (ArUco / gripper / std part).
    """
    return float(L0 * px_per_m)


def fixed_metric_scale(unit_m: float = 0.10) -> float:
    """A hard canonical metric unit: ||dp_norm|| == ||dp_m|| / unit_m.

    This removes the per-task statistical scale. Therefore two actions with the
    same physical translation length produce the same normalized translation norm
    across tasks/cameras, assuming the input cartesian positions share metric
    units. It is the training-label side of §4.4-B's "1 == L0 meters" contract.
    """
    unit_m = float(unit_m)
    if unit_m <= 0:
        raise ValueError(f"unit_m must be positive, got {unit_m}")
    return unit_m


def geometric_pixel_scale(px_per_m: float, unit_px: float = 80.0) -> tuple[float, float]:
    """Return (scale_s_m, implied_unit_m) for pixel-equalized grounding.

    The contract is ``||dp_norm|| ~= ||dp_px|| / unit_px``. For a camera/session
    with ``px_per_m`` at the action plane, the metric divisor must therefore be:

        scale_s = unit_px / px_per_m

    Then normalized length 1 means "unit_px pixels in the image", regardless of
    how many meters that happens to be for that camera/session.
    """
    px_per_m = float(px_per_m)
    unit_px = float(unit_px)
    if px_per_m <= 0:
        raise ValueError(f"px_per_m must be positive, got {px_per_m}")
    if unit_px <= 0:
        raise ValueError(f"unit_px must be positive, got {unit_px}")
    scale_s = unit_px / px_per_m
    return scale_s, scale_s


def geometric_metric_scale(px_per_m: float, unit_m: float = 0.10) -> tuple[float, float]:
    """Return (scale_s_m, unit_px) for a fixed physical unit.

    Kept for callers that explicitly want "1 == L0 meters". For image-equalized
    training labels, prefer :func:`geometric_pixel_scale`.
    """
    px_per_m = float(px_per_m)
    if px_per_m <= 0:
        raise ValueError(f"px_per_m must be positive, got {px_per_m}")
    scale_s = fixed_metric_scale(unit_m)
    return scale_s, geometric_unit_px(px_per_m, unit_m)


# --------------------------------------------------------------------------- #
# §4.2 / §4.3 apply & invert normalization
# --------------------------------------------------------------------------- #
def self_normalize(a: np.ndarray, scale_s: float) -> np.ndarray:
    """Divide translation by source scale; leave rot6d + gripper untouched (§4.2).

    Produces dimensionless reals (signed, may exceed 1). No clipping (§4.2, §8.5).
    """
    a = np.asarray(a, dtype=np.float64).copy()
    a[..., 0:3] = a[..., 0:3] / scale_s
    return a


def global_std_standardize(dp_norm: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Optional zero-mean/unit-std on dp_norm (§4.2). Stats stored in norm_stats."""
    return (dp_norm - mean) / std


def global_std_destandardize(dp_std: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Inverse of global_std_standardize (deploy step, §4.3 / §6 Step 2)."""
    return dp_std * std + mean


# --------------------------------------------------------------------------- #
# norm_stats.json contract (spec §4 end, §9, §13)
# --------------------------------------------------------------------------- #
@dataclass
class NormStats:
    version: str = "2.0"
    frame_convention: str = "base-frame-delta"
    rot_repr: str = "rot6d"
    scale_mode: str = "per-source-self-norm"  # or "episode-range" / "fixed-metric" / "geometric-px"
    dim_layout: list[str] = field(default_factory=lambda: list(DIM_LAYOUT))
    global_std_standardize: bool = False
    dp_mean: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    dp_std: list[float] = field(default_factory=lambda: [1.0, 1.0, 1.0])
    # per-source scales are training-side only; kept for provenance, not shipped.
    per_source_scale: dict[str, float] = field(default_factory=dict)
    # camera_pixel_dz label space fingerprint (action_space != base_delta_m).
    # Bound into the ckpt so deploy/eval dispatch the right inverse map.
    action_space: str = "base_delta_m"        # or "camera_pixel_dz"
    unit_px: float = 80.0                     # "1" == unit_px image pixels
    z_scale_coef: float = 1.0                 # dz equivalent-pixel coefficient
    rot_frame: str = "base"                   # camera_pixel_dz SO(3) frame: "camera" (full CE) | "base" (legacy half-CE)
    ext_calib_transform: dict[str, str] = field(default_factory=dict)  # task -> extrinsics|inverse_extrinsics

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2, ensure_ascii=False))

    @classmethod
    def load(cls, path: str | Path) -> "NormStats":
        return cls(**json.loads(Path(path).read_text()))
