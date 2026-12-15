"""AoE-guided WAN2.2 training components."""

from .alignment import WAN_PROFILE, AlignmentProfile, PairAlignment
from .losses import ActionConsistencyConfig, AoEActionConsistencyLoss

__all__ = [
    "WAN_PROFILE",
    "ActionConsistencyConfig",
    "AlignmentProfile",
    "AoEActionConsistencyLoss",
    "FrozenAoETeacher",
    "PairAlignment",
]


def __getattr__(name: str):
    # Keep alignment and CPU loss tests independent of the vision backbone.
    if name == "FrozenAoETeacher":
        from .teacher import FrozenAoETeacher

        return FrozenAoETeacher
    raise AttributeError(name)
