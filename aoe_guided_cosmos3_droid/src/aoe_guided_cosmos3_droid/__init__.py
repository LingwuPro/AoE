"""AoE-guided Cosmos3 training components."""

from .alignment import DROID_PROFILE, AlignmentProfile, PairAlignment
from .losses import ActionConsistencyConfig, AoEActionConsistencyLoss

__all__ = [
    "DROID_PROFILE",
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
