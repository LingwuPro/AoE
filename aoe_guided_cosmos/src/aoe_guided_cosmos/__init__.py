"""AoE-guided Cosmos training components."""

from .alignment import COSMOS_PROFILE, AlignmentProfile, PairAlignment
from .losses import ActionConsistencyConfig, AoEActionConsistencyLoss

__all__ = [
    "COSMOS_PROFILE",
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
