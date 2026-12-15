"""Compatibility imports for the shared aoe_idm.losses implementation."""

from aoe_idm.losses import (
    ActionConsistencyConfig,
    ActionConsistencyOutput,
    ActionVelocityTeacher,
    AoEActionConsistencyLoss,
    pseudo_huber,
    weighted_action_reduce,
    weighted_action_reduce_per_sample,
)

__all__ = [
    "ActionConsistencyConfig",
    "ActionConsistencyOutput",
    "ActionVelocityTeacher",
    "AoEActionConsistencyLoss",
    "pseudo_huber",
    "weighted_action_reduce",
    "weighted_action_reduce_per_sample",
]
