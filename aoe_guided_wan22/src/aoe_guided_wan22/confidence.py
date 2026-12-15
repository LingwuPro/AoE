"""Compatibility imports for the shared aoe_idm.confidence implementation."""

from aoe_idm.confidence import (
    ConfidenceConfig,
    FrozenConfidenceTable,
    GROUP_SLICES,
    calibrate_confidence,
    online_confidence,
)

__all__ = [
    "ConfidenceConfig",
    "FrozenConfidenceTable",
    "GROUP_SLICES",
    "calibrate_confidence",
    "online_confidence",
]
