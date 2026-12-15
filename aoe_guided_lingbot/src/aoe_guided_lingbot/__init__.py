"""AoE-guided LingBot-VA components with lazy public imports."""

from __future__ import annotations

import importlib
from typing import Any

_EXPORT_MODULES = {
    "ActionConsistencyConfig": ".losses",
    "AlignmentProfile": ".alignment",
    "AoEActionConsistencyLoss": ".losses",
    "FrozenAoETeacher": ".teacher",
    "PairAlignment": ".alignment",
    "lingbot_profile": ".alignment",
}

__all__ = [
    "ActionConsistencyConfig",
    "AlignmentProfile",
    "AoEActionConsistencyLoss",
    "FrozenAoETeacher",
    "PairAlignment",
    "lingbot_profile",
]


# Input is one exported attribute name; output is the lazily imported object.
def __getattr__(name: str) -> Any:
    module_name = _EXPORT_MODULES.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(module_name, __name__), name)
    globals()[name] = value
    return value
