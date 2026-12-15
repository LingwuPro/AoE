"""Compatibility imports for the shared aoe_idm.teacher_architecture implementation."""

from aoe_idm.teacher_architecture import (
    ActionDiT,
    ActionEncoder,
    ActionExpert,
    AdaptiveLayerNorm,
    AoEArchitectureConfig,
    AoETeacherModel,
    CrossAttentionRoPE2D,
    DualDINO,
    MLP,
    SinusoidalActionTime,
    TimeEncoder,
    TransformerBlock,
    apply_axial_rope,
)

__all__ = [
    "ActionDiT",
    "ActionEncoder",
    "ActionExpert",
    "AdaptiveLayerNorm",
    "AoEArchitectureConfig",
    "AoETeacherModel",
    "CrossAttentionRoPE2D",
    "DualDINO",
    "MLP",
    "SinusoidalActionTime",
    "TimeEncoder",
    "TransformerBlock",
    "apply_axial_rope",
]
