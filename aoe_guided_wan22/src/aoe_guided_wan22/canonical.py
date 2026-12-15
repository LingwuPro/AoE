"""Compatibility imports for the shared aoe_idm.canonical implementation."""

from aoe_idm.canonical import (
    CameraCalibration,
    canonicalize_anchor_sequence,
    canonicalize_pose_pair,
    matrix_to_rotation_6d,
    project_world,
    rotation_6d_to_matrix,
    sanitize_canonical_action,
    transform_uv,
)

__all__ = [
    "CameraCalibration",
    "canonicalize_anchor_sequence",
    "canonicalize_pose_pair",
    "matrix_to_rotation_6d",
    "project_world",
    "rotation_6d_to_matrix",
    "sanitize_canonical_action",
    "transform_uv",
]
