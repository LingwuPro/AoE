"""Canonical dual-arm camera-pixel action conversion."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class CameraCalibration:
    intrinsic: torch.Tensor
    world_to_camera: torch.Tensor
    image_height: int
    image_width: int

    def __post_init__(self) -> None:
        if self.image_width <= 0 or self.image_height <= 0:
            raise ValueError("image dimensions must be positive")
        for matrix, n in ((self.intrinsic, 3), (self.world_to_camera, 4)):
            if matrix.ndim not in {2, 3} or matrix.shape[-2:] != (n, n):
                raise ValueError(f"expected a [{n},{n}] or [B,{n},{n}] camera matrix")


# Input is rotation matrices [...,3,3]; output is the first two columns [...,6].
def matrix_to_rotation_6d(matrix: torch.Tensor) -> torch.Tensor:
    """Convert rotation matrices to the continuous 6D representation."""
    return matrix[..., :, :2].transpose(-1, -2).reshape(*matrix.shape[:-2], 6)


def valid_rotation_6d(rotation: torch.Tensor) -> torch.Tensor:
    """Check the same nonzero and noncollinear column constraints as the NumPy inverse."""
    columns = rotation.reshape(*rotation.shape[:-1], 2, 3)
    length = torch.linalg.vector_norm(columns, dim=-1)
    unit = columns / length[..., None].clamp_min(1e-6)
    area = torch.linalg.vector_norm(torch.cross(unit[..., 0, :], unit[..., 1, :], dim=-1), dim=-1)
    return (length >= 1e-6).all(dim=-1) & (area >= 1e-6)


# Input is rot6d [...,6]; output is an orthonormal rotation matrix [...,3,3].
def rotation_6d_to_matrix(rotation: torch.Tensor) -> torch.Tensor:
    """Convert valid 6D rotations using Gram-Schmidt. Select active arms before calling."""
    if not valid_rotation_6d(rotation).all():
        raise ValueError("Rotation needs two nonzero, independent columns")
    vectors = rotation.reshape(*rotation.shape[:-1], 2, 3)
    first = torch.nn.functional.normalize(vectors[..., 0, :], dim=-1)
    second_raw = vectors[..., 1, :] - (first * vectors[..., 1, :]).sum(-1, keepdim=True) * first
    second = torch.nn.functional.normalize(second_raw, dim=-1)
    third = torch.cross(first, second, dim=-1)
    return torch.stack((first, second, third), dim=-1)


def _transform(points: torch.Tensor, matrix: torch.Tensor) -> torch.Tensor:
    """Apply a shared or per-example camera matrix over the remaining point axes."""
    matrix = matrix.to(points)
    if matrix.ndim == 2:
        return points @ matrix.T
    if points.ndim < 2 or matrix.shape[0] not in (1, points.shape[0]):
        raise ValueError("camera batch must match the number of point arrays")
    return torch.einsum("bij,b...j->b...i", matrix, points)


# Inputs are world points [...,3] and calibration; output is [-1,1] uv and camera z.
def project_world(points: torch.Tensor, calibration: CameraCalibration) -> tuple[torch.Tensor, torch.Tensor]:
    """Project world coordinates into the AoE input image."""
    if not points.is_floating_point() or points.shape[-1] != 3:
        raise ValueError("expected floating-point XYZ coordinates")
    ones = torch.ones_like(points[..., :1])
    homogeneous = torch.cat((points, ones), dim=-1)
    camera = _transform(homogeneous, calibration.world_to_camera)
    xyz = camera[..., :3]
    pixels_h = _transform(xyz, calibration.intrinsic)
    # The projection equation divides K p by the camera-space z coordinate;
    # the third component of K p is only equal to z for a special K row.
    depth = xyz[..., 2:]
    epsilon = torch.full_like(depth, 1e-6)
    safe_depth = torch.where(depth.abs() < 1e-6, torch.where(depth < 0, -epsilon, epsilon), depth)
    pixels = pixels_h[..., :2] / safe_depth
    scale = torch.tensor([calibration.image_width, calibration.image_height], device=points.device, dtype=points.dtype)
    return 2.0 * pixels / scale - 1.0, xyz[..., 2]


# Inputs are absolute dual-arm endpoints and calibration; output is [B,2,12], [B,18], [B,2].
def canonicalize_pose_pair(
    start_position: torch.Tensor,
    end_position: torch.Tensor,
    start_rotation: torch.Tensor,
    end_rotation: torch.Tensor,
    end_grip: torch.Tensor,
    calibration: CameraCalibration,
    arm_mask: torch.Tensor,
    z_scale: float = 1.0,
    unit_px: float = 80.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build [start_uv,end_uv,dz,relative_rot6d,grip] per arm and state tokens."""
    if start_position.shape[1:] != (2, 3):
        raise ValueError("start_position must have shape [B,2,3]")
    batch_size = start_position.shape[0]
    if end_position.shape != start_position.shape or end_grip.shape != (batch_size, 2):
        raise ValueError("expected end_position [B,2,3] and end_grip [B,2]")
    if start_rotation.shape != (batch_size, 2, 3, 3) or end_rotation.shape != start_rotation.shape:
        raise ValueError("expected start_rotation and end_rotation [B,2,3,3]")
    if arm_mask.shape != (batch_size, 2):
        raise ValueError("expected arm_mask [B,2]")
    if unit_px <= 0 or z_scale <= 0:
        raise ValueError("unit_px and z_scale must be positive")
    start_uv, start_z = project_world(start_position, calibration)
    end_uv, end_z = project_world(end_position, calibration)
    relative_rotation = end_rotation @ start_rotation.transpose(-1, -2)
    rotation_6d = matrix_to_rotation_6d(relative_rotation)
    K = calibration.intrinsic.to(start_position)
    focal = torch.sqrt(torch.abs(K[..., 0, 0] * K[..., 1, 1])).reshape(-1, 1)
    reference_z = 0.5 * (start_z + end_z)
    dz = ((end_z - start_z) * focal / reference_z.clamp_min(1e-6) / unit_px * z_scale).unsqueeze(-1)
    action = torch.cat((start_uv, end_uv, dz, rotation_6d, end_grip.unsqueeze(-1)), dim=-1)
    state = torch.cat((matrix_to_rotation_6d(start_rotation), start_position), dim=-1)
    valid = (start_z > 1e-4) & (end_z > 1e-4) & (focal > 0)
    valid &= torch.isfinite(action).all(dim=-1) & torch.isfinite(state).all(dim=-1)
    mask = arm_mask.to(action)
    valid &= torch.isfinite(mask) & (mask > 0)
    action = action.masked_fill(~valid[..., None], 0)
    state = state.masked_fill(~valid[..., None], 0).reshape(batch_size, 18)
    return action, state, mask.masked_fill(~valid, 0)


# Inputs are canonical actions [...,2,12] and masks [...,2]; output removes non-finite/extreme legacy labels.
def sanitize_canonical_action(
    action: torch.Tensor,
    arm_mask: torch.Tensor,
    max_abs: float = 100.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mask legacy projections created from non-positive camera depth."""
    valid = torch.isfinite(action).all(dim=-1) & (action.abs().amax(dim=-1) <= max_abs)
    mask = arm_mask.to(action)
    valid &= torch.isfinite(mask) & (mask > 0)
    return action.masked_fill(~valid[..., None], 0), mask.masked_fill(~valid, 0)


# Inputs are absolute poses [T,2,...] and calibration; output is anchor-to-future actions [T-1,2,12].
def canonicalize_anchor_sequence(
    position: torch.Tensor,
    rotation: torch.Tensor,
    grip: torch.Tensor,
    calibration: CameraCalibration,
    arm_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Use the first frame as the fixed action anchor for every real future frame."""
    if position.shape[0] < 2:
        raise ValueError("anchor sequence needs at least two frames")
    if arm_mask.shape != (position.shape[0], 2):
        raise ValueError("expected a per-frame arm mask [T,2]")
    future_count = position.shape[0] - 1
    return canonicalize_pose_pair(
        position[:1].expand(future_count, -1, -1),
        position[1:],
        rotation[:1].expand(future_count, -1, -1, -1),
        rotation[1:],
        grip[1:],
        calibration,
        arm_mask[:1] * arm_mask[1:],
    )


# Inputs are original and resized/cropped/flipped [-1,1] uv [...,2]; output is transformed [-1,1] uv.
def transform_uv(
    uv: torch.Tensor,
    source_hw: tuple[int, int],
    target_hw: tuple[int, int],
    crop_xywh: tuple[int, int, int, int] | None = None,
    horizontal_flip: bool = False,
) -> torch.Tensor:
    """Apply the exact image-space transform to canonical UV labels."""
    source_h, source_w = source_hw
    target_h, target_w = target_hw
    if min(source_h, source_w, target_h, target_w) <= 0:
        raise ValueError("image dimensions must be positive")
    pixels = (uv + 1.0) * 0.5 * uv.new_tensor([source_w, source_h])
    if crop_xywh is not None:
        crop_x, crop_y, crop_w, crop_h = crop_xywh
        if min(crop_w, crop_h) <= 0:
            raise ValueError("crop dimensions must be positive")
        pixels = pixels - pixels.new_tensor([crop_x, crop_y])
        source_w, source_h = crop_w, crop_h
    pixels = pixels * pixels.new_tensor([target_w / source_w, target_h / source_h])
    output = 2.0 * pixels / pixels.new_tensor([target_w, target_h]) - 1.0
    if horizontal_flip:
        output = torch.stack((-output[..., 0], output[..., 1]), dim=-1)
    return output
