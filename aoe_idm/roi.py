"""Ground-truth action and annotation based ROI masks."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class ROIMaskResult:
    weight: torch.Tensor
    gripper_coverage: torch.Tensor
    object_coverage: torch.Tensor
    contact_coverage: torch.Tensor


# Inputs are [-1,1] uv [B,A,2] and image size; output is Gaussian masks [B,1,H,W].
def gaussian_uv_mask(
    uv: torch.Tensor, arm_mask: torch.Tensor, height: int, width: int, sigma_px: float
) -> torch.Tensor:
    """Rasterize visible end-gripper points without using generated images."""
    if sigma_px <= 0:
        raise ValueError("sigma_px must be positive")
    uv = uv.float().masked_fill(~arm_mask.bool()[..., None], 0)
    y = torch.arange(height, device=uv.device, dtype=uv.dtype).view(1, 1, height, 1)
    x = torch.arange(width, device=uv.device, dtype=uv.dtype).view(1, 1, 1, width)
    # Appendix I uses the same W/H convention as Appendix B's
    # ``u_bar = 2u/W - 1`` and ``v_bar = 2v/H - 1``.  Using W-1/H-1 here
    # would shift every supervision Gaussian relative to the teacher labels.
    center_x = (uv[..., 0, None, None] + 1.0) * 0.5 * width
    center_y = (uv[..., 1, None, None] + 1.0) * 0.5 * height
    mask = torch.exp(-((x - center_x).square() + (y - center_y).square()) / (2.0 * sigma_px**2))
    return (mask * arm_mask[..., None, None]).amax(dim=1, keepdim=True)


# Inputs are GT labels/masks; output is a mean-one spatial weight [B,1,H,W] and coverage.
def build_roi_weight(
    action_gt: torch.Tensor,
    arm_mask: torch.Tensor,
    height: int,
    width: int,
    alpha: float,
    sigma_px: float,
    object_mask: torch.Tensor | None = None,
    contact_mask: torch.Tensor | None = None,
) -> ROIMaskResult:
    """Combine end-gripper, object, and contact masks with a uniform base."""
    end_uv = action_gt[..., 2:4]
    gripper = gaussian_uv_mask(end_uv, arm_mask, height, width, sigma_px)
    zeros = torch.zeros_like(gripper)
    object_map = zeros if object_mask is None else F.interpolate(object_mask.float(), (height, width), mode="nearest")
    contact_map = (
        zeros if contact_mask is None else F.interpolate(contact_mask.float(), (height, width), mode="nearest")
    )
    combined = torch.maximum(torch.maximum(gripper, object_map), contact_map).detach()
    weight = 1.0 + alpha * combined
    weight = weight / weight.mean(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
    return ROIMaskResult(
        weight=weight,
        gripper_coverage=gripper.mean(dim=(-2, -1)),
        object_coverage=object_map.mean(dim=(-2, -1)),
        contact_coverage=contact_map.mean(dim=(-2, -1)),
    )


# Inputs are predicted/GT images [B,C,H,W] and weight [B,1,H,W]; output is scalar Charbonnier loss.
def roi_charbonnier(
    prediction: torch.Tensor, target: torch.Tensor, weight: torch.Tensor, epsilon: float = 1e-3
) -> torch.Tensor:
    """Compute normalized weighted pixel error."""
    return roi_charbonnier_per_sample(prediction, target, weight, epsilon).mean()


# Inputs are images [B,C,H,W] and weights [B,1,H,W]; output is one ROI loss per image [B].
def roi_charbonnier_per_sample(
    prediction: torch.Tensor, target: torch.Tensor, weight: torch.Tensor, epsilon: float = 1e-3
) -> torch.Tensor:
    """Compute independently normalized pixel errors for temporal averaging."""
    error = torch.sqrt((prediction - target).square() + epsilon**2)
    # A 256 x 256 image already exceeds FP16's largest finite sum of unit weights.
    numerator = (error * weight).sum(dim=(1, 2, 3), dtype=torch.float32)
    denominator = weight.sum(dim=(1, 2, 3), dtype=torch.float32) * prediction.shape[1]
    return numerator / denominator.clamp_min(1e-6)
