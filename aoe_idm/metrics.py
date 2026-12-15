"""Per-domain and per-action-group AoE validation metrics."""

from __future__ import annotations

import math

import torch

from .canonical import rotation_6d_to_matrix, valid_rotation_6d
from .confidence import GROUP_SLICES


# Input is errors [N,...]; output is mean/median/p90 scalars.
def distribution_summary(values: torch.Tensor) -> dict[str, float]:
    """Summarize a finite validation error distribution."""
    flat = values.detach().float().flatten()
    return {
        "mean": float(flat.mean()),
        "median": float(torch.quantile(flat, 0.5)),
        "p90": float(torch.quantile(flat, 0.9)),
    }


# Inputs are predicted/GT action [N,2,12] and mask [N,2]; output is grouped metrics.
def action_metrics(
    prediction: torch.Tensor, target: torch.Tensor, arm_mask: torch.Tensor, *, grip_threshold: float = 0.0
) -> dict[str, object]:
    """Compute canonical UV, dz, rotation, grip, and composite metrics."""
    selected = arm_mask.bool()
    if not selected.any():
        raise ValueError("validation batch contains no supervised arm")
    pred = prediction[selected].float()
    gt = target[selected].float()
    if not torch.isfinite(pred).all() or not torch.isfinite(gt).all():
        raise ValueError("non-finite prediction or target on an active arm")
    error = (pred - gt).abs()
    metrics: dict[str, object] = {}
    for group, action_slice in GROUP_SLICES.items():
        metrics[group] = distribution_summary(error[..., action_slice])
    uv_pixel = error[..., 2:4] * 112.0
    metrics["end_uv_pixel"] = distribution_summary(uv_pixel)
    metrics["end_uv_pixel_p90"] = float(torch.quantile(uv_pixel.flatten(), 0.9))
    metrics["dz_p90"] = float(torch.quantile(error[..., 4].flatten(), 0.9))
    valid = valid_rotation_6d(pred[..., 5:11]) & valid_rotation_6d(gt[..., 5:11])
    metrics["invalid_rotation_fraction"] = float((~valid).float().mean())
    if valid.any():
        pred_rotation = rotation_6d_to_matrix(pred[valid, 5:11])
        target_rotation = rotation_6d_to_matrix(gt[valid, 5:11])
        relative = pred_rotation.transpose(-1, -2) @ target_rotation
        cosine = ((relative.diagonal(dim1=-2, dim2=-1).sum(-1) - 1.0) / 2.0).clamp(-1.0, 1.0)
        angles = distribution_summary(torch.acos(cosine) * (180.0 / math.pi))
        metrics["rotation_degrees"] = angles
        metrics["rotation_degrees_p90"] = angles["p90"]
    else:
        metrics["rotation_degrees"] = metrics["rotation_degrees_p90"] = None
    pred_grip = pred[..., 11] >= grip_threshold
    gt_grip = gt[..., 11] >= grip_threshold
    true_positive = (pred_grip & gt_grip).sum().float()
    precision = true_positive / pred_grip.sum().clamp_min(1)
    recall = true_positive / gt_grip.sum().clamp_min(1)
    metrics["grip_accuracy"] = float((pred_grip == gt_grip).float().mean())
    metrics["grip_f1"] = float(2.0 * precision * recall / (precision + recall).clamp_min(1e-6))
    metrics["composite"] = float(error.mean())
    return metrics
