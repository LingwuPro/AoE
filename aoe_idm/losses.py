"""Differentiable reference-flow and confidence-gated GT action consistency."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import torch
from torch import nn

from .action_flow import ActionFlowBatch, sample_action_flow
from .confidence import GROUP_SLICES, FrozenConfidenceTable, online_confidence


class ActionVelocityTeacher(Protocol):
    # Inputs are images [B,3,H,W], state [B,18], action [B,2,12], tau [B]; output is [B,2,12].
    def predict_action_velocity(
        self,
        start_image: torch.Tensor,
        end_image: torch.Tensor,
        state: torch.Tensor,
        noisy_action: torch.Tensor,
        action_tau: torch.Tensor,
    ) -> torch.Tensor: ...


@dataclass(frozen=True)
class ActionConsistencyConfig:
    lambda_match: float = 1.0
    lambda_gt: float = 1.0
    robust_delta: float = 1.0
    c_min: float = 0.05
    z_max: float = 4.0
    group_weights: tuple[float, float, float, float, float] = (0.0, 1.0, 1.0, 1.0, 1.0)
    group_scales: tuple[float, float, float, float, float] = (1.0, 1.0, 1.0, 1.0, 1.0)
    tolerances: tuple[float, ...] = (0.05, 0.05, 0.05, 0.05, 0.1, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.25)


@dataclass(frozen=True)
class ActionConsistencyOutput:
    loss_match: torch.Tensor
    loss_gt: torch.Tensor
    loss_match_per_sample: torch.Tensor
    loss_gt_per_sample: torch.Tensor
    real_velocity: torch.Tensor
    predicted_velocity: torch.Tensor
    target_velocity: torch.Tensor
    offline_confidence: torch.Tensor
    online_confidence: torch.Tensor
    per_group: dict[str, torch.Tensor]


# Input is residual [B,2,12]; output is elementwise smooth-L1 style loss.
def pseudo_huber(residual: torch.Tensor, delta: float) -> torch.Tensor:
    """Apply a differentiable robust loss without reduction."""
    if delta <= 0:
        raise ValueError("robust_delta must be positive")
    # Rationalizing sqrt(1 + x^2) - 1 retains small residuals in mixed precision.
    if residual.dtype in (torch.float16, torch.bfloat16):
        residual = residual.float()
    return residual.square() / (torch.sqrt(1.0 + (residual / delta).square()) + 1.0)


# Inputs are values/weights [B,2,12]; output is a normalized scalar.
def weighted_action_reduce(values: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Reduce only supervised arm dimensions."""
    weights = weights.float()
    return (values.masked_fill(weights == 0, 0) * weights).sum() / weights.sum().clamp_min(1e-8)


# Inputs are values/weights [B,2,12]; output is one normalized loss per pair [B].
def weighted_action_reduce_per_sample(values: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Normalize action dimensions independently for every temporal pair."""
    weights = weights.float()
    weighted = values.masked_fill(weights == 0, 0) * weights
    return weighted.sum(dim=(1, 2)) / weights.sum(dim=(1, 2)).clamp_min(1e-8)


class AoEActionConsistencyLoss(nn.Module):
    def __init__(
        self,
        teacher: ActionVelocityTeacher,
        confidence_table: FrozenConfidenceTable,
        config: ActionConsistencyConfig,
    ):
        super().__init__()
        self.teacher = teacher
        self.confidence_table = confidence_table
        self.config = config

    # Input is device/dtype; output is group weights/scales [1,1,12].
    def _dimension_values(self, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        group_weight_map = dict(zip(GROUP_SLICES, self.config.group_weights, strict=True))
        group_scale_map = dict(zip(GROUP_SLICES, self.config.group_scales, strict=True))
        weights = torch.ones(12, device=device, dtype=dtype)
        scales = torch.ones(12, device=device, dtype=dtype)
        for group, action_slice in GROUP_SLICES.items():
            weights[action_slice] = group_weight_map[group]
            scales[action_slice] = group_scale_map[group]
        return weights.view(1, 1, 12), scales.view(1, 1, 12)

    # Inputs are real/predicted future images and canonical batch; output is action consistency diagnostics.
    def forward(
        self,
        start_image: torch.Tensor,
        future_image_pred: torch.Tensor,
        future_image_gt: torch.Tensor,
        state: torch.Tensor,
        action_gt: torch.Tensor,
        arm_mask: torch.Tensor,
        domains: list[str],
        flow: ActionFlowBatch | None = None,
    ) -> ActionConsistencyOutput:
        """Use common action noise/tau for generated and GT teacher branches."""
        flow = sample_action_flow(action_gt) if flow is None else flow
        predicted = self.teacher.predict_action_velocity(
            start_image, future_image_pred, state, flow.noisy_action, flow.action_tau
        )
        with torch.no_grad():
            real = self.teacher.predict_action_velocity(
                start_image, future_image_gt, state, flow.noisy_action, flow.action_tau
            )
        offline = self.confidence_table.lookup(domains, flow.action_tau).detach()
        tolerance = action_gt.new_tensor(self.config.tolerances).view(1, 1, 12)
        online = online_confidence(real, flow.target_velocity, tolerance, self.config.c_min, self.config.z_max)
        base_weight, scales = self._dimension_values(action_gt.device, action_gt.dtype)
        arm_weight = arm_mask[..., None].to(action_gt.dtype)
        match_weight = arm_weight * base_weight * offline
        gt_weight = match_weight * online
        match_values = pseudo_huber((predicted - real.detach()) / scales, self.config.robust_delta)
        gt_values = pseudo_huber((predicted - flow.target_velocity) / scales, self.config.robust_delta)
        loss_match_per_sample = weighted_action_reduce_per_sample(match_values, match_weight)
        loss_gt_per_sample = weighted_action_reduce_per_sample(gt_values, gt_weight)
        loss_match = loss_match_per_sample.mean()
        loss_gt = loss_gt_per_sample.mean()
        per_group = {
            group: weighted_action_reduce(match_values[..., action_slice], match_weight[..., action_slice])
            for group, action_slice in GROUP_SLICES.items()
        }
        return ActionConsistencyOutput(
            loss_match,
            loss_gt,
            loss_match_per_sample,
            loss_gt_per_sample,
            real,
            predicted,
            flow.target_velocity,
            offline,
            online,
            per_group,
        )
