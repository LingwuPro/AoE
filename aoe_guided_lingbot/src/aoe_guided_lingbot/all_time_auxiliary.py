"""Memory-bounded all-time action sufficiency supervision."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .action_flow import ActionFlowBatch, sample_action_flow
from .losses import AoEActionConsistencyLoss
from .roi import build_roi_weight, roi_charbonnier_per_sample


@dataclass(frozen=True)
class AllTimeAuxiliaryOutput:
    proxy_loss: torch.Tensor
    match_loss: torch.Tensor
    gt_loss: torch.Tensor
    roi_loss: torch.Tensor
    pair_count: int


# Inputs are video predictions/GT and aligned sequences; output is an exact first-order proxy over all real futures.
def all_time_auxiliary_proxy(
    action_loss: AoEActionConsistencyLoss,
    start_image: torch.Tensor,
    future_prediction: torch.Tensor,
    future_gt: torch.Tensor,
    action: torch.Tensor,
    state: torch.Tensor,
    arm_mask: torch.Tensor,
    future_counts: torch.Tensor,
    domains: list[str],
    lambda_match: float,
    lambda_gt: float,
    lambda_roi: float,
    warmup: float,
    roi_alpha: float,
    roi_sigma_px: float,
    chunk_size: int,
) -> AllTimeAuxiliaryOutput:
    """Average per-time losses while releasing each frozen-teacher graph immediately."""
    if chunk_size <= 0:
        raise ValueError("auxiliary chunk size must be positive")
    if future_prediction.ndim != 5 or future_gt.ndim != 5:
        raise ValueError("future prediction must be [B,3,T,H,W] and GT must be [B,T,3,H,W]")
    batch_size, _, time_count, _, _ = future_prediction.shape
    if future_gt.shape[:2] != (batch_size, time_count):
        raise ValueError("future GT does not align with the decoded prediction window")
    counts = future_counts.to(device=future_prediction.device, dtype=torch.long).reshape(-1)
    if counts.numel() != batch_size or len(domains) != batch_size:
        raise ValueError("future counts and domains must have one entry per native batch item")
    if (counts <= 0).any() or (counts > time_count).any():
        raise ValueError(f"future counts must lie in [1,{time_count}], got {counts.tolist()}")
    time_ids_grid = torch.arange(time_count, device=future_prediction.device).view(1, -1)
    valid = time_ids_grid < counts[:, None]
    batch_ids, time_ids = valid.nonzero(as_tuple=True)
    pair_count = int(batch_ids.numel())
    predicted = future_prediction.permute(0, 2, 1, 3, 4)[batch_ids, time_ids]
    target = future_gt[batch_ids, time_ids]
    starts = start_image[batch_ids]
    actions = action[batch_ids, time_ids]
    states = state[batch_ids, time_ids]
    masks = arm_mask[batch_ids, time_ids]
    pair_domains = [domains[int(index)] for index in batch_ids.cpu().tolist()]
    match_sum = predicted.new_zeros(())
    gt_sum = predicted.new_zeros(())
    roi_sum = predicted.new_zeros(())
    weighted_total = predicted.new_zeros(())
    linear_proxy = predicted.new_zeros(())
    flow = sample_action_flow(actions)
    for chunk_start in range(0, pair_count, chunk_size):
        chunk_end = min(pair_count, chunk_start + chunk_size)
        predicted_chunk = predicted[chunk_start:chunk_end].detach().requires_grad_(True)
        chunk_flow = ActionFlowBatch(
            flow.action_tau[chunk_start:chunk_end],
            flow.noise[chunk_start:chunk_end],
            flow.noisy_action[chunk_start:chunk_end],
            flow.target_velocity[chunk_start:chunk_end],
        )
        output = action_loss(
            starts[chunk_start:chunk_end],
            predicted_chunk,
            target[chunk_start:chunk_end],
            states[chunk_start:chunk_end],
            actions[chunk_start:chunk_end],
            masks[chunk_start:chunk_end],
            pair_domains[chunk_start:chunk_end],
            chunk_flow,
        )
        roi = build_roi_weight(
            actions[chunk_start:chunk_end],
            masks[chunk_start:chunk_end],
            predicted.shape[-2],
            predicted.shape[-1],
            roi_alpha,
            roi_sigma_px,
        )
        roi_values = roi_charbonnier_per_sample(
            predicted_chunk,
            target[chunk_start:chunk_end],
            roi.weight,
        )
        chunk_loss = warmup * (
            lambda_match * output.loss_match_per_sample
            + lambda_gt * output.loss_gt_per_sample
            + lambda_roi * roi_values
        ).sum() / pair_count
        image_gradient = torch.autograd.grad(chunk_loss, predicted_chunk)[0]
        linear_proxy = linear_proxy + (predicted[chunk_start:chunk_end] * image_gradient.detach()).sum()
        match_sum = match_sum + output.loss_match_per_sample.detach().sum()
        gt_sum = gt_sum + output.loss_gt_per_sample.detach().sum()
        roi_sum = roi_sum + roi_values.detach().sum()
        weighted_total = weighted_total + chunk_loss.detach()
    proxy = linear_proxy + weighted_total - linear_proxy.detach()
    return AllTimeAuxiliaryOutput(
        proxy,
        match_sum / pair_count,
        gt_sum / pair_count,
        roi_sum / pair_count,
        pair_count,
    )
