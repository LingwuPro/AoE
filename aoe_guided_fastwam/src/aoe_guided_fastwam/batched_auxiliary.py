"""Batched, memory-bounded AoE supervision for native FastWAM windows."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .action_flow import ActionFlowBatch, sample_action_flow
from .losses import AoEActionConsistencyLoss
from .roi import build_roi_weight, roi_charbonnier_per_sample


@dataclass(frozen=True)
class BatchedAuxiliaryOutput:
    proxy_loss: torch.Tensor
    match_loss: torch.Tensor
    gt_loss: torch.Tensor
    roi_loss: torch.Tensor
    pair_count: int


# Inputs are batched future sequences; output is a first-order proxy over every valid native video transition.
def batched_auxiliary_proxy(
    action_loss: AoEActionConsistencyLoss,
    start_image: torch.Tensor,
    future_prediction: torch.Tensor,
    future_gt: torch.Tensor,
    action: torch.Tensor,
    state: torch.Tensor,
    arm_mask: torch.Tensor,
    future_mask: torch.Tensor,
    domains: list[str],
    lambda_match: float,
    lambda_gt: float,
    lambda_roi: float,
    warmup: float,
    roi_alpha: float,
    roi_sigma_px: float,
    chunk_size: int,
) -> BatchedAuxiliaryOutput:
    """Flatten valid pairs while immediately releasing each frozen-teacher graph."""
    if chunk_size <= 0:
        raise ValueError("auxiliary chunk size must be positive")
    if future_prediction.ndim != 5 or future_gt.ndim != 5:
        raise ValueError("future prediction and GT must be [B,T,3,H,W]")
    if future_prediction.shape[:2] != future_mask.shape:
        raise ValueError("future mask must align with predicted future frames")
    batch_ids, time_ids = future_mask.bool().nonzero(as_tuple=True)
    pair_count = int(batch_ids.numel())
    if pair_count == 0:
        zero = future_prediction.sum() * 0.0
        return BatchedAuxiliaryOutput(zero, zero.detach(), zero.detach(), zero.detach(), 0)
    predicted = future_prediction[batch_ids, time_ids]
    target = future_gt[batch_ids, time_ids]
    starts = start_image[batch_ids]
    actions = action[batch_ids, time_ids]
    states = state[batch_ids, time_ids]
    masks = arm_mask[batch_ids, time_ids]
    pair_domains = [domains[int(index)] for index in batch_ids.cpu().tolist()]
    flow = sample_action_flow(actions)
    match_sum = predicted.new_zeros(())
    gt_sum = predicted.new_zeros(())
    roi_sum = predicted.new_zeros(())
    weighted_total = predicted.new_zeros(())
    linear_proxy = predicted.new_zeros(())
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
        roi_values = roi_charbonnier_per_sample(predicted_chunk, target[chunk_start:chunk_end], roi.weight)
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
    return BatchedAuxiliaryOutput(
        proxy,
        match_sum / pair_count,
        gt_sum / pair_count,
        roi_sum / pair_count,
        pair_count,
    )
