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
    counts = future_counts.detach().cpu().reshape(-1).tolist()
    if len(counts) != future_prediction.shape[0] or len(domains) != len(counts):
        raise ValueError("one length and domain are required per clip")
    if not counts or any(n <= 0 or n > min(future_prediction.shape[2], future_gt.shape[1]) for n in counts):
        raise ValueError("invalid aligned future length")
    outputs = []
    for i in range(len(counts)):
        one = slice(i, i + 1)
        outputs.append(_single_clip_proxy(
            action_loss, start_image[one], future_prediction[one], future_gt[one],
            action[one], state[one], arm_mask[one], future_counts[one], domains[one],
            lambda_match, lambda_gt, lambda_roi, warmup, roi_alpha, roi_sigma_px, chunk_size,
        ))
    total = sum(counts)
    def average(field):
        return sum(getattr(o, field) * (n / total) for o, n in zip(outputs, counts))
    return AllTimeAuxiliaryOutput(average("proxy_loss"), average("match_loss"),
                                  average("gt_loss"), average("roi_loss"), total)


def _single_clip_proxy(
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
    if future_prediction.shape[0] != 1 or future_counts.numel() != 1:
        raise ValueError("all-time auxiliary supervision requires the native batch size of one")
    pair_count = int(future_counts.item())
    predicted = future_prediction[0, :, :pair_count].permute(1, 0, 2, 3)
    target = future_gt[0, :pair_count]
    starts = start_image[:1].expand(pair_count, -1, -1, -1)
    actions = action[0, :pair_count]
    states = state[0, :pair_count]
    masks = arm_mask[0, :pair_count]
    pair_domains = [domains[0]] * pair_count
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
        linear_proxy = linear_proxy + (predicted[chunk_start:chunk_end].float() * image_gradient.detach().float()).sum()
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
