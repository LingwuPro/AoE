"""Temporal masking for fixed-length Cosmos video training."""

from __future__ import annotations

import torch


# Inputs are latent loss [B,C,T,H,W] and real pixel lengths [B]; output is a masked scalar loss.
def reduce_real_video_loss(
    loss: torch.Tensor,
    valid_pixel_frames: torch.Tensor,
    temporal_compression: int,
    reduction: str,
    cp_rank: int = 0,
    cp_size: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Supervise every latent block containing real frames and ignore padding-only blocks."""
    if not 0 <= cp_rank < cp_size:
        raise ValueError(f"invalid context parallel rank/size: {cp_rank}/{cp_size}")
    valid_pixel_frames = valid_pixel_frames.to(device=loss.device, dtype=torch.long).reshape(-1)
    global_latent_frames = loss.shape[2] * cp_size
    valid_latent_frames = 1 + torch.div(
        valid_pixel_frames - 1 + temporal_compression - 1,
        temporal_compression,
        rounding_mode="floor",
    )
    valid_latent_frames = valid_latent_frames.clamp(max=global_latent_frames)
    time = cp_rank * loss.shape[2] + torch.arange(loss.shape[2], device=loss.device)
    time = time.view(1, 1, -1, 1, 1)
    mask = time < valid_latent_frames.view(-1, 1, 1, 1, 1)
    spatial = loss.shape[3] * loss.shape[4]
    if reduction == "mean":
        denominator = valid_latent_frames.sum() * loss.shape[1] * spatial
    elif reduction == "sum":
        denominator = valid_latent_frames.sum() * spatial
    else:
        raise ValueError(f"invalid loss_reduce: {reduction}")
    reduced = cp_size * (loss * mask).sum() / denominator.clamp_min(1)
    return reduced, valid_latent_frames
