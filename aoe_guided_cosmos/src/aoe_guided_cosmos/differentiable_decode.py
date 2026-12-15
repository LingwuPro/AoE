"""Differentiable access to the frozen Cosmos video tokenizer."""

from __future__ import annotations

from typing import Any

import torch
from torch.utils.checkpoint import checkpoint


# Inputs are a causal Cosmos VAE, latent [B,C,T,H,W], and scale; output is decoded RGB video.
def _decode_temporally_checkpointed(vae: Any, latent: torch.Tensor, scale: list[Any]) -> torch.Tensor:
    """Checkpoint each causal decoder time slice while carrying its feature cache explicitly."""
    vae.clear_cache()
    if isinstance(scale[0], torch.Tensor):
        value = latent / scale[1].view(1, vae.z_dim, 1, 1, 1) + scale[0].view(1, vae.z_dim, 1, 1, 1)
    else:
        value = latent / scale[1] + scale[0]
    transformed = vae.conv2(value)
    feature_cache: list[torch.Tensor] = []
    outputs = []

    # Inputs are one latent frame and encoded causal cache tensors; outputs are RGB frames and updated cache tensors.
    def decode_frame(frame_value: torch.Tensor, *cached_values: torch.Tensor) -> tuple[torch.Tensor, ...]:
        updated_cache: list[torch.Tensor | str | None]
        if cached_values:
            updated_cache = ["Rep" if item.numel() == 0 else item for item in cached_values]
        else:
            updated_cache = [None] * vae._conv_num
        feature_index = [0]
        frame_output = vae.decoder(frame_value, feat_cache=updated_cache, feat_idx=feature_index)
        if cached_values and feature_index[0] != len(updated_cache):
            raise RuntimeError("Cosmos VAE temporal cache count changed between frames")
        if not cached_values:
            updated_cache = updated_cache[: feature_index[0]]
        encoded_cache = []
        for item in updated_cache:
            if isinstance(item, torch.Tensor):
                encoded_cache.append(item)
            elif item == "Rep":
                encoded_cache.append(frame_value.new_empty(0))
            else:
                raise RuntimeError("Cosmos VAE temporal cache contains an uninitialized entry")
        return (frame_output, *encoded_cache)

    for frame_index in range(transformed.shape[2]):
        frame = transformed[:, :, frame_index : frame_index + 1]
        checkpoint_output = checkpoint(decode_frame, frame, *feature_cache, use_reentrant=False)
        output = checkpoint_output[0]
        feature_cache = list(checkpoint_output[1:])
        if frame_index == 1 and any(item.numel() == 0 for item in feature_cache):
            raise RuntimeError("Cosmos VAE temporal cache did not become tensor-valued after two frames")
        outputs.append(output)
    vae.clear_cache()
    return torch.cat(outputs, dim=2)


# Inputs are a Cosmos tokenizer and normalized latents [B,C,T,H,W]; output is differentiably decoded video.
def decode_video_with_grad(tokenizer: Any, latent: torch.Tensor, use_checkpoint: bool = True) -> torch.Tensor:
    """Bypass the inference-only no-grad wrapper while preserving native tokenizer normalization."""

    # Input is a normalized latent [B,C,T,H,W]; output is decoded video [B,3,T',H',W'].
    def decode_impl(value: torch.Tensor) -> torch.Tensor:
        wrapper = tokenizer.model
        num_frames = value.shape[2]
        if num_frames == 1:
            value = (value * wrapper.img_std.type_as(value)) + wrapper.img_mean.type_as(value)
        else:
            value = (value * wrapper.video_std[:, :, :num_frames].type_as(value)) + wrapper.video_mean[
                :, :, :num_frames
            ].type_as(value)
        input_dtype = value.dtype
        with wrapper.context:
            if not wrapper.is_amp:
                value = value.to(wrapper.dtype)
            temporal_surface = all(
                hasattr(wrapper.model, name) for name in ("clear_cache", "conv2", "decoder", "z_dim")
            )
            if use_checkpoint and torch.is_grad_enabled() and value.requires_grad and temporal_surface:
                decoded = _decode_temporally_checkpointed(wrapper.model, value, wrapper.scale)
            else:
                decoded = wrapper.model.decode(value, wrapper.scale)
        return decoded.to(input_dtype)

    if use_checkpoint and torch.is_grad_enabled() and latent.requires_grad:
        wrapper = tokenizer.model
        temporal_surface = all(
            hasattr(wrapper.model, name) for name in ("clear_cache", "conv2", "decoder", "z_dim")
        )
        if not temporal_surface:
            return checkpoint(decode_impl, latent, use_reentrant=False)
    return decode_impl(latent)
