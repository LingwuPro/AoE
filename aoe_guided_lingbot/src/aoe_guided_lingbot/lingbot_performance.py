"""Semantics-preserving LingBot attention, sharding, and sampling optimizations."""

from __future__ import annotations

import math
from collections.abc import Iterator
from functools import partial
from types import MethodType
from typing import Any

import torch
import torch.nn.functional as F
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.nn.attention.flex_attention import BlockMask, and_masks, create_block_mask, or_masks
from torch.utils.data import Sampler
from wan_va.modules.model import FlexAttnFunc

_SELF_MASK_CACHE: dict[tuple[Any, ...], BlockMask] = {}
_SELF_MASK_CACHE_LIMIT = 128


# Input is LingBot sequence metadata; output is the exact block-causal self-attention mask.
@torch.no_grad()
def build_cached_self_mask(
    latent_shape: tuple[int, ...],
    action_shape: tuple[int, ...],
    padded_length: int,
    chunk_size: int,
    window_size: int,
    patch_size: tuple[int, ...],
    device: torch.device,
) -> BlockMask:
    """Build eagerly once per shape/cadence and reuse without per-step compilation."""
    key = (
        tuple(latent_shape),
        tuple(action_shape),
        int(padded_length),
        int(chunk_size),
        int(window_size),
        tuple(patch_size),
        str(device),
    )
    cached = _SELF_MASK_CACHE.get(key)
    if cached is not None:
        return cached
    batch, _, latent_frames, latent_height, latent_width = latent_shape
    _, _, action_frames, action_height, action_width = action_shape
    latent_tokens = (
        latent_frames
        * (latent_height // patch_size[1])
        * (latent_width // patch_size[2])
    )
    action_tokens = action_frames * action_height * action_width
    sequence_ids = torch.cat(
        [torch.arange(batch).repeat_interleave(latent_tokens)] * 2
        + [torch.arange(batch).repeat_interleave(action_tokens)] * 2
    )
    latent_frame_ids = (
        torch.arange(latent_frames)
        .view(1, -1, 1, 1)
        .expand(
            batch,
            -1,
            latent_height // patch_size[1],
            latent_width // patch_size[2],
        )
        .flatten()
    )
    action_frame_ids = (
        torch.arange(action_frames)
        .view(1, -1, 1, 1)
        .expand(batch, -1, action_height, action_width)
        .flatten()
    )
    frame_ids = torch.cat(
        [latent_frame_ids.div(chunk_size, rounding_mode="floor") * 2] * 2
        + [action_frame_ids.div(chunk_size, rounding_mode="floor") * 2 + 1] * 2
    )
    noise_ids = torch.cat(
        (
            torch.zeros_like(latent_frame_ids),
            torch.ones_like(latent_frame_ids),
            torch.zeros_like(action_frame_ids),
            torch.ones_like(action_frame_ids),
        )
    )
    sequence_ids = F.pad(sequence_ids, (0, padded_length), value=-1).to(device)
    frame_ids = F.pad(frame_ids, (0, padded_length), value=-1).to(device)
    noise_ids = F.pad(noise_ids, (0, padded_length), value=-1).to(device)

    def same_sequence(_batch: Any, _head: Any, query: Any, key_value: Any) -> torch.Tensor:
        return (sequence_ids[query] == sequence_ids[key_value]) & (sequence_ids[query] >= 0)

    def clean_causal(_batch: Any, _head: Any, query: Any, key_value: Any) -> torch.Tensor:
        return (
            (noise_ids[query] == 1)
            & (noise_ids[key_value] == 1)
            & (frame_ids[key_value] <= frame_ids[query])
        )

    def noise_to_clean(_batch: Any, _head: Any, query: Any, key_value: Any) -> torch.Tensor:
        return (
            (noise_ids[query] == 0)
            & (noise_ids[key_value] == 1)
            & (frame_ids[key_value] < frame_ids[query])
        )

    def noise_self(_batch: Any, _head: Any, query: Any, key_value: Any) -> torch.Tensor:
        return (
            (noise_ids[query] == 0)
            & (noise_ids[key_value] == 0)
            & (frame_ids[key_value] == frame_ids[query])
        )

    def in_window(
        _batch: Any,
        _head: Any,
        query: Any,
        key_value: Any,
        size: int,
    ) -> torch.Tensor:
        return (frame_ids[query] - frame_ids[key_value]).abs() <= size

    mask_mod = and_masks(
        same_sequence,
        or_masks(clean_causal, noise_to_clean, noise_self),
        partial(in_window, size=window_size),
    )
    mask = create_block_mask(
        mask_mod,
        1,
        1,
        sequence_ids.numel(),
        sequence_ids.numel(),
        device=device,
        BLOCK_SIZE=128,
    )
    if len(_SELF_MASK_CACHE) >= _SELF_MASK_CACHE_LIMIT:
        _SELF_MASK_CACHE.pop(next(iter(_SELF_MASK_CACHE)))
    _SELF_MASK_CACHE[key] = mask
    return mask


# Input is LingBot mask metadata; output installs the current exact self-attention mask.
def eager_init_mask(
    latent_shape: tuple[int, ...],
    action_shape: tuple[int, ...],
    padded_length: int,
    chunk_size: int,
    window_size: int,
    patch_size: tuple[int, ...],
    device: torch.device,
) -> None:
    """Replace compiled mask construction while retaining the original mask contract."""
    FlexAttnFunc.attention_mask = build_cached_self_mask(
        latent_shape,
        action_shape,
        padded_length,
        chunk_size,
        window_size,
        patch_size,
        device,
    )


# Input is batch-one Q/K/V; output is exact unmasked text cross-attention.
def cross_sdpa_forward(
    _module: FlexAttnFunc,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Avoid a redundant FlexAttention cross mask for native per-device batch one."""
    del dtype
    return F.scaled_dot_product_attention(
        query.transpose(1, 2),
        key.transpose(1, 2),
        value.transpose(1, 2),
    ).transpose(1, 2)


# Input is an unsharded Wan transformer; output has eager masks and batch-one cross SDPA installed.
def install_attention_optimizations(transformer: torch.nn.Module, batch_size: int) -> None:
    """Install attention optimizations without changing checkpoint parameters."""
    if batch_size != 1:
        raise ValueError("optimized LingBot cross-attention requires per-device batch size one")
    FlexAttnFunc.init_mask = staticmethod(eager_init_mask)
    cross_modules = 0
    for module in transformer.modules():
        if isinstance(module, FlexAttnFunc) and module.is_cross:
            module.forward = MethodType(cross_sdpa_forward, module)
            cross_modules += 1
    if cross_modules == 0:
        raise RuntimeError("LingBot transformer contains no cross-attention modules")


# Input is model/world topology and mixed precision; output is block-only FSDP2/HSDP.
def shard_lingbot_transformer(
    model: torch.nn.Module,
    world_size: int,
    shard_size: int,
    param_dtype: torch.dtype,
) -> torch.nn.Module:
    """Shard once per block and retain gathered parameters through backward."""
    if shard_size <= 0 or world_size % shard_size != 0:
        raise ValueError(f"invalid FSDP shard size {shard_size} for world size {world_size}")
    if shard_size == world_size:
        mesh = init_device_mesh("cuda", (world_size,), mesh_dim_names=("shard",))
    else:
        mesh = init_device_mesh(
            "cuda",
            (world_size // shard_size, shard_size),
            mesh_dim_names=("replica", "shard"),
        )
    policy = MixedPrecisionPolicy(
        param_dtype=param_dtype,
        reduce_dtype=torch.float32,
        cast_forward_inputs=False,
    )
    for block in model.blocks:
        fully_shard(
            block,
            mesh=mesh,
            mp_policy=policy,
            reshard_after_forward=False,
        )
    fully_shard(
        model,
        mesh=mesh,
        mp_policy=policy,
        reshard_after_forward=False,
    )
    return model


class BalancedDistributedSampler(Sampler[int]):
    """Balance variable-length episodes over each gradient-accumulation group."""

    def __init__(
        self,
        dataset: Any,
        num_replicas: int,
        rank: int,
        seed: int,
        accumulation_steps: int,
    ):
        self.dataset = dataset
        self.num_replicas = num_replicas
        self.rank = rank
        self.seed = seed
        self.accumulation_steps = accumulation_steps
        self.epoch = 0
        self.block_size = num_replicas * accumulation_steps
        self.total_size = math.ceil(len(dataset) / self.block_size) * self.block_size
        self.num_samples = self.total_size // num_replicas

    # Input is the current epoch; output is a deterministic rank-balanced index iterator.
    def __iter__(self) -> Iterator[int]:
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch)
        indices = torch.randperm(len(self.dataset), generator=generator).tolist()
        if len(indices) < self.total_size:
            repeats = math.ceil((self.total_size - len(indices)) / len(indices))
            indices.extend((indices * repeats)[: self.total_size - len(indices)])
        rank_indices: list[int] = []
        for start in range(0, self.total_size, self.block_size):
            block = indices[start : start + self.block_size]
            items = sorted(
                ((float(self.dataset.estimate_sample_cost(index)), position, index) for position, index in enumerate(block)),
                reverse=True,
            )
            buckets: list[list[tuple[int, int, float]]] = [[] for _ in range(self.num_replicas)]
            loads = [0.0] * self.num_replicas
            for cost, position, index in items:
                candidates = [
                    candidate
                    for candidate in range(self.num_replicas)
                    if len(buckets[candidate]) < self.accumulation_steps
                ]
                destination = min(candidates, key=lambda candidate: (loads[candidate], candidate))
                buckets[destination].append((position, index, cost))
                loads[destination] += cost
            rank_indices.extend(index for _, index, _ in sorted(buckets[self.rank]))
        return iter(rank_indices)

    # Input is none; output is this rank's padded sample count.
    def __len__(self) -> int:
        return self.num_samples

    # Input is an epoch index; output updates deterministic shuffling state.
    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch
