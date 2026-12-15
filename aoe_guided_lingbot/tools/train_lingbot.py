"""Eight-GPU LingBot training entry for the isolated AoE-guided implementation."""

from __future__ import annotations

import argparse
import os

import torch
import torch.distributed as dist
from wan_va.utils import init_logger, logger

from aoe_guided_lingbot.config import build_config
from aoe_guided_lingbot.lingbot_trainer import AoEGuidedLingBotTrainer


# Inputs are global/local ranks; output is an NCCL group bound to the local CUDA device.
def initialize_distributed(world_size: int, local_rank: int, rank: int) -> None:
    """Bind every rank explicitly so multi-node barriers cannot infer the wrong GPU."""
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    dist.init_process_group(
        backend="nccl",
        init_method="env://",
        rank=rank,
        world_size=world_size,
        device_id=device,
    )


# Input is CLI benchmark; output is a complete native LingBot training run.
def main() -> None:
    """Initialize official distributed runtime and launch the extended trainer."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", choices=("libero", "robotwin"), required=True)
    args = parser.parse_args()
    init_logger()
    config = build_config(args.benchmark)
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    initialize_distributed(world_size, local_rank, rank)
    config.rank = rank
    config.local_rank = local_rank
    config.world_size = world_size
    if rank == 0:
        logger.info(
            f"AoE-guided LingBot benchmark={args.benchmark}, frame_chunk={config.frame_chunk_size}, "
            f"actions_per_frame={config.action_per_frame}, steps={config.num_steps}, "
            f"global_batch={config.global_batch_size}, accumulation={config.gradient_accumulation_steps}, "
            f"vae_checkpoint={config.aoe_vae_checkpoint}, optimized_attention={config.aoe_optimized_attention}, "
            f"optimized_fsdp={config.aoe_optimized_fsdp}, fsdp_shard={config.aoe_fsdp_shard_size}, "
            f"balanced_sampler={config.aoe_balanced_sampler}, max_latent_frames={config.aoe_max_latent_frames}, "
            f"aux_interval={config.aoe_aux_interval}, "
            "aux_micro_step=sync"
        )
    AoEGuidedLingBotTrainer(config).train()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
