"""Isolated LingBot configs preserving benchmark-native action/video cadence."""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path

from wan_va.configs import VA_CONFIGS

LIBERO_ACTION_SCHEMA = "libero_delta_xyz_axis_angle_gripper_v1"


# Input is a prepared LIBERO dataset root; output is successful schema validation or an exception.
def validate_libero_action_schema(dataset_path: str) -> None:
    """Reject old 0/1-gripper datasets before allocating the training model."""
    root = Path(dataset_path).resolve()
    info_paths = sorted(root.rglob("meta/info.json"))
    if not info_paths:
        raise FileNotFoundError(f"no LIBERO repositories found under {root}")
    for info_path in info_paths:
        marker_path = info_path.with_name("action_schema.json")
        if not marker_path.is_file():
            raise FileNotFoundError(f"LIBERO action schema marker is missing: {marker_path}")
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
        if marker.get("schema") != LIBERO_ACTION_SCHEMA or marker.get("gripper") != {
            "open": -1.0,
            "close": 1.0,
        }:
            raise ValueError(f"incompatible LIBERO action schema: {marker_path}")


# Input is libero or robotwin; output is a native LingBot config with AoE fields.
def build_config(benchmark: str):
    """Keep LingBot's 4/16 actions-per-frame and 4/2 frame chunks unchanged."""
    if benchmark not in ("libero", "robotwin"):
        raise ValueError(f"unsupported benchmark: {benchmark}")
    config = copy.deepcopy(VA_CONFIGS[f"{benchmark}_train"])
    config.dataset_path = os.environ["LINGBOT_DATASET_PATH"]
    if benchmark == "libero":
        validate_libero_action_schema(config.dataset_path)
    config.empty_emb_path = os.environ["LINGBOT_EMPTY_EMBEDDING"]
    config.wan22_pretrained_model_name_or_path = os.environ["LINGBOT_PRETRAINED_MODEL"]
    config.save_root = os.environ["RUN_DIR"]
    config.enable_wandb = False
    config.warmup_steps = int(os.environ.get("NATIVE_WARMUP_STEPS", 500 if benchmark == "libero" else 3000))
    config.weight_decay = float(os.environ.get("NATIVE_WEIGHT_DECAY", "0.1"))
    config.num_steps = int(os.environ.get("TRAIN_STEPS", str(config.num_steps)))
    config.save_interval = int(os.environ.get("SAVE_INTERVAL", "1000" if benchmark == "libero" else "5000"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    global_batch_size = int(os.environ.get("WORLD_MODEL_GLOBAL_BATCH_SIZE", "64"))
    config.batch_size = int(os.environ.get("LINGBOT_MICROBATCH", config.batch_size))
    if min(global_batch_size, world_size, config.batch_size, config.num_steps, config.save_interval) <= 0:
        raise ValueError("World size, batch sizes, training steps and save interval must be positive")
    distributed_batch_size = world_size * config.batch_size
    if global_batch_size % distributed_batch_size != 0:
        raise ValueError(
            f"global batch size {global_batch_size} must be divisible by world size * batch size "
            f"({distributed_batch_size})"
        )
    if config.num_steps % config.save_interval != 0:
        raise ValueError("save interval must divide training steps so the final checkpoint is always persisted")
    config.gradient_accumulation_steps = global_batch_size // distributed_batch_size
    config.global_batch_size = global_batch_size
    config.aoe_benchmark = benchmark
    config.aoe_alignment_manifest = os.environ["AOE_LINGBOT_ALIGNMENT_MANIFEST"]
    config.aoe_trajectory_index = os.environ["AOE_TRAJECTORY_INDEX"]
    config.aoe_max_latent_frames = int(os.environ.get("WORLD_MODEL_MAX_LATENT_FRAMES", "9"))
    config.aoe_teacher_checkpoint = os.environ["AOE_TEACHER_CHECKPOINT"]
    config.aoe_teacher_manifest = os.environ.get("AOE_TEACHER_MANIFEST", "")
    config.aoe_confidence_table = os.environ["AOE_TEACHER_CONFIDENCE"]
    config.aoe_lambda_match = float(os.environ.get("AOE_LAMBDA_MATCH", "1.0"))
    config.aoe_lambda_gt = float(os.environ.get("AOE_LAMBDA_GT", "1.0"))
    config.aoe_lambda_roi = float(os.environ.get("AOE_LAMBDA_ROI", "0.1"))
    config.aoe_warmup_steps = int(os.environ.get("AOE_WARMUP_STEPS", "1000"))
    config.aoe_roi_alpha = float(os.environ.get("AOE_ROI_ALPHA", "4.0"))
    config.aoe_roi_sigma_px = float(os.environ.get("AOE_ROI_SIGMA_PX", "10.0"))
    # Appendix I's optimizer schedule evaluates the complete auxiliary
    # objective every second optimizer step and uses teacher chunks of eight.
    config.aoe_aux_chunk_size = int(os.environ.get("AOE_AUX_CHUNK_SIZE", "8"))
    config.aoe_aux_interval = int(os.environ.get("AOE_AUX_INTERVAL", "2"))
    config.aoe_vae_checkpoint = os.environ.get("AOE_VAE_CHECKPOINT", "1") == "1"
    config.aoe_teacher_backward_offload = os.environ.get("AOE_TEACHER_BACKWARD_OFFLOAD", "1") == "1"
    # The SDPA fast path omits sample masks and is valid only for one sequence.
    config.aoe_optimized_attention = config.batch_size == 1 and os.environ.get("AOE_OPTIMIZED_ATTENTION", "1") == "1"
    config.aoe_optimized_fsdp = os.environ.get("AOE_OPTIMIZED_FSDP", "1") == "1"
    config.aoe_balanced_sampler = os.environ.get("AOE_BALANCED_SAMPLER", "1") == "1"
    local_world_size = int(os.environ.get("LOCAL_WORLD_SIZE", str(world_size)))
    config.aoe_fsdp_shard_size = int(os.environ.get("AOE_FSDP_SHARD_SIZE", str(local_world_size)))
    config.aoe_dataset_init_workers = int(os.environ.get("DATASET_INIT_WORKERS", "8"))
    config.aoe_data_loader_workers = int(os.environ.get("DATA_LOADER_WORKERS", os.environ.get("WORKERS", "4")))
    if config.aoe_dataset_init_workers <= 0:
        raise ValueError("dataset initialization workers must be positive")
    if config.aoe_data_loader_workers < 0:
        raise ValueError("data loader workers must be non-negative")
    if config.aoe_aux_interval <= 0:
        raise ValueError("auxiliary interval must be positive")
    if config.aoe_max_latent_frames < 2:
        raise ValueError("world-model windows require at least two latent frames")
    if config.aoe_fsdp_shard_size <= 0 or world_size % config.aoe_fsdp_shard_size != 0:
        raise ValueError(
            f"FSDP shard size {config.aoe_fsdp_shard_size} must divide world size {world_size}"
        )
    return config
