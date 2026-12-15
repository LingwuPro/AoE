"""ConfigStore entries for the isolated AoE-guided Cosmos project."""

from __future__ import annotations

import os
from copy import deepcopy
from pathlib import Path

from cosmos_predict2.configs.base.config import make_config as make_base_config
from cosmos_predict2.configs.base.config_video2world import get_cosmos_predict2_video2world_pipeline
from cosmos_predict2.models.video2world_model import Predict2ModelManagerConfig
from hydra.core.config_store import ConfigStore
from imaginaire.constants import get_cosmos_predict2_gr00t_checkpoint
from imaginaire.lazy_config import LazyCall as L
from megatron.core import parallel_state
from torch.utils.data import DataLoader, DistributedSampler

from aoe_guided_cosmos.cosmos_model import AoECosmosConfig, AoEGuidedCosmosModel
from aoe_guided_cosmos.batch import collate_aligned
from aoe_guided_cosmos.dataset import AlignedCosmosDataset


# Input is a dataset; output is the native Cosmos distributed sampler.
def get_sampler(dataset: AlignedCosmosDataset) -> DistributedSampler:
    """Construct the model-parallel aware training sampler."""
    return DistributedSampler(
        dataset,
        num_replicas=parallel_state.get_data_parallel_world_size(),
        rank=parallel_state.get_data_parallel_rank(),
        shuffle=True,
        seed=0,
    )


# Input is none; output is the full official Cosmos config with new isolated groups.
def make_config():
    """Register 14B H800 training with exactly 93 frames and one conditional frame."""
    config = make_base_config()
    manifest = os.environ["AOE_COSMOS_DATA_MANIFEST"]
    teacher_checkpoint = os.environ.get("AOE_TEACHER_CHECKPOINT", "")
    teacher_manifest = os.environ.get("AOE_TEACHER_MANIFEST", "")
    confidence_table = os.environ.get("AOE_TEACHER_CONFIDENCE", "")
    initial_checkpoint = os.environ.get(
        "COSMOS_INITIAL_CHECKPOINT",
        get_cosmos_predict2_gr00t_checkpoint(
            gr00t_variant="gr1", model_size="14B", resolution="480", fps=16, aspect_ratio="16:9"
        ),
    )
    tokenizer_checkpoint = os.environ.get(
        "COSMOS_TOKENIZER_CHECKPOINT", str(Path(initial_checkpoint).parent / "tokenizer" / "tokenizer.pth")
    )
    pipe_config = deepcopy(get_cosmos_predict2_video2world_pipeline(model_size="14B", resolution="480", fps=16))
    pipe_config.tokenizer.vae_pth = tokenizer_checkpoint
    pipe_config.guardrail_config.enabled = False
    pipe_config.prompt_refiner_config.enabled = False
    dataset = L(AlignedCosmosDataset)(manifest=manifest, video_size=(432, 768), seed=0, split="train")
    dataloader = L(DataLoader)(
        dataset=dataset,
        sampler=L(get_sampler)(dataset=dataset),
        batch_size=int(os.environ.get("COSMOS_LOADER_BATCH", "1")),
        collate_fn=collate_aligned,
        drop_last=True,
        num_workers=8,
        pin_memory=True,
    )
    model = L(AoEGuidedCosmosModel)(
        config=AoECosmosConfig(
            pipe_config=pipe_config,
            model_manager_config=L(Predict2ModelManagerConfig)(dit_path=initial_checkpoint, text_encoder_path=""),
            fsdp_shard_size=int(os.environ.get("FSDP_SHARD_SIZE", os.environ.get("WORLD_SIZE", "8"))),
            high_sigma_ratio=0.05,
            teacher_checkpoint=teacher_checkpoint,
            teacher_manifest=teacher_manifest,
            confidence_table=confidence_table,
            lambda_match=float(os.environ.get("AOE_LAMBDA_MATCH", "1.0")),
            lambda_gt=float(os.environ.get("AOE_LAMBDA_GT", "1.0")),
            lambda_roi=float(os.environ.get("AOE_LAMBDA_ROI", "0.1")),
            auxiliary_chunk_size=int(os.environ.get("AOE_AUX_CHUNK_SIZE", "8")),
            teacher_backward_offload=os.environ.get("AOE_TEACHER_BACKWARD_OFFLOAD", "1") == "1",
            dit_activation_offload=os.environ.get("AOE_DIT_ACTIVATION_OFFLOAD", "1") == "1",
            vae_activation_offload=os.environ.get("AOE_VAE_ACTIVATION_OFFLOAD", "1") == "1",
        ),
        _recursive_=False,
    )
    store = ConfigStore.instance()
    store.store(group="model", package="model", name="aoe_cosmos_14b_480", node=model)
    store.store(group="dataloader_train", package="dataloader_train", name="aoe_aligned", node=dataloader)
    experiment = {
        "defaults": [
            {"override /model": "aoe_cosmos_14b_480"},
            {"override /dataloader_train": "aoe_aligned"},
            {"override /dataloader_val": "mock"},
            {"override /optimizer": "fusedadamw"},
            {"override /scheduler": "lambdalinear"},
            {"override /ckpt_type": "standard"},
            "_self_",
        ],
        "optimizer": {"lr": float(os.environ.get("COSMOS_LR", 2 ** -15))},
        "scheduler": {"f_max": [0.2], "f_min": [0.1], "warm_up_steps": [1000], "cycle_lengths": [100000]},
        "model_parallel": {"context_parallel_size": int(os.environ.get("CONTEXT_PARALLEL_SIZE", "8"))},
        "trainer": {
            "distributed_parallelism": "fsdp",
            "max_iter": int(os.environ.get("TRAIN_STEPS", "10000")),
            "callbacks": {"iter_speed": {"hit_thres": 200}},
        },
        "checkpoint": {"save_iter": int(os.environ.get("SAVE_INTERVAL", "500"))},
        "job": {"project": "aoe_guided_cosmos", "group": "video2world", "name": os.environ["RUN_NAME"]},
    }
    store.store(group="experiment", package="_global_", name="aoe_guided_14b", node=experiment)
    return config
