"""Training entrypoint that delegates model/data behavior to official FastWAM components."""

from __future__ import annotations

import logging
import os
import shutil
from pathlib import Path

import torch
from accelerate import PartialState
from datasets import config as datasets_config
from fastwam.runtime import (
    _mixed_precision_to_model_dtype,
    _normalize_mixed_precision,
    _resolve_train_device,
    build_datasets,
)
from fastwam.utils import misc
from fastwam.utils.logging_config import setup_logging
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from .model import AoEGuidedFastWAM
from .trainer import AoEGuidedWan22Trainer


# Inputs are cache file paths; output is an existing or newly created absolute symlink.
def _symlink_cache_file(source: str, destination: str) -> str:
    destination_path = Path(destination)
    if not destination_path.exists():
        os.symlink(source, destination)
    return destination


# Inputs are a cache directory and entries; output excludes transient lock/build entries.
def _ignore_cache_transients(_directory: str, names: list[str]) -> list[str]:
    return [name for name in names if name.endswith(".lock") or ".incomplete" in name]


# Inputs are a shared cache and global rank; output activates a lock-isolated symlink cache.
def _activate_rank_dataset_cache(shared_cache: Path, process_index: int) -> None:
    rank_cache = shared_cache.parent / f"{shared_cache.name}_ranks" / f"rank_{process_index:05d}"
    rank_cache.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(
        shared_cache,
        rank_cache,
        copy_function=_symlink_cache_file,
        ignore=_ignore_cache_transients,
        dirs_exist_ok=True,
    )
    os.environ["HF_DATASETS_CACHE"] = str(rank_cache)
    datasets_config.HF_DATASETS_CACHE = str(rank_cache)


# Input is a resolved official-style Hydra config; output is a completed AoE-guided training run.
def run_training(cfg: DictConfig) -> None:
    """Use official construction and training semantics with an external trainer subclass."""
    setup_logging(
        log_level=logging.INFO,
        is_main_process=torch.distributed.get_rank() == 0 if torch.distributed.is_initialized() else True,
    )
    misc.register_work_dir(cfg.output_dir)
    Path(cfg.output_dir).mkdir(parents=True, exist_ok=True)
    OmegaConf.save(OmegaConf.to_container(cfg, resolve=True), Path(cfg.output_dir) / "config.yaml")
    model_dtype = _mixed_precision_to_model_dtype(_normalize_mixed_precision(cfg.mixed_precision))
    model = instantiate(cfg.model, model_dtype=model_dtype, device=_resolve_train_device())
    if not isinstance(model, AoEGuidedFastWAM):
        raise TypeError(f"model config produced {type(model)}, expected AoEGuidedFastWAM")
    state = PartialState()
    datasets_pair = build_datasets(cfg.data) if state.is_main_process else None
    state.wait_for_everyone()
    if not state.is_main_process:
        _activate_rank_dataset_cache(Path(os.environ["HF_DATASETS_CACHE"]), state.process_index)
        datasets_pair = build_datasets(cfg.data)
    state.wait_for_everyone()
    assert datasets_pair is not None
    train_dataset, val_dataset = datasets_pair
    AoEGuidedWan22Trainer(model, train_dataset, val_dataset, cfg=cfg).train()
