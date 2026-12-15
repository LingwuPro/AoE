"""Verify that AoE sidecars leave every native FastWAM sample unchanged."""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from fastwam.utils import misc
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

from aoe_guided_fastwam.dataset import AoEGuidedRobotVideoDataset, native_sample_view


# Input is a nested native value; output raises if baseline and AoE values differ.
def assert_equal(left: Any, right: Any, path: str) -> None:
    """Require exact equality and preserve tensor identity inside the AoE sample."""
    if isinstance(left, torch.Tensor):
        if not isinstance(right, torch.Tensor) or not torch.equal(left, right):
            raise AssertionError(f"native tensor changed at {path}")
        return
    if isinstance(left, dict):
        if not isinstance(right, dict) or left.keys() != right.keys():
            raise AssertionError(f"native mapping changed at {path}")
        for key in left:
            assert_equal(left[key], right[key], f"{path}.{key}")
        return
    if isinstance(left, (list, tuple)):
        if not isinstance(right, type(left)) or len(left) != len(right):
            raise AssertionError(f"native sequence changed at {path}")
        for index, (left_item, right_item) in enumerate(zip(left, right)):
            assert_equal(left_item, right_item, f"{path}[{index}]")
        return
    if left != right:
        raise AssertionError(f"native value changed at {path}: {left!r} != {right!r}")


# Input is a deterministic seed; output initializes every dataset RNG identically.
def seed_everything(seed: int) -> None:
    """Reset Python, NumPy, and Torch before each side of the parity check."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# Input is a benchmark task and sample count; output is an exact native-parity report.
def main() -> None:
    """Instantiate the production dataset and compare delegated and sidecar paths."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=("libero", "robotwin"), required=True)
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--work-dir", type=Path)
    args = parser.parse_args()
    config_dir = Path(__file__).resolve().parents[1] / "configs"
    work_dir = args.work_dir or Path(__file__).resolve().parents[1] / "work_dirs" / "data_contract" / args.task
    work_dir.mkdir(parents=True, exist_ok=True)
    misc.register_work_dir(str(work_dir))
    with initialize_config_dir(config_dir=str(config_dir), version_base="1.3"):
        cfg = compose(config_name="train", overrides=[f"task={args.task}"])
    dataset = instantiate(cfg.data.train)
    if not isinstance(dataset, AoEGuidedRobotVideoDataset):
        raise TypeError(f"unexpected dataset type: {type(dataset)}")
    indices = np.linspace(0, len(dataset) - 1, num=min(args.samples, len(dataset)), dtype=int).tolist()
    for sample_number, index in enumerate(indices):
        seed = 42000 + sample_number
        seed_everything(seed)
        native = dataset.get_native_sample(index)
        seed_everything(seed)
        guided = dataset._get(index)
        guided_native = native_sample_view(guided)
        if native.keys() != guided_native.keys():
            raise AssertionError(
                f"native keys changed at index {index}: {native.keys()} != {guided_native.keys()}"
            )
        assert_equal(native, guided_native, f"sample[{index}]")
        for key, value in guided_native.items():
            if value is not guided[key]:
                raise AssertionError(f"native object identity lost at sample[{index}].{key}")
    print(
        {
            "task": args.task,
            "samples": len(indices),
            "native_contract": "exact",
            "num_frames": dataset.num_frames,
            "action_video_freq_ratio": dataset.action_video_freq_ratio,
            "action_dim": dataset.lerobot_dataset.processor.action_output_dim,
        }
    )


if __name__ == "__main__":
    main()
