"""Calibrate frozen AoE confidence from real validation image pairs only."""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .action_flow import sample_action_flow
from .confidence import GROUP_SLICES, ConfidenceAccumulator, ConfidenceConfig
from .pair_dataset import CanonicalPairDataset
from .teacher import FrozenAoETeacher, inference_dtype


def default_config() -> ConfidenceConfig:
    return ConfidenceConfig(
        action_tau_bins=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
        c_min=0.05,
        z_max=4.0,
        temperatures={group: 1.0 for group in GROUP_SLICES},
        tolerances={"start_uv": 0.05, "end_uv": 0.05, "dz": 0.1, "rotation": 0.2, "grip": 0.25},
        shrink_count=128,
    )


@torch.no_grad()
def calibrate(
    teacher: FrozenAoETeacher, loader: DataLoader, config: ConfidenceConfig, seed: int = 0
) -> dict[str, object]:
    """Cache image features once per batch and accumulate only observed arm coordinates."""
    teacher.assert_frozen()
    parameter = next(teacher.model.parameters())
    generator = torch.Generator(device=parameter.device).manual_seed(seed)
    tolerance = torch.ones(12, device=parameter.device)
    for group, action_slice in GROUP_SLICES.items():
        tolerance[action_slice] = config.tolerances[group]
    accumulator = ConfidenceAccumulator(config)
    for batch in loader:
        vision = teacher.model.vision(batch["start_image"].to(parameter), batch["future_image"].to(parameter))
        action = batch["action"].to(parameter)
        state = batch["state"].to(parameter)
        edges = config.action_tau_bins
        for index, (low, high) in enumerate(itertools.pairwise(edges)):
            tau = action.new_full((action.shape[0],), (low + high) / 2.0)
            flow = sample_action_flow(action, tau, generator=generator)
            velocity = teacher.model.expert.predict_velocity(vision, flow.noisy_action, state, tau)
            residuals = ((velocity.float() - flow.target_velocity.float()) / tolerance).cpu()
            for domain, residual, mask in zip(batch["domain"], residuals, batch["arm_mask"], strict=True):
                accumulator.update(f"{domain}:{index}", residual, mask)
    teacher.assert_frozen()
    return accumulator.finalize()


def main(dataset_cls=CanonicalPairDataset) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    device = torch.device(args.device)
    dataset = dataset_cls(args.manifest, "val")
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)
    teacher = FrozenAoETeacher.from_files(args.checkpoint, device=device, dtype=inference_dtype(device))
    payload = calibrate(teacher, loader, default_config(), args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
