"""Frozen AoE confidence calibration computed only from real future frames."""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from pathlib import Path

import torch

GROUP_SLICES = {
    "start_uv": slice(0, 2),
    "end_uv": slice(2, 4),
    "dz": slice(4, 5),
    "rotation": slice(5, 11),
    "grip": slice(11, 12),
}


@dataclass(frozen=True)
class ConfidenceConfig:
    action_tau_bins: tuple[float, ...]
    c_min: float
    z_max: float
    temperatures: dict[str, float]
    tolerances: dict[str, float]
    shrink_count: int


class FrozenConfidenceTable:
    def __init__(self, config: ConfidenceConfig, cells: dict[str, list[list[float]]], fallback: list[list[float]]):
        self.config = config
        self.cells = cells
        self.fallback = torch.tensor(fallback, dtype=torch.float32)
        for key, array in [("fallback", fallback), *cells.items()]:
            values = torch.as_tensor(array)
            if values.shape != (2, 12) or not ((values >= 0) & (values <= 1)).all():
                raise ValueError(f"invalid confidence cell {key}: expected [2,12] weights in [0,1]")

    # Input is a JSON path; output is a frozen table without artifact verification.
    @classmethod
    def from_json(cls, path: Path) -> FrozenConfidenceTable:
        """Load calibrated action-group confidence values."""
        payload = json.loads(path.read_text(encoding="utf-8"))
        config = ConfidenceConfig(**payload["config"])
        return cls(config, payload["cells"], payload["fallback"])

    # Inputs are domain ids [B] and tau [B]; output is confidence [B,2,12].
    def lookup(self, domains: list[str], action_tau: torch.Tensor) -> torch.Tensor:
        """Use a conservative global fallback for unknown domains."""
        if action_tau.shape != (len(domains),):
            raise ValueError("expected one flow time per domain label")
        bins = torch.bucketize(action_tau.detach().float().cpu(), torch.tensor(self.config.action_tau_bins[1:-1]))
        output = []
        for domain, bin_index in zip(domains, bins.tolist(), strict=True):
            key = f"{domain}:{bin_index}"
            values = self.cells.get(key)
            if values is None:
                warnings.warn(f"unknown confidence cell {key}; using conservative fallback", stacklevel=2)
                output.append(self.fallback)
            else:
                output.append(torch.tensor(values, dtype=torch.float32))
        return torch.stack(output).to(
            device=action_tau.device, dtype=action_tau.dtype if action_tau.is_floating_point() else torch.float32
        )


# Inputs are real-teacher residual [B,2,12]; output is detached confidence [B,2,12].
def online_confidence(
    real_velocity: torch.Tensor,
    target_velocity: torch.Tensor,
    tolerances: torch.Tensor,
    c_min: float,
    z_max: float,
) -> torch.Tensor:
    """Compute detached per-dimension and group-shared confidence from the GT branch."""
    residual_sq = ((real_velocity - target_velocity) / tolerances.clamp_min(1e-6)).square().clamp_max(z_max**2)
    confidence = torch.empty_like(residual_sq)
    for group_slice in GROUP_SLICES.values():
        group = residual_sq[..., group_slice]
        group_mean = group.mean(dim=-1, keepdim=True)
        confidence[..., group_slice] = torch.exp(-(group + group_mean) / 4.0)
    return confidence.clamp(c_min, 1.0).detach()


class ConfidenceAccumulator:
    """Accumulate clipped squared residuals per domain, flow bin and valid arm."""

    def __init__(self, config: ConfidenceConfig):
        if config.shrink_count <= 0:
            raise ValueError("shrink_count must be positive")
        self.config = config
        self.error_sums: dict[str, torch.Tensor] = {}
        self.counts: dict[str, torch.Tensor] = {}

    def update(self, key: str, residual: torch.Tensor, arm_mask: torch.Tensor) -> None:
        if residual.shape != (2, 12) or arm_mask.shape != (2,):
            raise ValueError("expected residual [2,12] and arm_mask [2]")
        active = arm_mask.detach().cpu().bool()[:, None]
        error = residual.detach().cpu().double().masked_fill(~active, 0)
        if not error.isfinite().all():
            raise ValueError(f"non-finite residual for {key}")
        if key not in self.error_sums:
            self.error_sums[key] = torch.zeros_like(error)
            self.counts[key] = torch.zeros((2, 1), dtype=torch.long)
        self.error_sums[key] += error.square().clamp_max(self.config.z_max**2)
        self.counts[key] += active

    def finalize(self) -> dict[str, object]:
        if not self.counts:
            raise ValueError("confidence calibration requires validation residuals")
        total_count = sum(self.counts.values())
        if not total_count.any():
            raise ValueError("confidence calibration requires supervised arms")
        config = self.config
        temperature = torch.ones(2, 12)
        for group, action_slice in GROUP_SLICES.items():
            temperature[..., action_slice] = config.temperatures[group]

        def confidence(error_sum: torch.Tensor, count: torch.Tensor) -> torch.Tensor:
            error = error_sum / count.clamp_min(1)
            return torch.exp(-error / temperature).clamp(config.c_min, 1.0)

        global_confidence = confidence(sum(self.error_sums.values()), total_count)
        # An arm never observed in validation has no evidence for a high confidence.
        fallback = torch.where(total_count > 0, global_confidence * 0.8, config.c_min)
        cells = {}
        for key, count in self.counts.items():
            raw = confidence(self.error_sums[key], count)
            alpha = (count / config.shrink_count).clamp_max(1.0)
            cells[key] = (alpha * raw + (1.0 - alpha) * fallback).tolist()
        return {"config": config.__dict__, "cells": cells, "fallback": fallback.tolist()}


def calibrate_confidence(
    residuals: dict[str, list[torch.Tensor]],
    config: ConfidenceConfig,
    arm_masks: dict[str, list[torch.Tensor]] | None = None,
) -> dict[str, object]:
    """Calibrate precomputed [2,12] residuals with optional per-observation [2] masks."""
    accumulator = ConfidenceAccumulator(config)
    for key, values in residuals.items():
        masks = arm_masks[key] if arm_masks is not None else [torch.ones(2)] * len(values)
        for value, mask in zip(values, masks, strict=True):
            accumulator.update(key, value, mask)
    return accumulator.finalize()
