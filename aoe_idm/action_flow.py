"""AoE native linear flow path with explicit action_tau naming."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class ActionFlowBatch:
    action_tau: torch.Tensor
    noise: torch.Tensor
    noisy_action: torch.Tensor
    target_velocity: torch.Tensor


# Inputs are canonical actions [B,2,12]; output is one common-noise flow sample.
def sample_action_flow(
    actions: torch.Tensor, action_tau: torch.Tensor | None = None, *, generator: torch.Generator | None = None
) -> ActionFlowBatch:
    """Sample a_tau=(1-tau)xi+tau*a and target velocity a-xi."""
    if actions.ndim != 3 or actions.shape[1:] != (2, 12):
        raise ValueError(f"expected actions [B,2,12], got {tuple(actions.shape)}")
    batch = actions.shape[0]
    tau = (
        torch.rand(batch, device=actions.device, dtype=actions.dtype, generator=generator)
        if action_tau is None
        else action_tau.to(actions)
    )
    if tau.shape != (batch,):
        raise ValueError(f"expected action_tau [B], got {tuple(tau.shape)}")
    noise = torch.randn(actions.shape, dtype=actions.dtype, device=actions.device, generator=generator)
    tau_3d = tau[:, None, None]
    noisy_action = (1.0 - tau_3d) * noise + tau_3d * actions
    return ActionFlowBatch(tau, noise, noisy_action, actions - noise)


# Inputs are a noisy action and velocity [B,2,12]; output is recovered clean action.
def recover_clean_action(noisy_action: torch.Tensor, velocity: torch.Tensor, action_tau: torch.Tensor) -> torch.Tensor:
    """Recover clean action for the AoE linear path."""
    return noisy_action + (1.0 - action_tau[:, None, None]) * velocity
