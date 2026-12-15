"""Clean latent estimators for the two native world-model flow conventions."""

from __future__ import annotations

import torch


# Inputs are Cosmos denoiser output x0 [B,C,T,H,W]; output is the same clean latent.
def cosmos_clean_from_denoiser_x0(model_pred_x0: torch.Tensor) -> torch.Tensor:
    """Use Cosmos' native x0 prediction directly."""
    return model_pred_x0


# Inputs follow LingBot x_sigma=(1-sigma)x0+sigma*noise; output is x0 [B,C,F,H,W].
def lingbot_clean_from_velocity(
    noisy_latent: torch.Tensor,
    velocity: torch.Tensor,
    sigma: torch.Tensor,
    time_dim: int = 2,
) -> torch.Tensor:
    """Recover LingBot clean latent as x_sigma-sigma*v."""
    shape = [1] * noisy_latent.ndim
    if sigma.ndim == 1:
        shape[time_dim] = sigma.shape[0]
        sigma = sigma.reshape(shape)
    elif sigma.ndim == 2:
        shape[0], shape[time_dim] = sigma.shape
        sigma = sigma.reshape(shape)
    return noisy_latent - sigma.to(noisy_latent.dtype) * velocity

