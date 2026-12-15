"""Deterministic canonical-action sampling from the AoE flow model."""

from __future__ import annotations

import torch

from .teacher import FrozenAoETeacher
from .teacher_architecture import AoETeacherModel


@torch.no_grad()
def integrate_action_flow(
    model: AoETeacherModel, vision: torch.Tensor, state: torch.Tensor, steps: int = 4, seed: int = 0
) -> torch.Tensor:
    """Run the same Gaussian-to-action Euler solver for inference and validation."""
    if steps <= 0:
        raise ValueError("steps must be positive")
    batch = state.shape[0]
    generator = torch.Generator(device=state.device).manual_seed(seed)
    action = torch.randn((batch, 2, 12), generator=generator, device=state.device, dtype=state.dtype)
    for step in range(steps):
        tau = torch.full((batch,), step / steps, device=state.device, dtype=torch.float32)
        velocity = model.expert.predict_velocity(vision, action, state, tau)
        action = action + velocity / steps
    return action.float()


@torch.no_grad()
def sample_canonical_action(
    teacher: FrozenAoETeacher,
    start_image: torch.Tensor,
    future_image: torch.Tensor,
    state: torch.Tensor | None = None,
    steps: int = 4,
    seed: int = 0,
) -> torch.Tensor:
    """Map two [B,3,H,W] floating RGB batches in [0,1] and optional [B,18] states to [B,2,12]."""
    if steps <= 0:
        raise ValueError("steps must be positive")
    for image in (start_image, future_image):
        if image.ndim != 4 or image.shape[1] != 3 or not image.is_floating_point():
            raise ValueError("expected floating-point RGB images [B,3,H,W] in [0,1]")
    batch = start_image.shape[0]
    if batch == 0 or future_image.shape[0] != batch:
        raise ValueError("both images must have the same nonempty batch dimension")
    teacher.assert_frozen()
    parameter = next(teacher.model.parameters())
    if state is None:
        state = parameter.new_zeros(batch, 18)
    elif state.shape != (batch, 18) or not torch.isfinite(state).all():
        raise ValueError("expected finite state [B,18]")
    vision = teacher.model.vision(start_image.to(parameter), future_image.to(parameter))
    return integrate_action_flow(teacher.model, vision, state.to(parameter), steps, seed)
