"""Official FastWAM trainer with isolated video-only auxiliary backward."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

import torch
from fastwam.trainer import Wan22Trainer

from .model import AoEGuidedFastWAM


# Input is one parameter gradient; output is a same-shaped zero auxiliary gradient.
def _zero_auxiliary_gradient(gradient: torch.Tensor) -> torch.Tensor:
    """Block auxiliary updates to native action-only parameters."""
    return torch.zeros_like(gradient)


# Inputs are native/auxiliary scalars and action parameters; output accumulates isolated gradients.
def backward_with_isolated_action_auxiliary(
    native_loss: torch.Tensor,
    auxiliary_loss: torch.Tensor | None,
    action_parameters: Iterable[torch.nn.Parameter],
    backward: Callable[..., None],
    auxiliary_scale: float,
) -> None:
    """Preserve native action gradients while adding auxiliary gradients to the video path."""
    if auxiliary_loss is None:
        backward(native_loss)
        return
    backward(native_loss, retain_graph=True)
    handles = [
        parameter.register_hook(_zero_auxiliary_gradient)
        for parameter in action_parameters
        if parameter.requires_grad
    ]
    if not handles:
        raise RuntimeError("FastWAM exposes no trainable action-only parameters")
    try:
        backward(auxiliary_loss * auxiliary_scale)
    finally:
        for handle in handles:
            handle.remove()


class AoEGuidedWan22Trainer(Wan22Trainer):
    """Bind scheduling state and isolate auxiliary gradients from the action branch."""

    # Inputs match Wan22Trainer; output is the official trainer plus isolated auxiliary backward.
    def __init__(self, model: AoEGuidedFastWAM, train_dataset: Any, val_dataset: Any = None, *, cfg: Any):
        super().__init__(model, train_dataset, val_dataset, cfg=cfg)
        unwrapped = self.accelerator.unwrap_model(self.model)
        if not isinstance(unwrapped, AoEGuidedFastWAM):
            raise TypeError(f"expected AoEGuidedFastWAM, got {type(unwrapped)}")
        unwrapped.bind_training_state(lambda: (self.global_step, self.accelerator.sync_gradients))
        action_parameters = list(unwrapped.action_expert.parameters())
        if unwrapped.proprio_encoder is not None:
            action_parameters.extend(unwrapped.proprio_encoder.parameters())
        native_backward = self.accelerator.backward
        auxiliary_scale = float(self.gradient_accumulation_steps * unwrapped.aoe_interval)

        # Input is the official native scalar; output performs native plus isolated auxiliary backward.
        def isolated_backward(loss: torch.Tensor) -> None:
            backward_with_isolated_action_auxiliary(
                loss,
                unwrapped.take_auxiliary_proxy(),
                action_parameters,
                native_backward,
                auxiliary_scale,
            )

        self.accelerator.backward = isolated_backward
