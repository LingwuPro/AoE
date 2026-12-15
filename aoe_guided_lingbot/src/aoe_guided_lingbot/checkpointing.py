"""Small activation-checkpointing helpers for the frozen video decoder."""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch.utils.checkpoint import checkpoint


# Inputs are a tensor function/input and enable flag; output is the function result with optional recomputation.
def checkpointed_tensor_call(
    function: Callable[[torch.Tensor], torch.Tensor],
    value: torch.Tensor,
    enabled: bool,
) -> torch.Tensor:
    """Checkpoint a differentiable tensor function only while autograd is enabled."""
    if enabled and torch.is_grad_enabled():
        return checkpoint(function, value, use_reentrant=False)
    return function(value)
