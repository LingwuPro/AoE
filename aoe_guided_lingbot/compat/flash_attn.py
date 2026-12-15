"""Portable FlashAttention API fallback used when the optional extension is absent."""

from __future__ import annotations

import torch
import torch.nn.functional as F


# Inputs are q/k/v [B,S,H,D]; output is attention [B,S,H,D].
def flash_attn_func(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    dropout_p: float = 0.0,
    softmax_scale: float | None = None,
    causal: bool = False,
    **unused: object,
) -> torch.Tensor:
    """Match the extension API with PyTorch scaled dot-product attention."""
    del unused
    output = F.scaled_dot_product_attention(
        query.transpose(1, 2),
        key.transpose(1, 2),
        value.transpose(1, 2),
        dropout_p=dropout_p,
        is_causal=causal,
        scale=softmax_scale,
    )
    return output.transpose(1, 2)
