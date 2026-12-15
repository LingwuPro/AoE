"""Fail fast when the shared environment lacks LingBot training APIs."""

from __future__ import annotations

import json
from importlib.metadata import version

import torch
from diffusers import AutoencoderKLWan
from torch.distributed.checkpoint.state_dict import get_model_state_dict
from transformers import AutoModel
from websockets.asyncio.server import serve


# Input is the active Python environment; output is a validated dependency capability report.
def main() -> None:
    """Import every API required later by training, checkpointing, and evaluation."""
    required = (AutoencoderKLWan, AutoModel, get_model_state_dict, serve)
    if any(value is None for value in required):
        raise RuntimeError("LingBot runtime API validation failed")
    payload = {
        "python_runtime": "ok",
        "torch": torch.__version__,
        "diffusers": version("diffusers"),
        "transformers": version("transformers"),
        "websockets": version("websockets"),
        "cuda_devices": torch.cuda.device_count(),
    }
    print(json.dumps(payload), flush=True)


if __name__ == "__main__":
    main()
