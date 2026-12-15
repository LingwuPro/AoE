"""Create FastWAM's official ActionDiT initialization without loading unused components."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from fastwam.models.wan22.action_dit import ActionDiT
from fastwam.models.wan22.helpers.loader import _load_registered_model, _resolve_configs
from omegaconf import OmegaConf


# Input is a config value; output reports whether it is an unresolved interpolation.
def is_unresolved(value: Any) -> bool:
    """Identify unresolved OmegaConf interpolation strings."""
    return isinstance(value, str) and "${" in value and "}" in value


# Inputs are an action value and video config; output resolves supported video references.
def resolve_from_video(value: Any, video_config: dict[str, Any]) -> Any:
    """Resolve the exact ActionDiT-to-video interpolation used by FastWAM."""
    if not is_unresolved(value):
        return value
    text = str(value).strip()
    if not (text.startswith("${video_dit_config.") and text.endswith("}")):
        return value
    key = text[len("${video_dit_config.") : -1]
    if key not in video_config:
        return value
    resolved = video_config[key]
    return value if is_unresolved(resolved) else resolved


# Inputs are a tensor [...,N] and target N; output is linearly resized [...,target].
def interpolate_last_dim(tensor: torch.Tensor, new_size: int) -> torch.Tensor:
    """Apply FastWAM's align-corners linear interpolation along the last axis."""
    if tensor.shape[-1] == new_size:
        return tensor
    flat = tensor.reshape(-1, 1, tensor.shape[-1]).to(torch.float32)
    resized = F.interpolate(flat, size=new_size, mode="linear", align_corners=True)
    return resized.reshape(*tensor.shape[:-1], new_size)


# Inputs are a tensor and target shape; output is sequentially resized to that shape.
def resize_tensor_to_shape(source: torch.Tensor, target_shape: tuple[int, ...]) -> torch.Tensor:
    """Mirror the official sequential one-dimensional interpolation procedure."""
    if tuple(source.shape) == target_shape:
        return source
    output = source.to(torch.float32)
    while output.ndim < len(target_shape):
        output = output.unsqueeze(0)
    while output.ndim > len(target_shape):
        if output.shape[0] != 1:
            raise ValueError(f"cannot resize rank {tuple(source.shape)} to {target_shape}")
        output = output.squeeze(0)
    for dim, new_size in enumerate(target_shape):
        if output.shape[dim] == new_size:
            continue
        permutation = [index for index in range(output.ndim) if index != dim] + [dim]
        inverse = [0] * output.ndim
        for index, original_dim in enumerate(permutation):
            inverse[original_dim] = index
        output = interpolate_last_dim(output.permute(*permutation).contiguous(), new_size)
        output = output.permute(*inverse).contiguous()
    if tuple(output.shape) != target_shape:
        raise ValueError(f"resize produced {tuple(output.shape)}, expected {target_shape}")
    return output.to(dtype=source.dtype)


# Input is an official model YAML; output is resolved video, action, and root configs.
def load_model_config(path: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Load only fields required for official ActionDiT initialization."""
    config = OmegaConf.load(path)
    for key in ("video_dit_config", "action_dit_config"):
        if key not in config:
            raise ValueError(f"missing {key} in {path}")
    video_config = OmegaConf.to_container(config.video_dit_config, resolve=False)
    action_config = OmegaConf.to_container(config.action_dit_config, resolve=False)
    root_config = OmegaConf.to_container(config, resolve=False)
    if not isinstance(video_config, dict) or not isinstance(action_config, dict) or not isinstance(root_config, dict):
        raise TypeError("model configuration must resolve to dictionaries")
    if is_unresolved(video_config["action_dim"]):
        video_config["action_dim"] = 7
    if is_unresolved(action_config["action_dim"]):
        action_config["action_dim"] = 7
    for key in ("num_heads", "attn_head_dim", "num_layers", "text_dim", "freq_dim"):
        action_config[key] = resolve_from_video(action_config[key], video_config)
    return video_config, action_config, root_config


# Input is a config value; output is its validated integer representation.
def required_int(config: dict[str, Any], key: str) -> int:
    """Reject unresolved interpolations before constructing ActionDiT."""
    value = config[key]
    if isinstance(value, str) and "${" in value:
        raise ValueError(f"unresolved config value: {key}={value}")
    return int(value)


# Input is an official model config; output is the official ActionDiT backbone payload.
def main() -> None:
    """Load only Wan2.2 DiT and apply the official interpolation procedure."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    video_config, action_config, root_config = load_model_config(args.model_config)
    for key in ("hidden_dim", "action_dim", "ffn_dim", "num_layers", "num_heads", "attn_head_dim", "text_dim", "freq_dim"):
        action_config[key] = required_int(action_config, key)
    action_config["eps"] = float(action_config["eps"])
    dit_model_config, _, _, _ = _resolve_configs(
        model_id=str(root_config["model_id"]),
        tokenizer_model_id=str(root_config["tokenizer_model_id"]),
        redirect_common_files=bool(root_config["redirect_common_files"]),
    )
    dit_model_config.download_if_necessary()
    video_expert = _load_registered_model(
        dit_model_config.path,
        "wan_video_dit",
        torch_dtype=torch.bfloat16,
        device=args.device,
        model_kwargs_override=video_config,
    )
    action_expert = ActionDiT(**action_config).to(device=args.device, dtype=torch.bfloat16)
    if action_expert.num_heads != video_expert.num_heads:
        raise ValueError("ActionDiT num_heads must match the video expert")
    if action_expert.attn_head_dim != video_expert.attn_head_dim:
        raise ValueError("ActionDiT attn_head_dim must match the video expert")
    if len(action_expert.blocks) != len(video_expert.blocks):
        raise ValueError("ActionDiT layer count must match the video expert")
    action_state = action_expert.state_dict()
    video_state = video_expert.state_dict()
    backbone_keys = ActionDiT.backbone_key_set(action_state.keys())
    backbone_state: dict[str, torch.Tensor] = {}
    copied = 0
    interpolated = 0
    for key in sorted(backbone_keys):
        if key not in video_state:
            raise KeyError(f"video expert is missing ActionDiT backbone key: {key}")
        source = video_state[key]
        target = action_state[key]
        if source.shape == target.shape:
            value = source
            copied += 1
        else:
            value = resize_tensor_to_shape(source, tuple(target.shape))
            if source.ndim >= 2 and source.shape[-1] != target.shape[-1]:
                value = value.float() * (float(source.shape[-1]) / float(target.shape[-1])) ** 0.5
            interpolated += 1
        backbone_state[key] = value.detach().to(dtype=target.dtype, device="cpu").contiguous()
    payload = {
        "policy": {
            "skip_prefixes": list(ActionDiT.ACTION_BACKBONE_SKIP_PREFIXES),
            "alpha_scaling": True,
            "interpolation": "sequential_1d_linear_align_corners_true",
        },
        "backbone_state_dict": backbone_state,
        "meta": {
            "hidden_dim": int(action_config["hidden_dim"]),
            "ffn_dim": int(action_config["ffn_dim"]),
            "num_layers": int(action_config["num_layers"]),
            "num_heads": int(action_config["num_heads"]),
            "attn_head_dim": int(action_config["attn_head_dim"]),
            "text_dim": int(action_config["text_dim"]),
            "freq_dim": int(action_config["freq_dim"]),
            "eps": float(action_config["eps"]),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.output)
    print({"output": str(args.output), "copied": copied, "interpolated": interpolated})


if __name__ == "__main__":
    main()
