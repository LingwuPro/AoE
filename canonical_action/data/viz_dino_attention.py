"""Visualize DINOv3 CLS->patch attention on training samples.

This utility reads samples from ``AlignedEpisodeStream`` and overlays the selected
DINO backbone's last-layer CLS attention on the four model views:
``ext_start``, ``ext_end``, ``wrist_start``, ``wrist_end``.

It intentionally loads only the DINO backbone from a checkpoint, not the GR00T/DiT
action expert, so it can run in lighter environments and still show the visual
encoder that the VLA uses.
"""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

import numpy as np
import torch

from .video_dataset_fast import AlignedEpisodeStream


DEFAULT_DINO_PATH = os.environ.get("DINO_PATH")
VIEW_KEYS = ("ext_start", "ext_end", "wrist_start", "wrist_end")


def _torch_load(path: str):
    return torch.load(path, map_location="cpu", weights_only=True)


def _strip_prefix(sd: dict[str, torch.Tensor], prefix: str) -> dict[str, torch.Tensor]:
    return {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}


def _checkpoint_cfg_and_state(checkpoint: str | None) -> tuple[dict, dict | None]:
    if not checkpoint:
        return {}, None
    ck = _torch_load(checkpoint)
    cfg, state = dict(ck.get("cfg", {})), ck.get("model", ck)
    if any(key.startswith("vision.dinos.1.") for key in state):
        cfg.update(num_views=2, independent_dino=True)
    return cfg, state


def load_dino(cfg: dict, state: dict | None, dino_path: str, view_idx: int, device: str):
    """Load a DINOv3 backbone and, if provided, the matching checkpoint submodule."""
    from transformers import AutoModel

    if not dino_path:
        raise ValueError("Set --dino-path to a local DINOv3 ViT-L/16 directory or a model ID")
    try:
        model = AutoModel.from_pretrained(dino_path, attn_implementation="eager")
    except TypeError:
        model = AutoModel.from_pretrained(dino_path)

    if state is not None:
        independent = bool(cfg.get("independent_dino", False))
        prefix = f"vision.dinos.{view_idx}." if independent else "vision.dino."
        sub = _strip_prefix(state, prefix)
        if not sub:
            raise RuntimeError(f"checkpoint has no DINO weights under prefix {prefix!r}")
        missing, unexpected = model.load_state_dict(sub, strict=False)
        real_missing = [k for k in missing if not k.startswith("pooler.")]
        if real_missing or unexpected:
            print(
                f"[warn] partial DINO load: missing={real_missing[:8]} "
                f"unexpected={unexpected[:8]}",
                flush=True,
            )
        print(
            f"[dino] loaded {len(sub)} tensors from checkpoint prefix={prefix}",
            flush=True,
        )
    else:
        print(f"[dino] using pretrained backbone from {dino_path}", flush=True)

    model.to(device).eval()
    return model


def _prep_image(u8_hwc: torch.Tensor, device: str) -> torch.Tensor:
    x = u8_hwc.permute(2, 0, 1).unsqueeze(0).float().div(255.0).to(device)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    return (x - mean) / std


def dino_cls_attention(model, image_u8: torch.Tensor, device: str) -> np.ndarray:
    """Return a normalized HxW attention heatmap for one uint8 HWC image tensor."""
    with torch.no_grad():
        out = model(_prep_image(image_u8, device), output_attentions=True, return_dict=True)
    if out.attentions is None:
        raise RuntimeError(
            "DINO did not return attentions. Use a transformers backend/model that "
            "supports output_attentions=True, or eager attention."
        )

    attn = out.attentions[-1][0].float().cpu()          # (heads, tokens, tokens)
    cls_to_tokens = attn[:, 0].mean(0).numpy()          # (tokens,)
    n_register = int(getattr(model.config, "num_register_tokens", 4))
    prefix = 1 + n_register
    patch_attn = cls_to_tokens[prefix:]

    grid = int(math.sqrt(len(patch_attn)))
    if grid * grid != len(patch_attn):
        raise RuntimeError(f"cannot reshape {len(patch_attn)} patch tokens into a square grid")
    heat = patch_attn.reshape(grid, grid)
    heat = heat - heat.min()
    heat = heat / (heat.max() + 1e-12)
    return heat


def overlay_attention(image_u8: torch.Tensor, heat: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    import cv2

    img = image_u8.numpy()
    h, w = img.shape[:2]
    heat_rs = cv2.resize(heat, (w, h), interpolation=cv2.INTER_CUBIC)
    heat_u8 = np.uint8(np.clip(heat_rs, 0, 1) * 255)
    cmap = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)
    cmap = cv2.cvtColor(cmap, cv2.COLOR_BGR2RGB)
    return np.uint8(np.clip((1 - alpha) * img + alpha * cmap, 0, 255))


def add_label(img: np.ndarray, label: str) -> np.ndarray:
    import cv2

    out = img.copy()
    cv2.rectangle(out, (0, 0), (min(out.shape[1], 430), 24), (0, 0, 0), -1)
    cv2.putText(out, label, (7, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def save_png(path: Path, img: np.ndarray) -> None:
    import cv2

    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, nargs="+", help="training dataset root(s)")
    ap.add_argument("--tasks", nargs="*", default=None)
    ap.add_argument("--checkpoint", default=None, help="VLA checkpoint; optional")
    ap.add_argument("--dino-path", default=DEFAULT_DINO_PATH)
    ap.add_argument("--view-idx", type=int, default=-1,
                    help="which independent DINO to visualize; -1 = per-view auto")
    ap.add_argument("--norm-dir", default="canonical_action/out/norm")
    ap.add_argument("--index-cache", default="canonical_action/out/ep_index_cache")
    ap.add_argument("--action-space", default="base_delta_m",
                    choices=["base_delta_m", "camera_pixel_dz", "camera_pixel_absuv_dz",
                             "camera_pixel_absuv_dz_dual"])
    ap.add_argument("--unit-px", type=float, default=80.0)
    ap.add_argument("--z-scale-coef", type=float, default=1.0)
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--pairs-per-episode", type=int, default=200,
                    help="candidate temporal pairs per episode; <=0 enumerates all pairs")
    ap.add_argument("--max-episodes", type=int, default=8)
    ap.add_argument("--num-samples", type=int, default=8)
    ap.add_argument("--samples-per-task", type=int, default=0,
                    help="if >0, collect this many samples for each resolved task")
    ap.add_argument("--out", default="canonical_action/out/dino_attention")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--alpha", type=float, default=0.45)
    ap.add_argument("--min-frame-gap", type=int, default=0,
                    help="reject pairs whose source frame gap is smaller than this")
    ap.add_argument("--min-image-diff", type=float, default=0.0,
                    help="reject pairs below this mean absolute uint8 pixel difference")
    args = ap.parse_args()

    cfg, state = _checkpoint_cfg_and_state(args.checkpoint)
    # dual-arm absuv / any 2-view ckpt drops the wrist views -> only the 2 exterior
    # frames exist in both the model (num_views=2) and the dataset samples.
    n_views = int(cfg.get("num_views", 4))
    view_keys = VIEW_KEYS[:2] if n_views == 2 else VIEW_KEYS
    independent = bool(cfg.get("independent_dino", False))
    if independent and args.view_idx < 0:
        view_models = {
            k: load_dino(cfg, state, args.dino_path, i, args.device)
            for i, k in enumerate(view_keys)
        }
    else:
        shared_view_idx = max(args.view_idx, 0)
        dino = load_dino(cfg, state, args.dino_path, shared_view_idx, args.device)
        view_models = {k: dino for k in view_keys}
    ds = AlignedEpisodeStream(
        root=args.root,
        tasks=args.tasks,
        norm_dir=args.norm_dir,
        stride=args.stride,
        max_episodes_per_task=args.max_episodes,
        shuffle_buffer=1,
        index_cache=(args.index_cache or None),
        action_space=args.action_space,
        unit_px=args.unit_px,
        z_scale_coef=args.z_scale_coef,
        pairs_per_episode=args.pairs_per_episode,
    )
    out_dir = Path(args.out)

    task_names = getattr(ds, "_task_names", [])
    per_task_counts: dict[str, int] = {}
    total_written = 0
    for sample in ds:
        task_id = int(sample["task_id"])
        task_name = task_names[task_id] if task_id < len(task_names) else f"task_{task_id}"
        short_task = task_name.split("__", 1)[1] if "__" in task_name else task_name
        frame_start = int(sample["frame_start"]) if "frame_start" in sample else -1
        frame_end = int(sample["frame_end"]) if "frame_end" in sample else -1
        if frame_start >= 0 and frame_end >= 0:
            if frame_end - frame_start < args.min_frame_gap:
                continue
        if args.min_image_diff > 0:
            image_diff = torch.mean(torch.abs(
                sample["ext_start"].float() - sample["ext_end"].float()
            )).item()
            if image_diff < args.min_image_diff:
                continue
        if args.samples_per_task > 0:
            if per_task_counts.get(task_name, 0) >= args.samples_per_task:
                if len(per_task_counts) >= len(task_names) and all(
                    per_task_counts.get(t, 0) >= args.samples_per_task for t in task_names
                ):
                    break
                continue
            sample_idx = per_task_counts.get(task_name, 0)
            sample_dir = out_dir / short_task
        else:
            sample_idx = total_written
            sample_dir = out_dir
        panels = []
        for key in view_keys:
            heat = dino_cls_attention(view_models[key], sample[key], args.device)
            ov = overlay_attention(sample[key], heat, args.alpha)
            time_label = f"t={frame_start}->{frame_end}" if frame_start >= 0 else "t=?"
            panels.append(add_label(ov, f"{short_task} | {key} | {time_label}"))
            save_png(sample_dir / f"sample_{sample_idx:04d}_{key}.png", ov)
        if len(panels) >= 4:
            sheet = np.concatenate([np.concatenate(panels[:2], axis=1),
                                    np.concatenate(panels[2:], axis=1)], axis=0)
        else:                                   # 2-view (dual): single row
            sheet = np.concatenate(panels, axis=1)
        save_png(sample_dir / f"sample_{sample_idx:04d}_sheet.png", sheet)
        per_task_counts[task_name] = per_task_counts.get(task_name, 0) + 1
        total_written += 1
        print(f"[viz] wrote {short_task} sample {sample_idx + 1} -> {sample_dir}", flush=True)
        if args.samples_per_task <= 0 and total_written >= args.num_samples:
            break

    if total_written == 0:
        raise RuntimeError("no samples produced; check --root/--tasks/action-space/calibration")


if __name__ == "__main__":
    main()
