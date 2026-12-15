"""Measure frozen-AoE action error on generated windows using their first frame as the anchor."""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .canonical import CameraCalibration, canonicalize_anchor_sequence
from .metrics import action_metrics


def preprocess_frames(frames: np.ndarray, size: int = 224) -> torch.Tensor:
    """Convert uint8 RGB [N,H,W,3] to the teacher input convention."""
    tensor = torch.from_numpy(frames).permute(0, 3, 1, 2).float() / 255.0
    return F.interpolate(tensor, size=(size, size), mode="bilinear", align_corners=False)


def calibration_shape(row: dict) -> tuple[int, int]:
    """Recover source resolution even when an older manifest omitted the image dimensions."""
    if "image_height" in row and "image_width" in row:
        return int(row["image_height"]), int(row["image_width"])
    if row.get("condition_path") and Path(row["condition_path"]).is_file():
        with Image.open(row["condition_path"]) as image:
            return image.height, image.width
    from decord import VideoReader, cpu

    source = VideoReader(row["source_video_path"], ctx=cpu(0), num_threads=2)
    return source[int(row["clip_start"])].shape[:2]


def window_targets(row: dict, pair_count: int):
    """Use the source calibration resolution, independent of generated video size."""
    start = int(row["clip_start"])
    if start < 0 or pair_count < 1 or pair_count > int(row["max_pairs"]):
        raise ValueError("Invalid evaluation window or pair count")
    selected = slice(start, start + pair_count + 1)
    with np.load(row["sidecar_path"]) as sidecar:
        if "image_height" in sidecar and "image_width" in sidecar:
            height, width = int(sidecar["image_height"]), int(sidecar["image_width"])
        else:
            height, width = calibration_shape(row)
        calibration = CameraCalibration(
            intrinsic=torch.from_numpy(sidecar["intrinsic"]).float(),
            world_to_camera=torch.from_numpy(sidecar["world_to_camera"]).float(),
            image_height=height,
            image_width=width,
        )
        arrays = [
            torch.from_numpy(sidecar[key][selected]).float()
            for key in ("position", "rotation", "grip", "frame_arm_mask")
        ]
    if any(len(x) != pair_count + 1 for x in arrays):
        raise ValueError(f"Truncated pose sidecar for {row['sidecar_path']}")
    return canonicalize_anchor_sequence(*arrays[:3], calibration, arrays[3])


@torch.no_grad()
def main() -> None:
    """Compute per-task and micro metrics. Short generated windows are counted explicitly."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--teacher-checkpoint", type=Path, required=True)
    parser.add_argument("--teacher-manifest", type=Path, default=os.getenv("AOE_TEACHER_MANIFEST") or None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--action-steps", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if min(args.batch_size, args.action_steps) < 1:
        parser.error("--batch-size and --action-steps must be positive")
    with args.manifest.open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    if not rows:
        raise ValueError("No evaluation windows in the supplied manifest")
    from decord import VideoReader, cpu

    from .inference import sample_canonical_action
    from .teacher import FrozenAoETeacher, inference_dtype

    device = torch.device(args.device)
    dtype = inference_dtype(device)
    teacher = FrozenAoETeacher.from_files(
        args.teacher_checkpoint, args.teacher_manifest, device=device, dtype=dtype
    )
    groups = defaultdict(list)
    short_windows = 0
    for row_index, row in enumerate(rows):
        generated = VideoReader(row["generated_video_path"], ctx=cpu(0), num_threads=2)
        pair_count = min(int(row["max_pairs"]), len(generated) - 1)
        if pair_count <= 0:
            raise ValueError(f"No generated futures in {row['generated_video_path']}")
        short_windows += pair_count < int(row["max_pairs"])
        anchor = generated[0].asnumpy()
        targets, states, masks = window_targets(row, pair_count)
        first = preprocess_frames(anchor[None]).to(device=device, dtype=dtype)
        predictions = []
        for offset in range(0, pair_count, args.batch_size):
            stop = min(offset + args.batch_size, pair_count)
            frames = generated.get_batch(list(range(offset + 1, stop + 1))).asnumpy()
            prediction = sample_canonical_action(
                teacher,
                first.expand(stop - offset, -1, -1, -1),
                preprocess_frames(frames).to(device=device, dtype=dtype),
                states[offset:stop].to(device=device, dtype=dtype),
                steps=args.action_steps,
                seed=row_index,
            )
            predictions.append(prediction.cpu())
        del generated
        key = f"{row['domain']}::{row['task']}"
        groups[key].append((torch.cat(predictions), targets, masks))

    def summarize(windows):
        return action_metrics(*(torch.cat(items) for items in zip(*windows)))

    all_windows = [window for group in groups.values() for window in group]
    payload = {
        "episodes": len({(row["domain"], row["task"], row["episode_id"]) for row in rows}),
        "windows": len(rows),
        "short_windows": short_windows,
        "pairs": sum(len(window[0]) for window in all_windows),
        "tasks": {key: summarize(group) for key, group in sorted(groups.items())},
        "micro": summarize(all_windows),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(payload["micro"], indent=2))


if __name__ == "__main__":
    main()
