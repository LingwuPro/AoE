"""Prepare new Cosmos videos/text metadata/canonical AoE sidecars from trajectory geometry."""

from __future__ import annotations

import argparse
import json
import re
import tempfile
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import torch

from aoe_guided_cosmos.alignment import COSMOS_PROFILE, resampled_frame_ids
from aoe_guided_cosmos.canonical import CameraCalibration, canonicalize_pose_pair


# Input is an arbitrary episode id; output is a filesystem-safe stem.
def safe_stem(value: str) -> str:
    """Normalize an episode identifier without deriving a content fingerprint."""
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_")


# Inputs are an mp4, selected source ids [T'], target FPS; output is a resampled mp4.
def write_resampled_video(source: Path, output: Path, frame_ids: np.ndarray, target_fps: int) -> None:
    """Encode exactly the RGB frames whose timestamps also index the action sidecar."""
    if output.is_file():
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        prefix=f".{output.stem}.", suffix=".partial.mp4", dir=output.parent, delete=False
    ) as handle:
        staging = Path(handle.name)
    completed = False
    try:
        with av.open(str(source)) as input_container, av.open(str(staging), mode="w") as output_container:
            source_stream = input_container.streams.video[0]
            output_stream = output_container.add_stream("libx264", rate=target_fps)
            output_stream.width = source_stream.width
            output_stream.height = source_stream.height
            output_stream.pix_fmt = "yuv420p"
            selected = iter(frame_ids.tolist())
            wanted = next(selected, None)
            output_index = 0
            for frame_index, frame in enumerate(input_container.decode(source_stream)):
                if wanted is None:
                    break
                if frame_index < wanted:
                    continue
                if frame_index > wanted:
                    raise ValueError(f"decoder skipped selected frame {wanted}: {source}")
                rgb = frame.to_ndarray(format="rgb24")
                while wanted == frame_index:
                    output_frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
                    output_frame.pts = output_index
                    output_frame.time_base = Fraction(1, target_fps)
                    for packet in output_stream.encode(output_frame):
                        output_container.mux(packet)
                    output_index += 1
                    wanted = next(selected, None)
            for packet in output_stream.encode():
                output_container.mux(packet)
        completed = True
    finally:
        if not completed:
            staging.unlink(missing_ok=True)
    if wanted is not None:
        staging.unlink(missing_ok=True)
        raise ValueError(f"source video ended before selected frame {wanted}: {source}")
    if output.is_file():
        staging.unlink()
    else:
        staging.replace(output)


# Inputs are a trajectory geometry NPZ and selected source ids [T']; output is the exact AoE sidecar arrays.
def canonicalize_sidecar(path: Path, frame_ids: np.ndarray) -> dict[str, np.ndarray]:
    """Project dual-arm absolute poses using explicit camera matrices."""
    raw = np.load(path)
    position = torch.from_numpy(raw["position"][frame_ids]).float()
    rotation = torch.from_numpy(raw["rotation"][frame_ids]).float()
    grip = torch.from_numpy(raw["grip"][frame_ids]).float()
    arm_mask = torch.from_numpy(raw["arm_mask"][frame_ids]).float()
    intrinsic = torch.from_numpy(raw["intrinsic"]).float()
    world_to_camera = torch.from_numpy(raw["world_to_camera"]).float()
    if intrinsic.shape != (3, 3) or world_to_camera.shape != (4, 4):
        raise ValueError("camera matrices must be static [3,3] and [4,4] within an episode")
    if position.ndim != 3 or position.shape[1:] != (2, 3):
        raise ValueError("position must be [T,2,3]")
    calibration = CameraCalibration(
        intrinsic=intrinsic,
        world_to_camera=world_to_camera,
        image_height=int(raw["image_height"]),
        image_width=int(raw["image_width"]),
    )
    action, state, mask = canonicalize_pose_pair(
        position[:-1],
        position[1:],
        rotation[:-1],
        rotation[1:],
        grip[1:],
        calibration,
        arm_mask[:-1] * arm_mask[1:],
    )
    return {
        "canonical_action": action.numpy(),
        "state": state.numpy(),
        "arm_mask": mask.numpy(),
        "position": position.numpy(),
        "rotation": rotation.numpy(),
        "grip": grip.numpy(),
        "frame_arm_mask": arm_mask.numpy(),
        "image_height": np.int64(calibration.image_height),
        "image_width": np.int64(calibration.image_width),
        "intrinsic": intrinsic.numpy(),
        "world_to_camera": world_to_camera.numpy(),
    }


# Input is CLI trajectory index/output root; output is a fresh official Cosmos dataset layout.
def main() -> None:
    """Create only new-project artifacts and leave source datasets untouched."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--trajectory-index", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    if args.limit < 0:
        raise ValueError("limit must be non-negative")
    videos = args.output_root / "videos"
    metas = args.output_root / "metas"
    sidecars = args.output_root / "sidecars"
    t5_dir = args.output_root / "t5_xxl"
    for directory in (videos, metas, sidecars, t5_dir):
        directory.mkdir(parents=True, exist_ok=True)
    with args.trajectory_index.open(encoding="utf-8") as handle:
        source_rows = []
        for line in handle:
            if not line.strip():
                continue
            source_rows.append(json.loads(line))
            if args.limit and len(source_rows) == args.limit:
                break
    output_rows = []
    for row in source_rows:
        stem = safe_stem(f"{row['domain']}__{row['episode_id']}")
        frame_ids = resampled_frame_ids(int(row["length"]), float(row["fps"]), COSMOS_PROFILE.fps)
        video_target = videos / f"{stem}.mp4"
        write_resampled_video(Path(row["video_path"]), video_target, frame_ids, COSMOS_PROFILE.fps)
        meta_target = metas / f"{stem}.txt"
        instruction = str(row["instruction"] if "instruction" in row else row["task"])
        meta_target.write_text(instruction, encoding="utf-8")
        sidecar_target = sidecars / f"{stem}.npz"
        np.savez_compressed(
            sidecar_target,
            **canonicalize_sidecar(Path(row["pose_sidecar_path"]), frame_ids),
            source_frame_ids=frame_ids,
        )
        output_rows.append(
            {
                "episode_id": str(row["episode_id"]),
                "domain": str(row["domain"]),
                "task": instruction,
                "task_id": str(row["task_id"] if "task_id" in row else row["task"]),
                "length": len(frame_ids),
                "fps": float(COSMOS_PROFILE.fps),
                "source_fps": float(row["fps"]),
                "video_path": str(video_target.resolve()),
                "t5_embedding_path": str((t5_dir / f"{stem}.pickle").resolve()),
                "sidecar_path": str(sidecar_target.resolve()),
            }
        )
    index_path = args.output_root / "episode_index.jsonl"
    with index_path.open("w", encoding="utf-8") as handle:
        for row in output_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({"episodes": len(output_rows), "index": str(index_path)}))


if __name__ == "__main__":
    main()
