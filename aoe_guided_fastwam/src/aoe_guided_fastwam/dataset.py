"""FastWAM-native dataset with read-only AoE supervision sidecars."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torchvision
from fastwam.datasets.lerobot.base_lerobot_dataset import BaseLerobotDataset
from fastwam.datasets.lerobot.robot_video_dataset import RobotVideoDataset

from .canonical import CameraCalibration, canonicalize_anchor_sequence, sanitize_canonical_action

NATIVE_SAMPLE_KEYS = (
    "video",
    "action",
    "proprio",
    "prompt",
    "image_is_pad",
    "action_is_pad",
    "proprio_is_pad",
    "context",
    "context_mask",
)

_ORIGINAL_VIDEO_READER = torchvision.io.VideoReader
_VIDEO_READER_CONFIGURED = False


# Inputs are native VideoReader arguments; output is a reader with bounded codec threads.
def _single_thread_video_reader(*args: Any, **kwargs: Any) -> Any:
    reader = _ORIGINAL_VIDEO_READER(*args, **kwargs)
    for stream in reader.container.streams.video:
        stream.thread_count = 1
        stream.thread_type = "NONE"
    return reader


# Input is none; output installs process-local bounded video decoding exactly once.
def _configure_video_decode_runtime() -> None:
    global _VIDEO_READER_CONFIGURED
    if _VIDEO_READER_CONFIGURED:
        return
    torch.set_num_threads(1)
    torchvision.io.VideoReader = _single_thread_video_reader
    _VIDEO_READER_CONFIGURED = True


# Input is an official training sample; output contains only fields consumed by FastWAM itself.
def native_sample_view(sample: dict[str, Any]) -> dict[str, Any]:
    """Keep AoE labels outside the official model input and target contract."""
    return {key: sample[key] for key in NATIVE_SAMPLE_KEYS if key in sample}


# Inputs are a repository path and benchmark; output is a stable geometry-index key.
def repository_key(path: str | Path, benchmark: str) -> str:
    """Normalize only naming suffixes while preserving benchmark semantics."""
    name = Path(path).name
    if benchmark == "libero":
        return name.split("_no_noops", maxsplit=1)[0]
    if benchmark == "robotwin":
        return name
    raise ValueError(f"unsupported benchmark: {benchmark}")


# Inputs are benchmark and geometry domain ids; output is the teacher calibration domain id.
def confidence_domain(benchmark: str, geometry_domain: str) -> str:
    """Map LIBERO suites to the shared calibration cell without changing native data."""
    if benchmark == "libero":
        return "libero"
    if benchmark == "robotwin":
        return geometry_domain
    raise ValueError(f"unsupported benchmark: {benchmark}")


class IndexedBaseLerobotDataset(BaseLerobotDataset):
    """Base dataset that exposes the actual index selected by native retry logic."""

    def __getitem__(self, idx: int) -> dict[str, Any]:
        # Input is a global frame index; output is the unchanged native sample.
        _configure_video_decode_runtime()
        sample = super().__getitem__(idx)
        self.last_resolved_index = int(sample["idx"])
        return sample


class AoEGuidedRobotVideoDataset(RobotVideoDataset):
    """Add canonical labels without changing FastWAM video, action, or proprio tensors."""

    base_dataset_cls = IndexedBaseLerobotDataset

    def __init__(
        self,
        *args: Any,
        benchmark: str,
        geometry_index: str,
        **kwargs: Any,
    ) -> None:
        if benchmark not in ("libero", "robotwin"):
            raise ValueError(f"unsupported benchmark: {benchmark}")
        self.benchmark = benchmark
        with Path(geometry_index).open(encoding="utf-8") as handle:
            rows = [json.loads(line) for line in handle if line.strip()]
        self.geometry = {
            (repository_key(row["repo_root"], benchmark), int(row["episode_index"])): row
            for row in rows
        }
        super().__init__(*args, **kwargs)
        if self.skip_padding_as_possible:
            raise ValueError("AoE alignment requires FastWAM's official skip_padding_as_possible=false setting")
        action_dim = int(self.lerobot_dataset.processor.action_output_dim)
        expected_action_dim = 7 if benchmark == "libero" else 14
        if action_dim != expected_action_dim:
            raise ValueError(
                f"native {benchmark} FastWAM action must remain {expected_action_dim}D, got {action_dim}D"
            )

    # Input is a global native index; output identifies repository, episode, and anchor frame.
    def _resolve_source(self, index: int) -> tuple[str, int, int]:
        """Resolve metadata without decoding images a second time."""
        offset = 0
        for dataset in self.lerobot_dataset.multi_dataset._datasets:
            if index < offset + dataset.num_frames:
                local_index = index - offset
                row = dataset.hf_dataset[local_index]
                return str(dataset.root), int(row["episode_index"]), int(row["frame_index"])
            offset += dataset.num_frames
        raise IndexError(f"index {index} is outside {offset} native frames")

    # Input is one trajectory sidecar and video-frame ids; output is canonical supervision.
    def _canonical_window(
        self,
        sidecar_path: str,
        frame_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Use the native input frame as anchor for all native future video frames."""
        with np.load(sidecar_path) as raw:
            maximum = int(raw["position"].shape[0]) - 1
            selected = frame_ids.clamp(max=maximum).numpy()
            calibration = CameraCalibration(
                intrinsic=torch.from_numpy(raw["intrinsic"]).float(),
                world_to_camera=torch.from_numpy(raw["world_to_camera"]).float(),
                image_height=int(raw["image_height"]),
                image_width=int(raw["image_width"]),
            )
            action, state, arm_mask = canonicalize_anchor_sequence(
                torch.from_numpy(raw["position"][selected]).float(),
                torch.from_numpy(raw["rotation"][selected]).float(),
                torch.from_numpy(raw["grip"][selected]).float(),
                calibration,
                torch.from_numpy(raw["arm_mask"][selected]).float(),
            )
        action, arm_mask = sanitize_canonical_action(action, arm_mask)
        return action, state, arm_mask

    # Input is normalized native canvas [3,T,H,W]; output is AoE's external camera [T,3,H,W].
    def _external_video(self, video: torch.Tensor) -> torch.Tensor:
        """Select the official external camera region before converting to [0,1]."""
        frames = video.permute(1, 0, 2, 3)
        if self.benchmark == "libero":
            frames = frames[..., : frames.shape[-1] // 2]
        else:
            frames = frames[..., :256, :]
        return ((frames + 1.0) * 0.5).clamp(0.0, 1.0)

    # Input is a native sample index; output is native fields plus aoe_* labels.
    def _get(self, idx: int) -> dict[str, Any]:
        """Attach sidecars after the official FastWAM preprocessing has finished."""
        data = super()._get(idx)
        resolved_index = int(self.lerobot_dataset.last_resolved_index)
        repo, episode_index, anchor_frame = self._resolve_source(resolved_index)
        key = (repository_key(repo, self.benchmark), episode_index)
        if key not in self.geometry:
            raise KeyError(f"missing geometry sidecar for {key}")
        video = self._external_video(data["video"])
        frame_ids = anchor_frame + torch.arange(video.shape[0], dtype=torch.long) * self.action_video_freq_ratio
        action, state, arm_mask = self._canonical_window(self.geometry[key]["pose_sidecar_path"], frame_ids)
        future_mask = ~data["image_is_pad"][1:].bool()
        if not bool(future_mask.any()):
            future_mask[0] = True
        data.update(
            {
                "aoe_start_image": video[0],
                "aoe_future_image_gt": video[1:],
                "aoe_action": action,
                "aoe_state": state,
                "aoe_arm_mask": arm_mask,
                "aoe_future_mask": future_mask,
                "aoe_domain": confidence_domain(self.benchmark, self.geometry[key]["domain"]),
                "aoe_benchmark": self.benchmark,
            }
        )
        return data

    # Input is a native sample index; output is the unmodified official FastWAM sample.
    def get_native_sample(self, idx: int) -> dict[str, Any]:
        """Expose the delegated path for parity validation only."""
        return super()._get(idx)
