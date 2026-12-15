"""LingBot-native latent dataset wrapper with exact AoE pair sidecars."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from wan_va.dataset import MultiLatentLeRobotDataset

from .canonical import CameraCalibration, canonicalize_anchor_sequence, sanitize_canonical_action


# Inputs are a repository path and benchmark; output is a source/output-stable repository key.
def repository_key(repo_id: str, benchmark: str) -> str:
    """Match fresh output repositories to their original geometry repositories."""
    path = Path(repo_id)
    if benchmark == "robotwin":
        return "/".join(path.parts[-2:])
    if benchmark == "libero":
        return path.name
    raise ValueError(f"unsupported benchmark: {benchmark}")


class AlignedLingBotDataset(Dataset):
    def __init__(self, config: Any, alignment_manifest: str, seed: int = 0):
        with Path(alignment_manifest).open(encoding="utf-8") as handle:
            rows = [json.loads(line) for line in handle if line.strip()]
        self.rows = {
            (row["repo_id"], int(row["episode_index"]), int(row["start_frame"]), int(row["end_frame"])): row
            for row in rows
        }
        self.base = MultiLatentLeRobotDataset(config=config, num_init_worker=config.aoe_dataset_init_workers)
        with Path(config.aoe_trajectory_index).open(encoding="utf-8") as handle:
            geometry_rows = [json.loads(line) for line in handle if line.strip()]
        self.geometry = {
            (repository_key(row["repo_root"], config.aoe_benchmark), int(row["episode_index"])): row["pose_sidecar_path"]
            for row in geometry_rows
        }
        self.frame_stride = int(config.action_per_frame) // 4
        self.benchmark = str(config.aoe_benchmark)
        if self.frame_stride <= 0:
            raise ValueError(f"invalid LingBot frame stride: {self.frame_stride}")
        for dataset in self.base._datasets:
            self._validate_native_schema(dataset)
            repo_id = str(Path(dataset.repo_id).resolve())
            for metadata in dataset.new_metas:
                key = (
                    repo_id,
                    int(metadata["episode_index"]),
                    int(metadata["start_frame"]),
                    int(metadata["end_frame"]),
                )
                if key not in self.rows:
                    raise KeyError(f"missing AoE alignment row for {key}")
                geometry_key = (repository_key(repo_id, config.aoe_benchmark), int(metadata["episode_index"]))
                if geometry_key not in self.geometry:
                    raise KeyError(f"missing trajectory geometry for {geometry_key}")
        self.seed = seed

    # Input is one native repository; output is an exception when action semantics are not official LingBot.
    def _validate_native_schema(self, dataset: Any) -> None:
        """Reject canonical/FK sidecars masquerading as native RoboTwin training actions."""
        if self.benchmark != "robotwin":
            return
        features = dataset.meta.info["features"]
        action_shape = list(features["action"]["shape"])
        state_shape = list(features["observation.state"]["shape"])
        if action_shape != [16] or state_shape != [16]:
            raise ValueError(
                "RoboTwin LingBot training requires the official EEF dataset with 16D state and 16D action; "
                f"got state={state_shape}, action={action_shape} from {dataset.repo_id}"
            )

    # Input is none; output is the native LingBot sample count.
    def __len__(self) -> int:
        """Return exactly the official LingBot action-window count."""
        return len(self.base)

    # Input is a global item index; output is its relative video/auxiliary compute cost.
    def estimate_sample_cost(self, index: int) -> float:
        """Estimate native temporal cost without changing its action window."""
        _, _, metadata = self._resolve_base(index)
        return float(int(metadata["end_frame"]) - int(metadata["start_frame"]))

    def latent_length(self, index: int) -> int:
        """Infer the number of latents from the native frame grid before loading the video."""
        _, _, metadata = self._resolve_base(index)
        raw = int(metadata["end_frame"]) - int(metadata["start_frame"])
        return (raw - 1) // (4 * self.frame_stride) + 1

    # Input is a native base index; output is base dataset/local metadata.
    def _resolve_base(self, index: int) -> tuple[Any, int, dict[str, Any]]:
        """Resolve LingBot's concatenated native dataset index."""
        dataset_id = self.base.item_id_to_dataset_id[index]
        dataset = self.base._datasets[dataset_id]
        local_index = index - self.base.acc_dset_num[dataset_id]
        metadata = dataset.new_metas[local_index % len(dataset.new_metas)]
        return dataset, local_index, metadata

    # Inputs are geometry and selected raw frames; output is anchor-relative canonical supervision.
    def _canonical_window(
        self,
        geometry_path: str,
        selected_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Re-anchor canonical labels at the first frame of each bounded window."""
        indices = selected_ids.numpy()
        with np.load(geometry_path) as raw:
            calibration = CameraCalibration(
                intrinsic=torch.from_numpy(raw["intrinsic"]).float(),
                world_to_camera=torch.from_numpy(raw["world_to_camera"]).float(),
                image_height=int(raw["image_height"]),
                image_width=int(raw["image_width"]),
            )
            return canonicalize_anchor_sequence(
                torch.from_numpy(raw["position"][indices]).float(),
                torch.from_numpy(raw["rotation"][indices]).float(),
                torch.from_numpy(raw["grip"][indices]).float(),
                calibration,
                torch.from_numpy(raw["arm_mask"][indices]).float(),
            )

    # Input is a sample index; output is the native batch plus all anchor-to-future AoE pairs.
    def __getitem__(self, index: int) -> dict[str, Any]:
        """Align the window input image with every decoded real future frame."""
        dataset, local_index, metadata = self._resolve_base(index)
        item = dataset[local_index]
        text_embedding = item["text_emb"]
        if text_embedding.ndim != 2 or text_embedding.shape[0] > 512:
            raise ValueError(f"invalid LingBot text embedding shape: {tuple(text_embedding.shape)}")
        item["text_emb"] = F.pad(text_embedding, (0, 0, 0, 512 - text_embedding.shape[0]))
        repo_id = str(Path(dataset.repo_id).resolve())
        key = (repo_id, int(metadata["episode_index"]), int(metadata["start_frame"]), int(metadata["end_frame"]))
        if key not in self.rows:
            raise KeyError(f"missing AoE alignment sidecar for {key}")
        row = self.rows[key]
        sidecar = torch.load(row["sidecar_path"], map_location="cpu", weights_only=True)
        latent_frames = int(item["latents"].shape[1])
        future_count = (latent_frames - 1) * 4
        if future_count <= 0:
            raise ValueError(f"AoE sidecar has no future frames for {key}")
        future_image = sidecar["future_image"][:future_count]
        start_image = sidecar["start_image"]
        raw_start = int(metadata["start_frame"])
        raw_end = raw_start + future_count * self.frame_stride
        selected_ids = torch.arange(raw_start, raw_end + 1, self.frame_stride)
        geometry_key = (repository_key(repo_id, self.benchmark), int(metadata["episode_index"]))
        action, state, arm_mask = self._canonical_window(self.geometry[geometry_key], selected_ids)
        aligned_lengths = {int(value.shape[0]) for value in (future_image, action, state, arm_mask)}
        if aligned_lengths != {future_count}:
            raise ValueError(f"AoE window arrays are not time-aligned for {key}: {aligned_lengths}")
        action, arm_mask = sanitize_canonical_action(
            action.float(),
            arm_mask.float(),
        )
        item.update(
            {
                "aoe_start_image": start_image.float() / 255.0,
                "aoe_future_image_gt": future_image.float() / 255.0,
                "aoe_action": action,
                "aoe_state": state.float(),
                "aoe_arm_mask": arm_mask,
                "aoe_future_count": future_count,
                "aoe_frame_stride": self.frame_stride,
                "aoe_domain": row["domain"],
                "aoe_task": row["task"],
                "aoe_split": row["split"],
            }
        )
        return item
