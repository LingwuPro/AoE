"""Use native COSMOS windows or ordinary AoE image pairs for the teacher."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from aoe_idm.pair_dataset import CanonicalPairDataset as ImagePairDataset

from .alignment import COSMOS_PROFILE, cosmos_windows
from .canonical import CameraCalibration, canonicalize_anchor_sequence


class CanonicalPairDataset(ImagePairDataset):
    def __init__(self, manifest: Path, split: str):
        super().__init__(manifest, split)
        self.samples = []
        for row in self.rows:
            if row.get("profile") == COSMOS_PROFILE.name:
                for start, length in cosmos_windows(int(row["length"])):
                    self.samples.append((row, start, length))
            else:
                self.samples.append((row, 0, 2))
        self.frame_pair_count = sum(length - 1 for _, _, length in self.samples)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row, start, length = self.samples[index]
        if row.get("profile") != COSMOS_PROFILE.name:
            return self._load_row(row)

        from decord import VideoReader, cpu

        # Traverse one real future frame per window per epoch. Validation is fixed.
        epoch = self.epoch if self.split == "train" else 0
        end = start + (epoch + index) % (length - 1) + 1
        reader = VideoReader(str(self._resolve(row["video_path"])), ctx=cpu(0), num_threads=2)
        frames = torch.from_numpy(reader.get_batch([start, end]).asnumpy())
        images = frames.permute(0, 3, 1, 2).float() / 255.0
        images = F.interpolate(images, (224, 224), mode="bilinear", align_corners=False).contiguous()
        with np.load(self._resolve(row["sidecar_path"]), allow_pickle=False) as sidecar:
            calibration = CameraCalibration(
                intrinsic=torch.from_numpy(sidecar["intrinsic"]).float(),
                world_to_camera=torch.from_numpy(sidecar["world_to_camera"]).float(),
                image_height=int(sidecar.get("image_height", frames.shape[1])),
                image_width=int(sidecar.get("image_width", frames.shape[2])),
            )
            selection = [start, end]
            action, state, arm_mask = canonicalize_anchor_sequence(
                torch.from_numpy(sidecar["position"][selection]).float(),
                torch.from_numpy(sidecar["rotation"][selection]).float(),
                torch.from_numpy(sidecar["grip"][selection]).float(),
                calibration,
                torch.from_numpy(sidecar["frame_arm_mask"][selection]).float(),
            )
        return {
            "start_image": images[0],
            "future_image": images[1],
            "action": action[0],
            "state": state[0],
            "arm_mask": arm_mask[0],
            "domain": row["domain"],
            "task": row["task"],
            "episode_id": row["episode_id"],
        }
