"""RGB pairs and per-arm canonical targets for teacher training and calibration."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms.functional import pil_to_tensor

from .canonical import sanitize_canonical_action


class CanonicalPairDataset(Dataset):
    def __init__(self, manifest: Path, split: str):
        self.root = Path(manifest).resolve().parent
        self.rows = []
        episode_splits = {}
        with Path(manifest).open(encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                row = json.loads(line)
                episode = (row["domain"], row["task"], str(row["episode_id"]))
                if episode_splits.setdefault(episode, row["split"]) != row["split"]:
                    raise ValueError(f"{manifest}:{line_no}: episode {episode} appears in multiple splits")
                if row["split"] == split:
                    self.rows.append(row)
        self.split = split
        self.epoch = 0
        if not self.rows:
            raise ValueError(f"no samples for split {split} in {manifest}")
        self.frame_pair_count = len(self.rows)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.rows)

    def _resolve(self, path: str) -> Path:
        """Prefer paths relative to the manifest, then support older working-directory paths."""
        candidate = self.root / path
        return candidate if candidate.is_file() else Path(path)

    def _load_image(self, path: str) -> torch.Tensor:
        with Image.open(self._resolve(path)) as image:
            tensor = pil_to_tensor(image.convert("RGB")).float() / 255.0
        return F.interpolate(tensor[None], (224, 224), mode="bilinear", align_corners=False)[0].contiguous()

    def _load_labels(self, row: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        shapes = {"canonical_action": (2, 12), "state": (18,), "arm_mask": (2,)}
        arrays = {key: row[key] for key in shapes if key in row}
        if len(arrays) != len(shapes):
            index = int(row["sidecar_index"])
            with np.load(self._resolve(row["sidecar_path"]), allow_pickle=False) as sidecar:
                for key in shapes.keys() - arrays.keys():
                    data = sidecar[key]
                    if not 0 <= index < len(data):
                        raise IndexError(f"sidecar_index {index} out of range for {key}")
                    arrays[key] = data[index]
        tensors = {key: torch.as_tensor(value, dtype=torch.float32) for key, value in arrays.items()}
        for key, shape in shapes.items():
            if tensors[key].shape != shape:
                raise ValueError(f"{key} must have shape {shape}, got {tuple(tensors[key].shape)}")
        mask = tensors["arm_mask"]
        if not ((mask == 0) | (mask == 1)).all():
            raise ValueError("arm_mask must contain only 0 or 1")
        action, mask = sanitize_canonical_action(tensors["canonical_action"], mask)
        if not mask.any():
            raise ValueError(f"episode {row['episode_id']} has a pair with no valid arms")
        state = tensors["state"].reshape(2, 9).masked_fill(~mask.bool()[:, None], 0)
        if not state.isfinite().all():
            raise ValueError(f"episode {row['episode_id']} contains non-finite state on an active arm")
        return action, state.flatten(), mask

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self._load_row(self.rows[index])

    def _load_row(self, row: dict[str, Any]) -> dict[str, Any]:
        action, state, mask = self._load_labels(row)
        return {
            "start_image": self._load_image(row["start_image"]),
            "future_image": self._load_image(row["future_image"]),
            "action": action,
            "state": state,
            "arm_mask": mask,
            "domain": row["domain"],
            "task": row["task"],
            "episode_id": row["episode_id"],
        }
