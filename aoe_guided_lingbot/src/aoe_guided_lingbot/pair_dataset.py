"""Canonical image-pair dataset used for AoE continuation and diagnostics."""

from __future__ import annotations

from bisect import bisect_right
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from aoe_idm.pair_dataset import CanonicalPairDataset as ImagePairDataset

from .canonical import sanitize_canonical_action


class CanonicalPairDataset(ImagePairDataset):
    def __init__(self, manifest: Path, split: str):
        super().__init__(manifest, split)
        self._cached_sidecar_path: str | None = None
        self._cached_sidecar: dict[str, Any] | None = None
        self.pair_counts = [self._pair_count(row) for row in self.rows]
        self.cumulative_pair_counts: list[int] = []
        pair_total = 0
        for pair_count in self.pair_counts:
            pair_total += pair_count
            self.cumulative_pair_counts.append(pair_total)
        self.frame_pair_count = pair_total

    # Input is an alignment row; output is the number of real anchor-to-future pairs.
    def _pair_count(self, row: dict[str, Any]) -> int:
        """Recover the native sidecar pair count without loading video tensors."""
        if row.get("profile") != "lingbot_native":
            return 1
        frame_stride = 1 if row["domain"] == "libero" else 4
        frame_count = len(range(int(row["start_frame"]), int(row["end_frame"]), frame_stride))
        return ((frame_count - 1) // 4) * 4

    # Input is none; output is the number of aligned image pairs.
    def __len__(self) -> int:
        """Return every aligned anchor-to-future pair exactly once per epoch."""
        return self.frame_pair_count

    # Input is a global pair index; output is its manifest row and future-frame offset.
    def _resolve_pair(self, index: int) -> tuple[dict[str, Any], int]:
        """Map a pair-weighted dataset index to its episode and exact future frame."""
        if index < 0:
            index += self.frame_pair_count
        if index < 0 or index >= self.frame_pair_count:
            raise IndexError(index)
        row_index = bisect_right(self.cumulative_pair_counts, index)
        previous = self.cumulative_pair_counts[row_index - 1] if row_index > 0 else 0
        return self.rows[row_index], index - previous

    # Input is float RGB [3,H,W]; output is contiguous RGB [3,224,224].
    def _resize_image(self, image: torch.Tensor) -> torch.Tensor:
        """Match the teacher's fixed DINO input resolution before collation."""
        return F.interpolate(image[None], (224, 224), mode="bilinear", align_corners=False)[0].contiguous()

    # Input is a native sidecar path; output is a worker-local cached tensor dictionary.
    def _load_native_sidecar(self, path: str) -> dict[str, Any]:
        """Reuse one episode sidecar while sequential validation traverses all of its future pairs."""
        if self._cached_sidecar_path != path:
            self._cached_sidecar = torch.load(self._resolve(path), map_location="cpu", weights_only=True)
            self._cached_sidecar_path = path
        if self._cached_sidecar is None:
            raise RuntimeError(f"failed to load sidecar: {path}")
        return self._cached_sidecar

    # Input is a sample index; output is one canonical teacher-training record.
    def __getitem__(self, index: int) -> dict[str, Any]:
        """Return images [3,H,W], action [2,12], state [18], and mask [2]."""
        row, pair_index = self._resolve_pair(index)
        if row.get("profile") == "lingbot_native":
            sidecar = self._load_native_sidecar(row["sidecar_path"])
            pair_count = int(sidecar["canonical_action"].shape[0])
            if pair_count != self._pair_count(row):
                raise ValueError(f"sidecar pair count does not match native frame policy: {row['sidecar_path']}")
            action, arm_mask = sanitize_canonical_action(
                sidecar["canonical_action"][pair_index].float().clone(),
                sidecar["arm_mask"][pair_index].float().clone(),
            )
            return {
                "start_image": self._resize_image(sidecar["start_image"].float() / 255.0),
                "future_image": self._resize_image(sidecar["future_image"][pair_index].float() / 255.0),
                "action": action,
                "state": sidecar["state"][pair_index].float().clone(),
                "arm_mask": arm_mask,
                "domain": row["domain"],
                "task": row["task"],
                "episode_id": row["episode_id"],
            }
        return self._load_row(row)
