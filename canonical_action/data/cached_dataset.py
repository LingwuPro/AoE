"""Cached dataset that reads frames from a /dev/shm memmap (near-zero IO cost).

Pairs with build_cache.py. Each item indexes two frames out of the shared memmap
and returns the precomputed normalized label/state/scale/task_id. Because the
memmap lives in /dev/shm (RAM), random access is essentially free and scales to
many DataLoader workers without storage contention.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class CachedPairDataset(Dataset):
    def __init__(self, cache_dir: str):
        cache_dir = Path(cache_dir)
        meta = np.load(cache_dir / "meta.npz", allow_pickle=True)
        self.shape = tuple(int(x) for x in meta["shape"])
        self.start_idx = meta["start_idx"]
        self.end_idx = meta["end_idx"]
        self.action = meta["action"]          # (M,10) float32
        self.state = meta["state"]            # (M,9)
        self.scale = meta["scale"]            # (M,)
        self.task_id = meta["task_id"]        # (M,)
        self._task_names = [str(x) for x in meta["task_names"]]
        scale_map = meta["scale_map"]
        self.scale_dict = {n: float(scale_map[i]) for i, n in enumerate(self._task_names)}
        self._path = str(cache_dir / "frames.uint8")
        self._frames = None  # lazily mapped per worker

    @property
    def frames(self):
        if self._frames is None:
            self._frames = np.memmap(self._path, dtype=np.uint8, mode="r", shape=self.shape)
        return self._frames

    def __len__(self):
        return len(self.start_idx)

    def __getitem__(self, i):
        fr = self.frames
        s = fr[self.start_idx[i]]   # (H,W,3) uint8
        e = fr[self.end_idx[i]]
        rs = torch.from_numpy(np.ascontiguousarray(s)).float().permute(2, 0, 1) / 255.0
        re = torch.from_numpy(np.ascontiguousarray(e)).float().permute(2, 0, 1) / 255.0
        return {
            "rgb_start": rs,
            "rgb_end": re,
            "state": torch.from_numpy(self.state[i].copy()),
            "action": torch.from_numpy(self.action[i].copy()).unsqueeze(0),
            "scale": torch.tensor(float(self.scale[i]), dtype=torch.float32),
            "task_id": torch.tensor(int(self.task_id[i]), dtype=torch.long),
        }


def collate(batch):
    return {
        "rgb_start": torch.stack([b["rgb_start"] for b in batch]),
        "rgb_end": torch.stack([b["rgb_end"] for b in batch]),
        "state": torch.stack([b["state"] for b in batch]),
        "action": torch.stack([b["action"] for b in batch]),
        "scale": torch.stack([b["scale"] for b in batch]),
        "task_id": torch.stack([b["task_id"] for b in batch]),
    }
