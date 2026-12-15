"""RoboCOIN (start,end)->delta video dataset for training the DINOv3+GR00T VLA.

Each item:
    rgb_start, rgb_end : (3,H,W) float in [0,1]   (cam_high_rgb frames at t, t+stride)
    state              : (9,)  proprio at t = [rot6d(R_t)(6) | p_t(3)]
    action             : (1,10) dimensionless delta a_norm (spec §2.4/§4)

Per-task self-norm (spec §4.1): scale_s for a task is read from a prebuilt
norm json (canonical_action/out/norm/<embodiment>__<task>.json); if missing it is
computed on the fly from that task's poses. The dataset is STRICTLY READ-ONLY on
the dataset root (decodes video + parquet, never writes).

Single-arm: aloha-style dual-arm cartesian (12-d) -> we train on the LEFT arm by
default (arm index configurable); cam_high_rgb is the shared external view.
"""

from __future__ import annotations

import glob
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from ..core import geometry as geo
from ..core import normalize as nz
from . import lerobot_data as lr


CAM_HIGH = "observation.images.cam_high_rgb"


def _video_path(task: lr.TaskRef, ep_index: int, cam: str = CAM_HIGH) -> str | None:
    hits = glob.glob(str(task.path / "videos" / "chunk-*" / cam / f"episode_{ep_index:06d}.mp4"))
    return hits[0] if hits else None


class RoboCoinPairDataset(Dataset):
    def __init__(
        self,
        root: str,
        tasks: list[str] | None = None,
        norm_dir: str = "canonical_action/out/norm",
        arm: int = 0,
        stride: int = 5,
        max_episodes_per_task: int | None = 20,
        img_hw: tuple[int, int] = (224, 224),
        cam: str = CAM_HIGH,
    ):
        import decord
        decord.bridge.set_bridge("native")
        self.decord = decord
        self.arm = arm
        self.stride = stride
        self.img_hw = img_hw
        self.cam = cam
        self.norm_dir = Path(norm_dir)

        all_tasks = lr.find_tasks(root)
        if tasks:
            want = set(tasks)
            all_tasks = [t for t in all_tasks if f"{t.embodiment}/{t.task}" in want or t.task in want]
        self.tasks = all_tasks

        # build flat index of (task, episode_index, t0, t1) + per-task scale
        self.index: list[tuple[lr.TaskRef, int, int, int]] = []
        self.scale: dict[str, float] = {}
        for task in self.tasks:
            W = lr.cartesian_width(task)
            n_arms = max(1, W // 6)
            if self.arm >= n_arms:
                continue
            self.scale[task.name] = self._task_scale(task, max_episodes_per_task)
            files = lr.episode_parquets(task)
            if max_episodes_per_task:
                files = files[:max_episodes_per_task]
            for f in files:
                ep_index = int(os.path.basename(f).split("_")[-1].split(".")[0])
                if _video_path(task, ep_index, cam) is None:
                    continue
                import pandas as pd
                T = len(pd.read_parquet(f, columns=[lr.CARTESIAN_KEY]))
                for t in range(0, T - stride, stride):
                    self.index.append((task, ep_index, t, t + stride))

    # ---- per-task scale_s (prefer prebuilt json, else compute) ------------ #
    def _task_scale(self, task: lr.TaskRef, max_ep: int | None) -> float:
        jp = self.norm_dir / f"{task.name}.json"
        if jp.exists():
            return float(json.loads(jp.read_text())["scale_s"])
        chunks = []
        for frames in lr.iter_task_arm_trajectories(task, max_episodes=max_ep):
            from ..core.pipeline import trajectory_deltas
            d, _ = trajectory_deltas(frames, self.stride)
            if len(d):
                chunks.append(d)
        if not chunks:
            return 1.0
        return nz.source_scale(np.concatenate(chunks), q=0.5)

    def __len__(self):
        return len(self.index)

    def _load_frames(self, task, ep_index, t0, t1):
        path = _video_path(task, ep_index, self.cam)
        vr = self.decord.VideoReader(path, height=self.img_hw[0], width=self.img_hw[1])
        n = len(vr)
        t0c, t1c = min(t0, n - 1), min(t1, n - 1)
        batch = vr.get_batch([t0c, t1c]).asnumpy()  # (2,H,W,3) uint8
        imgs = torch.from_numpy(batch).float().permute(0, 3, 1, 2) / 255.0
        return imgs[0], imgs[1]

    def _poses(self, task, ep_index, t0, t1):
        import pandas as pd
        f = [p for p in lr.episode_parquets(task)
             if int(os.path.basename(p).split("_")[-1].split(".")[0]) == ep_index][0]
        df = pd.read_parquet(f, columns=[lr.CARTESIAN_KEY, lr.GRIPPER_KEY])
        cart = np.stack(df[lr.CARTESIAN_KEY].values).astype(np.float64)
        sl = slice(self.arm * 6, self.arm * 6 + 6)
        T0 = lr._decode_arm(cart[t0, sl])
        T1 = lr._decode_arm(cart[t1, sl])
        g1 = 0.0
        if lr.GRIPPER_KEY in df.columns:
            gp = np.stack(df[lr.GRIPPER_KEY].values).astype(np.float64)
            if gp.shape[1] > self.arm:
                g1 = float(gp[t1, self.arm])
        return T0, T1, g1

    def __getitem__(self, i):
        task, ep_index, t0, t1 = self.index[i]
        rgb_s, rgb_e = self._load_frames(task, ep_index, t0, t1)
        T0, T1, g1 = self._poses(task, ep_index, t0, t1)
        a = geo.abs_pair_to_delta(T0, T1, g1)
        a_norm = nz.self_normalize(a, self.scale[task.name])
        state = np.concatenate([geo.rot6d_encode(T0[:3, :3]), T0[:3, 3]])
        return {
            "rgb_start": rgb_s,
            "rgb_end": rgb_e,
            "state": torch.tensor(state, dtype=torch.float32),
            "action": torch.tensor(a_norm, dtype=torch.float32).unsqueeze(0),  # (1,10)
        }


def collate(batch):
    return {
        "rgb_start": torch.stack([b["rgb_start"] for b in batch]),
        "rgb_end": torch.stack([b["rgb_end"] for b in batch]),
        "state": torch.stack([b["state"] for b in batch]),
        "action": torch.stack([b["action"] for b in batch]),
    }
