"""Cosmos-native 93-frame dataset with one-to-one AoE sidecar alignment."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import torch
from cosmos_predict2.data.dataset_utils import Resize_Preprocess, ToTensorVideo
from imaginaire.auxiliary.text_encoder import CosmosTextEncoderConfig
from torch.utils.data import Dataset
from torchvision import transforms as tv_transforms

from .alignment import COSMOS_PROFILE, cosmos_windows
from .canonical import CameraCalibration, canonicalize_anchor_sequence


class AlignedCosmosDataset(Dataset):
    def __init__(self, manifest: str, video_size: tuple[int, int], seed: int = 0, split: str = "train"):
        super().__init__()
        with Path(manifest).open(encoding="utf-8") as handle:
            self.episodes = [
                row
                for row in (json.loads(line) for line in handle if line.strip())
                if row["split"] == split
            ]
        self.video_size = video_size
        self.seed = seed
        self.preprocess = tv_transforms.Compose([ToTensorVideo(), Resize_Preprocess(video_size)])
        if not self.episodes:
            raise ValueError(f"aligned Cosmos manifest has no {split} episodes")
        self.windows = [
            (episode, clip_start, valid_frames)
            for episode in self.episodes
            for clip_start, valid_frames in cosmos_windows(int(episode["length"]))
        ]

    # Input is none; output is the number of source episodes.
    def __len__(self) -> int:
        """Return continuous 92-step windows with one-frame boundary overlap."""
        return len(self.windows)

    # Inputs are a t5 pickle and token count; output is padded embedding/mask tensors.
    def _load_text(self, path: Path) -> tuple[torch.Tensor, torch.Tensor]:
        """Load the native Cosmos text conditioning representation."""
        with path.open("rb") as handle:
            payload = pickle.load(handle)
        embedding = np.asarray(payload[0], dtype=np.float32)
        token_count = min(embedding.shape[0], CosmosTextEncoderConfig.NUM_TOKENS)
        padded = np.zeros((CosmosTextEncoderConfig.NUM_TOKENS, CosmosTextEncoderConfig.EMBED_DIM), dtype=np.float32)
        padded[:token_count] = embedding[:token_count]
        mask = torch.zeros(CosmosTextEncoderConfig.NUM_TOKENS, dtype=torch.int64)
        mask[:token_count] = 1
        return torch.from_numpy(padded), mask

    # Input is an episode index; output is the Cosmos batch plus aligned AoE fields.
    def __getitem__(self, index: int) -> dict[str, Any]:
        """Decode exactly the clip whose offsets also select the canonical sidecar action."""
        episode, clip_start, valid_frames = self.windows[index]
        if float(episode["fps"]) != float(COSMOS_PROFILE.fps):
            raise ValueError(f"Cosmos episode FPS must be {COSMOS_PROFILE.fps}, got {episode['fps']}")
        frame_ids = np.arange(clip_start, clip_start + valid_frames)
        from decord import VideoReader, cpu

        reader = VideoReader(str(episode["video_path"]), ctx=cpu(0), num_threads=2)
        video_np = reader.get_batch(frame_ids.tolist()).asnumpy().astype(np.uint8)
        fps = float(episode["fps"] if "fps" in episode else reader.get_avg_fps())
        del reader
        if valid_frames < COSMOS_PROFILE.source_frames:
            tail = np.repeat(video_np[-1:], COSMOS_PROFILE.source_frames - valid_frames, axis=0)
            video_np = np.concatenate((video_np, tail), axis=0)
        video = torch.from_numpy(video_np).permute(0, 3, 1, 2)
        video = self.preprocess(video).clamp(0.0, 1.0)
        sidecar = np.load(episode["sidecar_path"])
        calibration = CameraCalibration(
            intrinsic=torch.from_numpy(sidecar["intrinsic"]).float(),
            world_to_camera=torch.from_numpy(sidecar["world_to_camera"]).float(),
            image_height=int(video_np.shape[1]),
            image_width=int(video_np.shape[2]),
        )
        window_slice = slice(clip_start, clip_start + valid_frames)
        action, state, arm_mask = canonicalize_anchor_sequence(
            torch.from_numpy(sidecar["position"][window_slice]).float(),
            torch.from_numpy(sidecar["rotation"][window_slice]).float(),
            torch.from_numpy(sidecar["grip"][window_slice]).float(),
            calibration,
            torch.from_numpy(sidecar["frame_arm_mask"][window_slice]).float(),
        )
        t5_embedding, t5_mask = self._load_text(Path(episode["t5_embedding_path"]))
        height, width = video.shape[-2:]
        return {
            "video": (video * 255.0).to(torch.uint8).permute(1, 0, 2, 3),
            "video_name": {"video_path": episode["video_path"], "episode_id": episode["episode_id"]},
            "t5_text_embeddings": t5_embedding,
            "t5_text_mask": t5_mask,
            "fps": fps,
            "image_size": torch.tensor([height, width, height, width]),
            "num_frames": COSMOS_PROFILE.source_frames,
            "video_valid_frames": valid_frames,
            "num_conditional_frames": COSMOS_PROFILE.conditional_frames,
            "padding_mask": torch.zeros(1, height, width),
            "aoe_start_image": video[0],
            "aoe_future_image_gt": video[1:valid_frames],
            "aoe_action": action,
            "aoe_state": state,
            "aoe_arm_mask": arm_mask,
            "aoe_future_count": valid_frames - 1,
            "aoe_clip_start": clip_start,
            "aoe_domain": episode["domain"],
            "aoe_task": episode["task"],
            "aoe_split": episode["split"],
        }
