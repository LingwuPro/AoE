"""Temporal alignment contract shared by Cosmos training, teacher training, and evaluation."""

from __future__ import annotations

import json
import random
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class AlignmentProfile:
    name: str
    source_frames: int
    conditional_frames: int
    temporal_compression: int
    fps: int
    pair_policy: str


@dataclass(frozen=True)
class PairAlignment:
    episode_id: str
    clip_start: int
    clip_end: int
    pair_offset: int
    start_frame: int
    end_frame: int
    action_start: int
    action_end: int
    valid_frames: int
    source_fps: float
    domain: str
    task: str
    split: str


COSMOS_PROFILE = AlignmentProfile(
    name="cosmos_native_93f_one_condition",
    source_frames=93,
    conditional_frames=1,
    temporal_compression=4,
    fps=16,
    pair_policy="window_anchor_to_all_real_future_frames",
)


# Inputs are source length/FPS and target FPS; output is nearest timestamp frame ids [T'].
def resampled_frame_ids(length: int, source_fps: float, target_fps: float) -> np.ndarray:
    """Select one source frame per target timestamp without interpolating robot state."""
    if length <= 0 or source_fps <= 0.0 or target_fps <= 0.0:
        raise ValueError("length and frame rates must be positive")
    target_length = int(np.floor((length - 1) * target_fps / source_fps)) + 1
    timestamps = np.arange(target_length, dtype=np.float64) / target_fps
    indices = np.floor(timestamps * source_fps + 0.5).astype(np.int64)
    return np.clip(indices, 0, length - 1)


# Input is an episode length; output is contiguous 93-frame windows with one-frame overlap.
def cosmos_windows(episode_length: int) -> list[tuple[int, int]]:
    """Cover every real transition exactly once as a window-local future target."""
    if episode_length < 2:
        raise ValueError("Cosmos episodes need at least two real frames")
    stride = COSMOS_PROFILE.source_frames - 1
    return [
        (start, min(COSMOS_PROFILE.source_frames, episode_length - start))
        for start in range(0, episode_length - 1, stride)
    ]


# Inputs are an episode length and RNG; output is one padded native alignment.
def sample_cosmos_alignment(
    episode_id: str,
    episode_length: int,
    fps: float,
    domain: str,
    task: str,
    split: str,
    rng: random.Random,
) -> PairAlignment:
    """Sample the exact clip and a pair restricted to real source frames."""
    if episode_length < 2:
        raise ValueError(f"episode {episode_id} needs at least two real frames")
    clip_start, valid_frames = rng.choice(cosmos_windows(episode_length))
    pair_offset = rng.randint(1, valid_frames - 1)
    start_frame = clip_start
    end_frame = clip_start + pair_offset
    return PairAlignment(
        episode_id=episode_id,
        clip_start=clip_start,
        clip_end=clip_start + COSMOS_PROFILE.source_frames,
        pair_offset=pair_offset,
        start_frame=start_frame,
        end_frame=end_frame,
        action_start=start_frame,
        action_end=end_frame,
        valid_frames=valid_frames,
        source_fps=fps,
        domain=domain,
        task=task,
        split=split,
    )


# Input is an alignment record; output is None or a validation error.
def validate_cosmos_alignment(item: PairAlignment) -> None:
    """Reject any sample that diverges from the native Cosmos training contract."""
    if item.clip_end - item.clip_start != COSMOS_PROFILE.source_frames:
        raise ValueError("Cosmos clips must contain exactly 93 source frames")
    if not 2 <= item.valid_frames <= COSMOS_PROFILE.source_frames:
        raise ValueError("valid_frames must cover at least one real pair")
    if item.start_frame != item.clip_start or item.end_frame != item.clip_start + item.pair_offset:
        raise ValueError("AoE pair is not anchored at the window input frame")
    if not 1 <= item.pair_offset < item.valid_frames:
        raise ValueError("AoE pair enters padded frames")
    if (item.action_start, item.action_end) != (item.start_frame, item.end_frame):
        raise ValueError("action and visual timestamps are not one-to-one")


# Input is an iterable of alignments; output is a JSONL temporal manifest.
def write_manifest(items: Iterable[PairAlignment], path: Path) -> None:
    """Write alignment metadata only; no source or artifact fingerprinting is performed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for item in items:
            validate_cosmos_alignment(item)
            handle.write(json.dumps(asdict(item), ensure_ascii=False) + "\n")


# Input is a JSONL path; output is validated alignment records.
def read_manifest(path: Path) -> list[PairAlignment]:
    """Read and validate a Cosmos temporal manifest."""
    with path.open(encoding="utf-8") as handle:
        items = [PairAlignment(**json.loads(line)) for line in handle if line.strip()]
    for item in items:
        validate_cosmos_alignment(item)
    return items
