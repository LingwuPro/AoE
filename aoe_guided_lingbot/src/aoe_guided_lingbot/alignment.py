"""Native LingBot latent-to-control alignment contract."""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from itertools import pairwise
from pathlib import Path


@dataclass(frozen=True)
class AlignmentProfile:
    name: str
    frame_chunk_size: int
    action_per_frame: int
    temporal_compression: int = 4


@dataclass(frozen=True)
class PairAlignment:
    episode_id: str
    latent_pair_index: int
    start_frame: int
    end_frame: int
    action_start: int
    action_end: int
    frame_stride: int
    domain: str
    task: str
    split: str


# Input is a benchmark name; output is its official LingBot chunk profile.
def lingbot_profile(benchmark: str) -> AlignmentProfile:
    """Return native LingBot settings without imposing a shared IDM stride."""
    if benchmark == "libero":
        return AlignmentProfile("lingbot_libero_native", frame_chunk_size=4, action_per_frame=4)
    if benchmark == "robotwin":
        return AlignmentProfile("lingbot_robotwin_native", frame_chunk_size=2, action_per_frame=16)
    raise ValueError(f"unsupported benchmark: {benchmark}")


# Inputs are latent frame ids and a latent pair; output is the exact source/action window.
def align_latent_pair(
    episode_id: str,
    latent_frame_ids: Sequence[int],
    latent_pair_index: int,
    domain: str,
    task: str,
    split: str,
) -> PairAlignment:
    """Map k->k+1 latent frames to frame_ids[4k]->frame_ids[4(k+1)]."""
    if len(latent_frame_ids) < 5:
        raise ValueError("LingBot alignment requires at least five encoded frame ids")
    frame_stride = int(latent_frame_ids[1]) - int(latent_frame_ids[0])
    if frame_stride <= 0 or any(int(b) - int(a) != frame_stride for a, b in pairwise(latent_frame_ids)):
        raise ValueError("latent frame_ids must be uniformly increasing")
    start_slot = 4 * latent_pair_index
    end_slot = 4 * (latent_pair_index + 1)
    if end_slot >= len(latent_frame_ids):
        raise IndexError("latent pair exceeds frame_ids")
    start_frame = int(latent_frame_ids[start_slot])
    end_frame = int(latent_frame_ids[end_slot])
    if end_frame - start_frame != frame_stride * 4:
        raise ValueError("latent/action temporal compression mismatch")
    return PairAlignment(
        episode_id=episode_id,
        latent_pair_index=latent_pair_index,
        start_frame=start_frame,
        end_frame=end_frame,
        action_start=start_frame,
        action_end=end_frame,
        frame_stride=frame_stride,
        domain=domain,
        task=task,
        split=split,
    )


# Input is an alignment record; output is None or a validation error.
def validate_lingbot_alignment(item: PairAlignment) -> None:
    """Validate the exact four-source-step latent transition."""
    expected = item.frame_stride * 4
    if item.end_frame - item.start_frame != expected:
        raise ValueError("LingBot visual endpoints do not span frame_stride*4")
    if item.action_start != item.start_frame or item.action_end != item.end_frame:
        raise ValueError("LingBot action window does not match visual endpoints")


# Input is an iterable of alignments; output is a JSONL temporal manifest.
def write_manifest(items: Iterable[PairAlignment], path: Path) -> None:
    """Write alignment metadata only; no source or artifact fingerprinting is performed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for item in items:
            validate_lingbot_alignment(item)
            handle.write(json.dumps(asdict(item), ensure_ascii=False) + "\n")


# Input is a JSONL path; output is validated alignment records.
def read_manifest(path: Path) -> list[PairAlignment]:
    """Read and validate a LingBot temporal manifest."""
    with path.open(encoding="utf-8") as handle:
        items = [PairAlignment(**json.loads(line)) for line in handle if line.strip()]
    for item in items:
        validate_lingbot_alignment(item)
    return items
