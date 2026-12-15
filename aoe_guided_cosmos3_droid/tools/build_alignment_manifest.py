"""Build the shared Cosmos/AoE episode manifest from newly prepared data."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from aoe_guided_cosmos3_droid.alignment import DROID_PROFILE


# Inputs are episode rows and split fractions; output is episode-disjoint split labels.
def assign_splits(rows: list[dict[str, object]], seed: int, validation_fraction: float, test_fraction: float) -> None:
    """Split independently inside each task without trajectory duplication."""
    if min(validation_fraction, test_fraction) < 0 or validation_fraction + test_fraction >= 1:
        raise ValueError("Validation and test fractions must be nonnegative and sum to less than one")
    by_task: dict[str, list[dict[str, object]]] = defaultdict(list)
    seen = set()
    for row in rows:
        key = (row["domain"], row["episode_id"])
        if key in seen:
            raise ValueError(f"Repeated episode in index: {key}")
        seen.add(key)
        row["task_exposure"] = "seen"
        by_task[str(row["task_id"] if "task_id" in row else row["task"])].append(row)
    generator = random.Random(seed)
    for task_rows in by_task.values():
        task_rows.sort(key=lambda row: str(row["episode_id"]))
        generator.shuffle(task_rows)
        count = len(task_rows)
        validation_count = max(1, round(count * validation_fraction)) if count >= 3 and validation_fraction > 0 else 0
        test_count = max(1, round(count * test_fraction)) if count >= 3 and test_fraction > 0 else 0
        if validation_count + test_count >= count:
            raise ValueError("The requested split would leave a source task without training examples")
        for index, row in enumerate(task_rows):
            if index < test_count:
                row["split"] = "test"
            elif index < test_count + validation_count:
                row["split"] = "val"
            else:
                row["split"] = "train"


# Input is CLI paths; output is a validated JSONL manifest.
def main() -> None:
    """Validate every trainable episode and its canonical sidecar lengths."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--episode-index", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-fraction", type=float, default=0.05)
    parser.add_argument("--test-fraction", type=float, default=0.05)
    selectors = parser.add_mutually_exclusive_group()
    selectors.add_argument("--train-task-list", type=Path)
    selectors.add_argument("--adaptation-tasks", type=Path)
    selectors.add_argument("--libero-cross-task", action="store_true")
    args = parser.parse_args()
    with args.episode_index.open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    for row in rows:
        if int(row["length"]) < 2:
            raise ValueError(f"episode {row['episode_id']} needs at least two real frames")
        for path_key in ("video_path", "sidecar_path"):
            if not Path(row[path_key]).is_file():
                raise FileNotFoundError(row[path_key])
        sidecar = np.load(row["sidecar_path"])
        required = int(row["length"]) - 1
        if sidecar["canonical_action"].shape != (required, 2, 12):
            raise ValueError(f"invalid canonical_action shape for {row['episode_id']}")
        if sidecar["state"].shape[0] < required or sidecar["arm_mask"].shape != (required, 2):
            raise ValueError(f"invalid state/mask length for {row['episode_id']}")
        frame_count = int(row["length"])
        expected_shapes = {
            "position": (frame_count, 2, 3),
            "rotation": (frame_count, 2, 3, 3),
            "grip": (frame_count, 2),
            "frame_arm_mask": (frame_count, 2),
        }
        for key, shape in expected_shapes.items():
            if key not in sidecar or sidecar[key].shape != shape:
                raise ValueError(f"invalid {key} shape for {row['episode_id']}; rerun Cosmos data preparation")
        row["profile"] = DROID_PROFILE.name
        row["conditional_frames"] = DROID_PROFILE.conditional_frames
        row["source_frames"] = DROID_PROFILE.source_frames
    assign_splits(rows, args.seed, args.validation_fraction, args.test_fraction)
    if args.libero_cross_task:
        if args.train_task_list:
            raise ValueError("Choose one source task selector")
        heldout_suites = {"libero_10", "libero_long", "libero_goal", "libero_spatial", "libero_object"}
        def suite(row):
            return row["task_id"].split(":")[0]
        def identity(row):
            return " ".join(row["task"].casefold().replace("_", " ").split())
        heldout = {identity(r) for r in rows if suite(r) in heldout_suites}
        if not heldout or not any(suite(r) == "libero_90" for r in rows):
            raise ValueError("LIBERO cross-task preparation requires the 90-task source and evaluation suites")
        rows = [r for r in rows if suite(r) in heldout_suites or (suite(r) == "libero_90" and identity(r) not in heldout)]
        for row in rows:
            row["task_exposure"] = "seen" if suite(row) == "libero_90" else "unseen"
            if row["task_exposure"] == "unseen":
                row["split"] = "test"
    if args.adaptation_tasks:
        tasks = {line.strip() for line in args.adaptation_tasks.read_text().splitlines() if line.strip()}
        present = {str(row.get("task_id", row["task"])) for row in rows}
        if not tasks or tasks - present:
            raise ValueError("The adaptation task list must match the trajectory index")
        for row in rows:
            seen = str(row.get("task_id", row["task"])) in tasks
            row["split"] = "train" if seen else "test"
            row["task_exposure"] = "seen" if seen else "unseen"
    if args.train_task_list is not None:
        train_tasks = {
            line.strip() for line in args.train_task_list.read_text(encoding="utf-8").splitlines() if line.strip()
        }
        available = {str(row.get("task_id", row["task"])) for row in rows}
        if not train_tasks or train_tasks - available or not available - train_tasks:
            raise ValueError("The episode index must include all source tasks and held-out tasks")
        for row in rows:
            task_id = str(row["task_id"] if "task_id" in row else row["task"])
            if task_id not in train_tasks:
                row["split"] = "test"
                row["task_exposure"] = "unseen"
            else:
                row["task_exposure"] = "seen"
    if not any(row["split"] == "train" for row in rows):
        raise ValueError("No training episodes remain after applying the source task split")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    split_counts = Counter(str(row["split"]) for row in rows)
    print(
        json.dumps(
            {
                "episodes": len(rows),
                "short_episodes": sum(int(row["length"]) < DROID_PROFILE.source_frames for row in rows),
                "splits": dict(split_counts),
                "profile": DROID_PROFILE.name,
            }
        )
    )


if __name__ == "__main__":
    main()
