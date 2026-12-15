"""Build a LingBot latent-window manifest with exact AoE sidecar correspondence."""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import torch


# Inputs are rows and split fractions; output is repository-safe episode-disjoint split labels.
def assign_splits(rows: list[dict[str, object]], seed: int, validation_fraction: float, test_fraction: float) -> None:
    """Split independently inside each stable dataset task."""
    by_task: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        by_task[str(row["task_id"])].append(row)
    generator = random.Random(seed)
    for task_id in sorted(by_task):
        task_rows = by_task[task_id]
        episodes = sorted({str(row["episode_id"]) for row in task_rows})
        generator.shuffle(episodes)
        validation_count = max(1, round(len(episodes) * validation_fraction)) if len(episodes) >= 3 else 0
        test_count = max(1, round(len(episodes) * test_fraction)) if len(episodes) >= 3 else 0
        split_by_episode = {
            episode: "test" if index < test_count else "val" if index < test_count + validation_count else "train"
            for index, episode in enumerate(episodes)
        }
        for row in task_rows:
            row["split"] = split_by_episode[str(row["episode_id"])]


# Inputs are one repository/task/domain; output is a stable task identifier independent of language paraphrases.
def stable_task_id(repo_root: Path, task: str, domain: str) -> str:
    """Use LIBERO's stable instruction and RoboTwin's repository task directory."""
    if domain == "libero":
        return f"{repo_root.name}:{task}"
    return f"{domain}:{repo_root.name}"


# Input is existing alignment rows; output is rows with refreshed stable identities and splits.
def refresh_rows(
    rows: list[dict[str, object]], seed: int, validation_fraction: float, test_fraction: float
) -> list[dict[str, object]]:
    """Refresh split metadata without reopening large image sidecars."""
    for row in rows:
        repo_root = Path(str(row["repo_id"]))
        row["episode_id"] = f"{repo_root}:{int(row['episode_index'])}"
        row["task_id"] = stable_task_id(repo_root, str(row["task"]), str(row["domain"]))
    assign_splits(rows, seed, validation_fraction, test_fraction)
    return rows


# Input is CLI dataset roots; output is a validated LingBot JSONL manifest.
def main() -> None:
    """Scan newly prepared latent windows and require a canonical sidecar for every window."""
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--dataset-root", type=Path)
    source.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-fraction", type=float, default=0.05)
    parser.add_argument("--test-fraction", type=float, default=0.05)
    args = parser.parse_args()
    if args.input is not None:
        with args.input.open(encoding="utf-8") as handle:
            rows = [json.loads(line) for line in handle if line.strip()]
        rows = refresh_rows(rows, args.seed, args.validation_fraction, args.test_fraction)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(json.dumps({"windows": len(rows), "profile": "lingbot_native", "source": "existing_manifest"}))
        return
    rows: list[dict[str, object]] = []
    if args.dataset_root is None:
        raise ValueError("dataset root is required when no input manifest is supplied")
    for episodes_path in sorted(args.dataset_root.rglob("meta/episodes.jsonl")):
        repo_root = episodes_path.parent.parent.resolve()
        with episodes_path.open(encoding="utf-8") as handle:
            episodes = [json.loads(line) for line in handle if line.strip()]
        for episode in episodes:
            domain = (
                "robotwin_clean"
                if "Clean" in repo_root.parts or any("robotwin_eef_clean" in part for part in repo_root.parts)
                else "robotwin_random"
                if "Randomized" in repo_root.parts or any("robotwin_eef_aug" in part for part in repo_root.parts)
                else "libero"
            )
            for window in episode["action_config"]:
                start = int(window["start_frame"])
                end = int(window["end_frame"])
                sidecar_path = repo_root / "aoe_sidecars" / f"episode_{int(episode['episode_index']):06d}_{start}_{end}.pt"
                if not sidecar_path.is_file():
                    raise FileNotFoundError(sidecar_path)
                try:
                    sidecar = torch.load(sidecar_path, map_location="cpu", weights_only=True, mmap=True)
                except (EOFError, OSError, RuntimeError) as error:
                    raise RuntimeError(f"failed to load sidecar: {sidecar_path}") from error
                pair_count = sidecar["canonical_action"].shape[0]
                if sidecar["canonical_action"].shape[1:] != (2, 12):
                    raise ValueError(f"invalid action shape in {sidecar_path}")
                if sidecar.get("pair_policy") != "window_anchor_to_all_real_future_frames":
                    raise ValueError(f"obsolete pair policy in {sidecar_path}; rerun LingBot data preparation")
                if sidecar["start_image"].ndim != 3:
                    raise ValueError(f"invalid anchor image in {sidecar_path}")
                if any(sidecar[key].shape[0] != pair_count for key in ("future_image", "state", "arm_mask")):
                    raise ValueError(f"sidecar arrays are misaligned in {sidecar_path}")
                rows.append(
                    {
                        "repo_id": str(repo_root),
                        "episode_id": f"{repo_root.name}:{episode['episode_index']}",
                        "episode_index": int(episode["episode_index"]),
                        "start_frame": start,
                        "end_frame": end,
                        "sidecar_path": str(sidecar_path),
                        "profile": "lingbot_native",
                        "task": episode["tasks"][0],
                        "task_id": stable_task_id(repo_root, str(episode["tasks"][0]), domain),
                        "domain": domain,
                    }
                )
    assign_splits(rows, args.seed, args.validation_fraction, args.test_fraction)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({"windows": len(rows), "profile": "lingbot_native"}))


if __name__ == "__main__":
    main()
