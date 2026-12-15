"""Create a synthetic pair and training manifest for interface checks."""

import argparse
import json
from pathlib import Path

import torch
from PIL import Image, ImageDraw

from aoe_idm.canonical import CameraCalibration, canonicalize_pose_pair


# Project a known one-arm translation and write two disjoint toy episodes.
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/example"))
    root = parser.parse_args().output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    camera = CameraCalibration(
        torch.tensor([[200.0, 0.0, 112.0], [0.0, 200.0, 112.0], [0.0, 0.0, 1.0]]), torch.eye(4), 224, 224
    )
    rotation = torch.eye(3).expand(1, 2, 3, 3)
    records = []
    for split, offset in [("train", 0), ("val", 10)]:
        start = torch.tensor([[[-0.1, offset / 200.0, 1.0], [0.0, 0.0, 1.0]]])
        end = start.clone()
        end[0, 0, 0] += 0.2
        action, state, mask = canonicalize_pose_pair(
            start, end, rotation, rotation, torch.ones(1, 2), camera, torch.tensor([[1.0, 0.0]])
        )
        row = {
            "split": split,
            "domain": "example",
            "task": "translate",
            "episode_id": split,
            "arm_mask": mask[0].tolist(),
            "state": state[0].tolist(),
            "canonical_action": action[0].tolist(),
        }
        for key, x in [("start_image", 92), ("future_image", 132)]:
            image = Image.new("RGB", (224, 224), "white")
            ImageDraw.Draw(image).ellipse((x - 8, 104 + offset, x + 8, 120 + offset), fill="blue")
            image_path = root / f"{split}_{key}.png"
            image.save(image_path)
            row[key] = image_path.name
        records.append(json.dumps(row))
        (root / f"{split}_state.json").write_text(json.dumps(row["state"]), encoding="utf-8")
    (root / "pairs.jsonl").write_text("\n".join(records) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
