"""Export calibrated simulator episodes to the AoE teacher's image-pair manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
import torch

from aoe_idm.canonical import CameraCalibration, canonicalize_pose_pair
from ..eval_sim.dump_io import iter_episodes, read_meta


def episode_rows(episode, meta, split, stride, directory, index):
    """Place the recorded arm in its own slot, preserving the original gripper units."""
    if "ext_K" not in episode or "ext_E" not in episode:
        raise ValueError("Missing ext_K or ext_E. Run the calibrated episode dumper first.")
    frames = episode["ext"]
    if len(frames) != meta["T"] or frames.ndim != 4 or frames.shape[-1] != 3 or frames.dtype != np.uint8:
        raise ValueError("Expected one [H,W,3] uint8 exterior RGB image per timestep")
    K, E = (torch.as_tensor(episode[key], dtype=torch.float32) for key in ("ext_K", "ext_E"))
    if K.shape != (3, 3) or E.shape != (4, 4) or not torch.isfinite(K).all() or not torch.isfinite(E).all():
        raise ValueError("Expected fixed, finite exterior camera calibration K[3,3] and E[4,4]")
    camera = CameraCalibration(K, E, *frames.shape[1:3])
    arm = meta["arm"]
    if arm not in (0, 1):
        raise ValueError("The recorded arm must be slot 0 or 1")
    n = len(frames)
    if n <= stride:
        raise ValueError(f"Episode {meta['episode']} has only {n} frames for stride={stride}")

    def pack(key, shape):
        array = torch.as_tensor(episode[key], dtype=torch.float32)
        if array.shape != (n, *shape) or not torch.isfinite(array).all():
            raise ValueError(f"Invalid {key} for episode {meta['episode']}")
        values = torch.zeros((n, 2, *shape))
        values[:, arm] = array
        return values

    position = pack("ee_pos", (3,))
    rotation = pack("ee_rot", (3, 3))
    grip = pack("grip", ())
    mask = torch.zeros((n - stride, 2))
    mask[:, arm] = 1.
    action, state, mask = canonicalize_pose_pair(
        position[:-stride], position[stride:], rotation[:-stride], rotation[stride:],
        grip[stride:], camera, mask,
    )
    if not mask[:, arm].all():
        raise ValueError(f"Invalid camera depth or focal length for episode {meta['episode']}")
    folder = Path(split) / f"episode_{index:06d}"
    (directory / folder).mkdir(parents=True)
    names = {}
    for i in range(n - stride):
        for j in (i, i + stride):
            if j not in names:
                name = folder / f"{j:06d}.png"
                Image.fromarray(frames[j]).save(directory / name)
                names[j] = name.as_posix()
        yield dict(split=split, domain=meta["env"], task=meta["dataset"], episode_id=str(meta["episode"]),
                   start_image=names[i], future_image=names[i + stride], state=state[i].tolist(),
                   canonical_action=action[i].tolist(), arm_mask=mask[i].tolist())


def export_pairs(train_root: Path, val_root: Path, output: Path, stride: int) -> dict[str, int]:
    """Write a complete, relocatable dataset. Keep an existing output directory intact."""
    if stride < 1:
        raise ValueError("stride must be positive")
    if output.exists():
        raise FileExistsError(f"Choose a new directory for --output: {output}")
    output.parent.mkdir(exist_ok=True, parents=True)
    splits = {}
    seen = set()
    counts = {"train": 0, "val": 0}
    with TemporaryDirectory(dir=output.parent) as temp:
        staging = Path(temp)
        with (staging / "pairs.jsonl").open("w", encoding="utf-8") as manifest:
            for split, root in (("train", train_root), ("val", val_root)):
                for index, (path, episode) in enumerate(iter_episodes(root)):
                    meta = read_meta(episode)
                    key = (meta["env"], meta["dataset"], str(meta["episode"]))
                    if splits.setdefault(key, split) != split:
                        raise ValueError(f"Episode {key} appears in both train and val")
                    arm_key = (*key, meta["arm"])
                    if arm_key in seen:
                        raise ValueError(f"Duplicate episode and arm: {path}")
                    seen.add(arm_key)
                    for row in episode_rows(episode, meta, split, stride, staging, index):
                        manifest.write(json.dumps(row, allow_nan=False) + "\n")
                        counts[split] += 1
                if not counts[split]:
                    raise ValueError(f"No ep_*.npz episodes under {root} for {split}")
        staging.rename(output)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-root", type=Path, required=True)
    parser.add_argument("--val-root", type=Path, required=True)
    parser.add_argument("--stride", type=int, default=5, help="Number of frames between each start and end")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    counts = export_pairs(args.train_root, args.val_root, args.output, args.stride)
    print(json.dumps({"manifest": str(args.output / "pairs.jsonl"), "pairs": counts}))


if __name__ == "__main__":
    main()
