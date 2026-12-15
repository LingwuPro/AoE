"""The shared AoE image-pair format works without video metadata."""

import json

import numpy as np
import torch
from PIL import Image

from aoe_guided_cosmos.pair_dataset import CanonicalPairDataset


def test_relative_pair_paths_and_masked_state(tmp_path):
    for name, color in [("start.png", "black"), ("end.png", "white")]:
        Image.new("RGB", (20, 32), color).save(tmp_path / name)
    row = dict(domain="example", task="move", episode_id=0, split="train",
               start_image="start.png", future_image="end.png", arm_mask=[1, 0],
               state=[1.] * 18, canonical_action=np.zeros((2, 12)).tolist())
    manifest = tmp_path / "pairs.jsonl"
    manifest.write_text(json.dumps(row) + "\n")
    dataset = CanonicalPairDataset(manifest, "train")
    assert len(dataset) == dataset.frame_pair_count == 1
    pair = dataset[0]
    assert pair["start_image"].shape == (3, 224, 224)
    assert not pair["start_image"].any()
    assert pair["future_image"].all()
    torch.testing.assert_close(pair["state"], torch.tensor([1.] * 9 + [0.] * 9))
