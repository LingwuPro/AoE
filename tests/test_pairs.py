import json

import numpy as np
import pytest
import torch
from PIL import Image

from aoe_idm.canonical import CameraCalibration, canonicalize_anchor_sequence, canonicalize_pose_pair, project_world
from aoe_idm.metrics import action_metrics
from aoe_idm.pair_dataset import CanonicalPairDataset


def test_sequence_requires_valid_anchor_and_future():
    position = torch.ones(3, 2, 3)
    rotation = torch.eye(3).expand(3, 2, 3, 3)
    mask = torch.tensor([[1, 0], [1, 1], [0, 1]])
    action, state, valid = canonicalize_anchor_sequence(
        position, rotation, torch.zeros(3, 2), CameraCalibration(torch.eye(3), torch.eye(4), 224, 224), mask
    )
    assert valid.tolist() == [[1, 0], [0, 0]]
    assert action[~valid.bool()].count_nonzero() == 0
    assert state.reshape(2, 2, 9)[~valid.bool()].count_nonzero() == 0


def test_independent_camera_per_pair():
    K = torch.eye(3).repeat(3, 1, 1)
    K[:, 0, 0] = K[:, 1, 1] = torch.tensor([120, 240, 360])
    position = torch.ones(3, 2, 3)
    pixels, depth = project_world(position[:, 0], CameraCalibration(K, torch.eye(4).repeat(3, 1, 1), 224, 224))
    assert pixels.shape == (3, 2) and depth.shape == (3,)
    torch.testing.assert_close(pixels[:, 0], K[:, 0, 0] / 112.0 - 1.0)
    rotation = torch.eye(3).expand(3, 2, 3, 3)
    action, _, _ = canonicalize_pose_pair(
        position,
        position * 2,
        rotation,
        rotation,
        torch.zeros(3, 2),
        CameraCalibration(K, torch.eye(4).repeat(3, 1, 1), 224, 224),
        torch.ones(3, 2),
    )
    torch.testing.assert_close(action[:, :, 4], torch.tensor([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]]))


def test_manifest_relative_sidecar_and_split_leakage(tmp_path, monkeypatch):
    folder = tmp_path / "data"
    folder.mkdir()
    monkeypatch.chdir(tmp_path)
    Image.new("RGB", (31, 46)).save(folder / "frame.png")
    np.savez(
        folder / "labels.npz",
        canonical_action=np.ones((2, 2, 12)),
        state=np.ones((2, 18)),
        arm_mask=np.array([[0, 1], [1, 0]]),
    )
    row = {
        "split": "train",
        "episode_id": "r0",
        "task": "move",
        "domain": "demo",
        "sidecar_path": "labels.npz",
        "sidecar_index": 1,
        "start_image": "frame.png",
        "future_image": "frame.png",
    }
    manifest = folder / "pairs.jsonl"
    manifest.write_text(json.dumps(row))
    sample = CanonicalPairDataset(manifest, "train")[0]
    assert sample["arm_mask"].tolist() == [1, 0]
    assert sample["state"][9:].count_nonzero() == 0
    assert sample["action"][1].count_nonzero() == 0
    manifest.write_text(json.dumps(row) + "\n" + json.dumps(dict(row, split="val")))
    with pytest.raises(ValueError, match="multiple splits"):
        CanonicalPairDataset(manifest, "val")
    manifest.write_text(json.dumps(dict(row, sidecar_index=-1)))
    with pytest.raises(IndexError, match="sidecar_index"):
        CanonicalPairDataset(manifest, "train")[0]


def test_half_precision_metrics_and_invalid_rotations():
    target = torch.zeros(1, 2, 12, dtype=torch.bfloat16)
    prediction = target.clone()
    prediction[0, 0, -1] = 1
    metrics = action_metrics(prediction, target, torch.ones(1, 2), grip_threshold=0.5)
    assert metrics["rotation_degrees"] is None
    assert metrics["invalid_rotation_fraction"] == 1
    assert metrics["grip_accuracy"] == 0.5
