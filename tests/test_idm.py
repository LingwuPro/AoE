import json
import subprocess
import sys
from pathlib import Path

import torch

from aoe_idm.action_flow import recover_clean_action, sample_action_flow
from aoe_idm.canonical import matrix_to_rotation_6d, rotation_6d_to_matrix
from aoe_idm.metrics import action_metrics
from aoe_idm.pair_dataset import CanonicalPairDataset
from tools.train_teacher import masked_flow_loss


# Check that any linear interpolation time recovers the same clean action.
def test_flow() -> None:
    action = torch.randn(3, 2, 12)
    flow = sample_action_flow(action, torch.tensor([0.0, 0.3, 1.0]))
    torch.testing.assert_close(recover_clean_action(flow.noisy_action, flow.target_velocity, flow.action_tau), action)


# Check the two-column convention with a non-identity rotation.
def test_rotation() -> None:
    rotation = torch.tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    torch.testing.assert_close(rotation_6d_to_matrix(matrix_to_rotation_6d(rotation)), rotation)


# Check that an inactive arm has zero contribution to the objective.
def test_mask() -> None:
    target = torch.zeros(1, 2, 12)
    pred = target.clone()
    pred[:, 1] = 33
    assert masked_flow_loss(pred, target, torch.tensor([[1.0, 0.0]])).item() == 0.0


# Check the example manifest, geometry, split selection and evaluation.
def test_pair(tmp_path: Path) -> None:
    subprocess.run([sys.executable, "-m", "tools.example", "--output", str(tmp_path)], check=True)
    source = tmp_path / "pairs.jsonl"
    assert len(source.read_text().splitlines()) == 2
    for split in ("train", "val"):
        sample = CanonicalPairDataset(source, split)[0]
        assert sample["episode_id"] == split
        assert sample["start_image"].shape == (3, 224, 224)
        assert sample["state"].tolist() == json.loads((tmp_path / f"{split}_state.json").read_text())
        action = sample["action"][None]
        assert action.shape == (1, 2, 12)
        torch.testing.assert_close(action[0, 0, 2] - action[0, 0, 0], torch.tensor(40 / 112))
        metrics = action_metrics(action, action, sample["arm_mask"][None])
        assert metrics["end_uv_pixel_p90"] == 0.0
        assert metrics["grip_accuracy"] == 1.0
