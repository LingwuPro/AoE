"""Small CPU tests of the actual dual-DINO, action expert and guided-loss code paths."""

import json

import pytest
import torch
from torch.utils.data import DataLoader

from aoe_idm.calibration import calibrate, default_config
from aoe_idm.confidence import FrozenConfidenceTable, calibrate_confidence
from aoe_idm.inference import sample_canonical_action
from aoe_idm.losses import ActionConsistencyConfig, AoEActionConsistencyLoss
from aoe_idm.teacher import FrozenAoETeacher, load_teacher_weights
from aoe_idm.teacher_architecture import AoEArchitectureConfig, AoETeacherModel
from aoe_idm.training import save_checkpoint, training_loss, validate, validation_subset


@pytest.fixture
def miniature():
    # Preserve all attention paths and both image towers at small widths.
    cfg = AoEArchitectureConfig(
        image_size=32,
        vision_dim=32,
        vision_heads=4,
        vision_layers=1,
        inner_dim=32,
        num_heads=4,
        head_dim=8,
        num_layers=2,
        hidden_size=32,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        return AoETeacherModel(cfg)


@pytest.fixture
def batch():
    return {
        "domain": ["libero", "robotwin_clean"],
        "state": torch.zeros(2, 18),
        "action": torch.zeros(2, 2, 12),
        "start_image": torch.ones(2, 3, 32, 32),
        "future_image": torch.zeros(2, 3, 32, 32),
        "arm_mask": torch.tensor([[1, 0], [1, 1]]),
    }


def test_released_architecture_dimensions():
    # No allocation of the full 1.14B weights or downloads in the test suite.
    with torch.device("meta"):
        model = AoETeacherModel()
    assert sum(p.numel() for p in model.parameters()) == 1_143_638_096
    assert len(model.state_dict()) == 1090
    assert model.expert._rope.query_pos.shape == (34, 2)
    assert model.expert._rope.key_positions.shape == (404, 2)


def test_finetune_save_load_and_sample(tmp_path, monkeypatch, miniature, batch):
    loss = training_loss(miniature, batch, torch.device("cpu"))
    loss.backward()
    for tower in miniature.vision.dinos:
        assert tower.embeddings.patch_embeddings.weight.grad.abs().sum() > 0
    assert miniature.expert._rope.query_pos.grad.abs().sum() > 0
    torch.optim.SGD(miniature.parameters(), 1e-4).step()
    path = tmp_path / "checkpoint.pt"
    save_checkpoint(miniature, 1, path)
    monkeypatch.setattr("aoe_idm.teacher.AoETeacherModel", lambda: AoETeacherModel(miniature.config))
    teacher = FrozenAoETeacher.from_files(path)
    teacher.train(True)
    teacher.assert_frozen()
    start, future = batch["start_image"].double(), batch["future_image"]
    one = sample_canonical_action(teacher, start, future, seed=17)
    two = sample_canonical_action(teacher, start, future, batch["state"], seed=17)
    assert one.shape == (2, 2, 12) and one.isfinite().all()
    torch.testing.assert_close(one, two)
    with pytest.raises(ValueError, match="state"):
        sample_canonical_action(teacher, start, future, torch.ones(1, 18))
    with pytest.raises(ValueError, match="positive"):
        sample_canonical_action(teacher, start, future, steps=0)


def test_reject_incompatible_checkpoint(tmp_path, miniature):
    path = tmp_path / "wrong.pt"
    torch.save({"model": miniature.state_dict(), "action_space": "legacy_10d"}, path)
    with pytest.raises(ValueError, match="dual-arm"):
        load_teacher_weights(miniature, path)
    torch.save({"model": {}}, path)
    with pytest.raises(RuntimeError, match="Missing key"):
        load_teacher_weights(miniature, path)


def test_calibrate_and_backprop_through_frozen_teacher(tmp_path, miniature, batch):
    teacher = FrozenAoETeacher(miniature)
    payload = calibrate(teacher, [batch], default_config())
    assert len(payload["cells"]) == 10
    assert payload == calibrate(teacher, [batch], default_config())
    json_path = tmp_path / "table.json"
    json_path.write_text(json.dumps(payload, allow_nan=False))
    table = FrozenConfidenceTable.from_json(json_path)
    loss = AoEActionConsistencyLoss(teacher, table, ActionConsistencyConfig()).train()
    teacher.assert_frozen()
    predicted = torch.full_like(batch["future_image"], 0.25, requires_grad=True)
    recorded = batch["future_image"].requires_grad_(True)
    output = loss(
        batch["start_image"],
        predicted,
        recorded,
        batch["state"],
        batch["action"],
        batch["arm_mask"],
        batch["domain"],
    )
    (output.loss_gt + output.loss_match).backward()
    assert predicted.grad.isfinite().all() and predicted.grad.abs().sum() > 0
    assert recorded.grad is None
    teacher.assert_frozen()


def test_confidence_excludes_masked_residuals():
    config = default_config()
    mask = {"demo:0": [torch.tensor([1, 0])]}
    values = {"demo:0": [torch.zeros(2, 12)]}
    payload = calibrate_confidence(values, config, mask)
    assert payload["cells"]["demo:0"][1] == [config.c_min] * 12
    values["demo:0"][0][1] = float("nan")
    assert calibrate_confidence(values, config, mask) == payload
    values["demo:0"][0][0, 2] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        calibrate_confidence(values, config, mask)


def test_validation_separates_domains_and_averages_bins(miniature, batch, monkeypatch):
    # With zero labels, v_target = -noisy_action / (1 - tau). Use a known offset per domain.
    def velocity(vision, noisy_action, state, tau):
        target = -noisy_action / (1.0 - tau[:, None, None])
        return target + (state[:, 0] + tau)[:, None, None]

    batch["state"][1, 0] = 2
    monkeypatch.setattr(miniature.expert, "predict_velocity", velocity)
    miniature.train()
    rows = validate(miniature, [batch], torch.device("cpu"), 123)
    assert miniature.training
    assert [row["domain"] for row in rows] == batch["domain"]
    for index, row in enumerate(rows):
        expected = [(2 * index + 0.1 + 0.2 * i) ** 2 for i in range(5)]
        assert row["flow_loss"] == pytest.approx(sum(expected) / 5, abs=1e-5)
        for i, value in enumerate(expected):
            assert row[f"flow_loss_tau_bin_{i}"] == pytest.approx(value, abs=1e-5)


def test_native_pair_subset_uses_pair_offsets():
    class NativePairs:
        def __init__(self):
            self.rows = [{"domain": "a"}, {"domain": "b"}, {"domain": "a"}]
            self.cumulative_pair_counts = [3, 5, 9]

        def __getitem__(self, index):
            return index

    selected = validation_subset(NativePairs(), 2)
    assert list(DataLoader(selected, batch_size=None)) == [0, 8, 3, 4]


def test_mixed_precision_auxiliary_losses():
    from aoe_idm.losses import pseudo_huber, weighted_action_reduce, weighted_action_reduce_per_sample
    from aoe_idm.roi import roi_charbonnier

    image = torch.ones(1, 3, 256, 256, dtype=torch.float16)
    loss = roi_charbonnier(image, torch.zeros_like(image), image[:, :1])
    assert loss.item() == pytest.approx(1.0, abs=1e-5)
    values = torch.full((1, 2, 12), float("nan"), dtype=torch.float16)
    weights = torch.zeros_like(values)
    assert weighted_action_reduce(values, weights).item() == 0.0
    assert weighted_action_reduce_per_sample(values, weights).item() == 0.0
    residual = torch.tensor(1e-2, dtype=torch.bfloat16)
    assert pseudo_huber(residual, 1.0).item() == pytest.approx(5e-5, rel=0.01)
