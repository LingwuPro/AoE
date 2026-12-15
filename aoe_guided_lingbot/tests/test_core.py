"""Core numerical and gradient contracts for AoE-guided training."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from scipy.spatial.transform import Rotation
from torch import nn
from torch.nn.attention.flex_attention import create_block_mask
from wan_va.modules.model import FlexAttnFunc

from aoe_guided_lingbot.action_flow import recover_clean_action, sample_action_flow
from aoe_guided_lingbot.all_time_auxiliary import all_time_auxiliary_proxy
from aoe_guided_lingbot.canonical import (
    CameraCalibration,
    canonicalize_anchor_sequence,
    rotation_6d_to_matrix,
    transform_uv,
)
from aoe_guided_lingbot.checkpointing import checkpointed_tensor_call
from aoe_guided_lingbot.clean_estimator import lingbot_clean_from_velocity
from aoe_guided_lingbot.confidence import ConfidenceConfig, FrozenConfidenceTable, online_confidence
from aoe_guided_lingbot.dataset import AlignedLingBotDataset, repository_key
from aoe_guided_lingbot.lingbot_performance import (
    BalancedDistributedSampler,
    build_cached_self_mask,
    cross_sdpa_forward,
)
from aoe_guided_lingbot.lingbot_trainer import (
    AoEGuidedLingBotTrainer,
    native_training_batch,
    restore_action_gradients,
    should_apply_auxiliary,
    snapshot_action_gradients,
)
from aoe_guided_lingbot.losses import ActionConsistencyConfig, AoEActionConsistencyLoss, weighted_action_reduce
from aoe_guided_lingbot.pair_dataset import CanonicalPairDataset
from aoe_guided_lingbot.roi import build_roi_weight


# Input is a tool path; output is its importable module without changing package layout.
def load_tool_module(path: Path):
    """Load one repository tool for isolated behavior tests."""
    spec = importlib.util.spec_from_file_location(path.stem, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load tool module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class DummyTeacher(nn.Module):
    # Inputs match the AoE teacher contract; output is image-conditioned velocity [B,2,12].
    def predict_action_velocity(
        self,
        start_image: torch.Tensor,
        end_image: torch.Tensor,
        state: torch.Tensor,
        noisy_action: torch.Tensor,
        action_tau: torch.Tensor,
    ) -> torch.Tensor:
        """Return a differentiable statistic with the required output shape."""
        del start_image, state, noisy_action, action_tau
        value = end_image.mean(dim=(1, 2, 3), keepdim=False)
        return value[:, None, None].expand(-1, 2, 12)


class DummyVAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(latents_mean=[0.0, 0.0], latents_std=[1.0, 1.0], z_dim=2)
        self.decode_calls = 0

    @property
    def dtype(self) -> torch.dtype:
        """Return the dummy decoder parameter dtype."""
        return torch.float32

    # Input is latent [B,2,F,H,W]; output is a differentiable tuple with the same shape.
    def decode(self, latent: torch.Tensor, return_dict: bool = False) -> tuple[torch.Tensor]:
        """Provide a nonlinear decode graph whose recomputation is observable."""
        del return_dict
        self.decode_calls += 1
        return (latent.sin(),)


class DummyCausalDecoder(nn.Module):
    # Inputs are one latent frame and one cache; output is one/four RGB frames plus an updated cache.
    def forward(
        self,
        value: torch.Tensor,
        feat_cache: list[torch.Tensor | None],
        feat_idx: list[int],
        first_chunk: bool = False,
    ) -> torch.Tensor:
        """Mimic Wan's first-frame/remaining-frame temporal expansion."""
        previous = torch.zeros_like(value) if feat_cache[0] is None else feat_cache[0]
        output = value + previous
        feat_cache[0] = value.clone()
        feat_idx[0] += 1
        return output.repeat(1, 1, 1 if first_chunk else 4, 1, 1)


class DummyStreamingVAE(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            latents_mean=[0.0, 0.0, 0.0],
            latents_std=[1.0, 1.0, 1.0],
            z_dim=3,
            patch_size=None,
        )
        self.post_quant_conv = nn.Identity()
        self.decoder = DummyCausalDecoder()
        self._conv_num = 1

    @property
    def dtype(self) -> torch.dtype:
        """Return the dummy decoder parameter dtype."""
        return torch.float32

    # Input is none; output preserves the one-entry explicit test cache contract.
    def clear_cache(self) -> None:
        """Match the Wan VAE cache-reset API used by the trainer."""


# Input is none; output verifies exact clean-action recovery.
def test_action_flow_round_trip() -> None:
    """Recover the original clean action for arbitrary common noise/tau."""
    action = torch.randn(4, 2, 12)
    flow = sample_action_flow(action)
    recovered = recover_clean_action(flow.noisy_action, flow.target_velocity, flow.action_tau)
    torch.testing.assert_close(recovered, action)


# Input is none; output verifies LingBot's native clean-latent formula.
def test_lingbot_clean_round_trip() -> None:
    """Recover x0 from x_sigma and v=noise-x0."""
    clean = torch.randn(2, 4, 3, 5, 5)
    noise = torch.randn_like(clean)
    sigma = torch.tensor([[0.2, 0.5, 0.8], [0.1, 0.4, 0.9]])
    sigma_view = sigma[:, None, :, None, None]
    noisy = (1.0 - sigma_view) * clean + sigma_view * noise
    recovered = lingbot_clean_from_velocity(noisy, noise - clean, sigma)
    torch.testing.assert_close(recovered, clean)


# Input is none; output verifies aoe fields cannot replace any official LingBot input or target.
def test_native_training_batch_is_identity_view() -> None:
    """Select only native keys while retaining their exact tensor objects."""
    batch = {
        "latents": torch.randn(1),
        "actions": torch.randn(1),
        "actions_mask": torch.ones(1, dtype=torch.bool),
        "text_emb": torch.randn(1),
        "aoe_action": torch.full((1,), 99.0),
    }
    native = native_training_batch(batch)
    assert tuple(native) == ("latents", "actions", "actions_mask", "text_emb")
    assert all(native[key] is batch[key] for key in native)


# Input is none; output verifies canonicalized 14D source repositories are rejected as native LingBot data.
def test_robotwin_native_schema_requires_official_state_and_action() -> None:
    """Accept only the official 16D EEF state/action contract."""
    dataset = AlignedLingBotDataset.__new__(AlignedLingBotDataset)
    dataset.benchmark = "robotwin"
    official = SimpleNamespace(
        repo_id="official",
        meta=SimpleNamespace(info={"features": {"observation.state": {"shape": [16]}, "action": {"shape": [16]}}}),
    )
    dataset._validate_native_schema(official)
    contaminated = SimpleNamespace(
        repo_id="converted",
        meta=SimpleNamespace(info={"features": {"observation.state": {"shape": [14]}, "action": {"shape": [16]}}}),
    )
    with pytest.raises(ValueError, match="official EEF dataset"):
        dataset._validate_native_schema(contaminated)


# Input is synthetic official WXYZ state [T,16]; output verifies RoboTwin gripper-frame geometry.
def test_robotwin_eef_state_uses_wxyz_and_environment_frame() -> None:
    """Reorder quaternions and apply the same orientation/offset transform as the environment."""
    module = load_tool_module(Path(__file__).parents[1] / "tools" / "collect_geometry.py")
    link_rotation = Rotation.from_euler(
        "xyz",
        [[0.1, -0.2, 0.3], [-0.4, 0.5, 0.2], [0.3, 0.1, -0.6], [-0.2, -0.3, 0.4]],
    ).as_matrix().reshape(2, 2, 3, 3)
    quaternion_xyzw = Rotation.from_matrix(link_rotation.reshape(-1, 3, 3)).as_quat().reshape(2, 2, 4)
    quaternion_wxyz = quaternion_xyzw[..., [3, 0, 1, 2]]
    link_position = np.asarray(
        [[[0.2, -0.3, 0.5], [0.4, 0.1, 0.7]], [[0.25, -0.2, 0.55], [0.45, 0.2, 0.75]]]
    )
    state = np.zeros((2, 16), dtype=np.float32)
    state[:, :3] = link_position[:, 0]
    state[:, 3:7] = quaternion_wxyz[:, 0]
    state[:, 7] = [0.1, 0.2]
    state[:, 8:11] = link_position[:, 1]
    state[:, 11:15] = quaternion_wxyz[:, 1]
    state[:, 15] = [0.3, 0.4]
    config = {
        "global_trans_matrix": [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]],
        "delta_matrix": Rotation.from_euler("x", 0.2).as_matrix().tolist(),
        "gripper_bias": 0.14,
    }
    position, rotation, grip = module.robotwin_eef_state_arrays(state, config)
    frame_rotation = np.asarray(config["global_trans_matrix"]) @ np.asarray(config["delta_matrix"])
    expected_rotation = link_rotation @ frame_rotation
    expected_position = link_position + np.einsum(
        "...ij,j->...i", expected_rotation, np.asarray([0.02, 0.0, 0.0])
    )
    np.testing.assert_allclose(rotation, expected_rotation, atol=1e-6)
    np.testing.assert_allclose(position, expected_position, atol=1e-6)
    np.testing.assert_allclose(grip, state[:, [7, 15]], atol=0.0)


# Input is a multi-step absolute pose sequence; output verifies every delta uses frame zero.
def test_canonical_rotation_chunk_uses_fixed_anchor() -> None:
    """Decode every waypoint against the prediction-time pose instead of accumulating deltas."""
    rotations = torch.from_numpy(
        Rotation.from_euler(
            "xyz",
            [[0.2, -0.1, 0.3], [0.4, 0.0, -0.2], [-0.3, 0.5, 0.1], [0.6, -0.4, 0.2]],
        ).as_matrix()
    ).float()
    rotations = rotations[:, None].expand(-1, 2, -1, -1).contiguous()
    positions = torch.zeros(4, 2, 3)
    positions[..., 2] = 1.0
    calibration = CameraCalibration(torch.eye(3), torch.eye(4), 64, 64)
    action, _, mask = canonicalize_anchor_sequence(
        positions,
        rotations,
        torch.zeros(4, 2),
        calibration,
        torch.ones(4, 2),
    )
    decoded = rotation_6d_to_matrix(action[..., 5:11])
    reconstructed = decoded @ rotations[:1]
    torch.testing.assert_close(reconstructed, rotations[1:], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(mask, torch.ones_like(mask))


# Input is none; output verifies auxiliary gradients cannot alter action-exclusive parameters.
def test_auxiliary_gradient_is_removed_from_action_branch() -> None:
    """Keep native action gradients exact while retaining auxiliary gradients on shared video weights."""
    class SharedModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.shared = nn.Linear(1, 1, bias=False)
            self.action_embedder = nn.Linear(1, 1, bias=False)

    model = SharedModel()
    reference = SharedModel()
    reference.load_state_dict(model.state_dict())
    value = torch.ones(1, 1)

    reference_latent = reference.action_embedder(value) + reference.shared(value)
    reference_native_loss = reference.action_embedder(value).sum() + reference.shared(value).sum()
    reference_native_loss.backward(retain_graph=True)
    reference_snapshots = snapshot_action_gradients(reference)
    reference_latent.square().sum().backward()
    restore_action_gradients(reference_snapshots)

    latent = model.action_embedder(value) + model.shared(value)
    auxiliary_proxy = latent.square().sum()
    latent_gradient = torch.autograd.grad(auxiliary_proxy, latent)[0]
    native_loss = model.action_embedder(value).sum() + model.shared(value).sum()
    native_loss.backward(retain_graph=True)
    snapshots = snapshot_action_gradients(model)
    latent.backward(latent_gradient)
    restore_action_gradients(snapshots)
    torch.testing.assert_close(model.action_embedder.weight.grad, reference.action_embedder.weight.grad)
    torch.testing.assert_close(model.shared.weight.grad, reference.shared.weight.grad)


# Input is none; output verifies geometry keys survive fresh output repository roots.
def test_lingbot_repository_keys_match_source_and_output() -> None:
    """Match benchmark repositories without depending on their absolute parent paths."""
    assert repository_key("/source/Clean/task_a", "robotwin") == repository_key(
        "/output/Clean/task_a", "robotwin"
    )
    assert repository_key("/source/libero_10_repo", "libero") == repository_key(
        "/output/libero_10_repo", "libero"
    )


# Input is official clean and augmented repository names; output verifies their shared task identifiers.
def test_official_robotwin_repository_task_id() -> None:
    """Recognize every naming convention used by the official LingBot dataset."""
    tools_root = Path(__file__).parents[1] / "tools"
    downloader = load_tool_module(tools_root / "download_official_robotwin.py")
    assert downloader.repository_task_id("collection/adjust_bottle-demo_clean_collect_200-50") == "adjust_bottle"
    assert downloader.repository_task_id("collection/put_bottles_dustbin-piper_clean_50-50") == "put_bottles_dustbin"
    assert downloader.repository_task_id("collection/adjust_bottle-aloha-agilex_randomized_500-1000") == "adjust_bottle"
    assert downloader.repository_task_id("collection/scan_object") == "scan_object"
    augmented = Path("collection/adjust_bottle-aloha-agilex_randomized_500-1000")
    for tool_name in ("collect_geometry.py", "prepare_lingbot_data.py"):
        module = load_tool_module(tools_root / tool_name)
        assert module.robotwin_task_name(augmented) == "adjust_bottle"


# Input is none; output verifies identity match and generated-image gradient.
def test_match_identity_and_image_gradient() -> None:
    """Identity frames produce zero match; changed predicted frames backpropagate."""
    config = ConfidenceConfig(
        action_tau_bins=(0.0, 0.5, 1.0),
        c_min=0.05,
        z_max=4.0,
        temperatures={name: 1.0 for name in ("start_uv", "end_uv", "dz", "rotation", "grip")},
        tolerances={name: 1.0 for name in ("start_uv", "end_uv", "dz", "rotation", "grip")},
        shrink_count=2,
    )
    values = torch.ones(2, 12).tolist()
    table = FrozenConfidenceTable(config, {"domain:0": values, "domain:1": values}, values)
    loss_module = AoEActionConsistencyLoss(DummyTeacher(), table, ActionConsistencyConfig(lambda_gt=0.0))
    start = torch.rand(2, 3, 8, 8)
    future = torch.rand(2, 3, 8, 8)
    action = torch.randn(2, 2, 12)
    state = torch.randn(2, 18)
    mask = torch.ones(2, 2)
    identity = loss_module(start, future, future, state, action, mask, ["domain", "domain"])
    torch.testing.assert_close(identity.loss_match, torch.zeros_like(identity.loss_match))
    predicted = (future + 0.1).detach().requires_grad_(True)
    changed = loss_module(start, predicted, future, state, action, mask, ["domain", "domain"])
    changed.loss_match.backward()
    assert predicted.grad is not None
    assert torch.isfinite(predicted.grad).all()
    assert predicted.grad.abs().sum() > 0


# Input is none; output verifies unsupervised arms cannot enter the denominator.
def test_arm_mask_reduction() -> None:
    """Ignore arbitrary residuals from an absent second arm."""
    values = torch.tensor([[[1.0], [1000.0]]])
    weights = torch.tensor([[[1.0], [0.0]]])
    torch.testing.assert_close(weighted_action_reduce(values, weights), torch.tensor(1.0))


# Input is none; output verifies confidence bounds and monotonicity.
def test_online_confidence_monotonic() -> None:
    """Larger GT-reference residuals must never increase confidence."""
    target = torch.zeros(1, 2, 12)
    tolerance = torch.ones(1, 1, 12)
    low = online_confidence(torch.full_like(target, 0.1), target, tolerance, 0.05, 4.0)
    high = online_confidence(torch.full_like(target, 2.0), target, tolerance, 0.05, 4.0)
    assert torch.all(high <= low)
    assert float(high.min()) >= 0.05 and float(low.max()) <= 1.0


# Input is none; output verifies ROI normalization and UV transformation.
def test_roi_and_uv_transform() -> None:
    """Keep ROI mean one and transform UV under crop/resize/flip."""
    action = torch.zeros(1, 2, 12)
    action[..., 2:4] = 0.5
    roi = build_roi_weight(action, torch.ones(1, 2), 32, 32, alpha=4.0, sigma_px=3.0)
    torch.testing.assert_close(roi.weight.mean(), torch.tensor(1.0))
    uv = torch.tensor([[0.5, 0.5]])
    transformed = transform_uv(uv, (100, 200), (50, 50), crop_xywh=(50, 0, 100, 100), horizontal_flip=True)
    torch.testing.assert_close(transformed, torch.tensor([[-1.0, 0.5]]), atol=0.02, rtol=0.0)


# Input is none; output verifies exact first-order VJP proxy equivalence.
def test_vjp_proxy_matches_direct_gradient() -> None:
    """Match direct and detached-VJP gradients on a small latent graph."""
    weight_direct = torch.randn(4, 4, requires_grad=True)
    source = torch.randn(2, 4)
    latent_direct = source @ weight_direct
    direct_loss = latent_direct.sin().square().mean()
    direct_gradient = torch.autograd.grad(direct_loss, weight_direct)[0]
    weight_proxy = weight_direct.detach().clone().requires_grad_(True)
    latent_proxy = source @ weight_proxy
    leaf = latent_proxy.detach().requires_grad_(True)
    leaf_loss = leaf.sin().square().mean()
    latent_gradient = torch.autograd.grad(leaf_loss, leaf)[0]
    proxy = (latent_proxy * latent_gradient.detach()).sum()
    proxy_gradient = torch.autograd.grad(proxy, weight_proxy)[0]
    torch.testing.assert_close(proxy_gradient, direct_gradient)


# Input is none; output verifies every real future frame contributes an auxiliary image gradient.
def test_all_time_auxiliary_reaches_every_future() -> None:
    """Stream frozen-teacher VJPs without reducing supervision to one random pair."""
    config = ConfidenceConfig(
        action_tau_bins=(0.0, 0.5, 1.0),
        c_min=0.05,
        z_max=4.0,
        temperatures={name: 1.0 for name in ("start_uv", "end_uv", "dz", "rotation", "grip")},
        tolerances={name: 1.0 for name in ("start_uv", "end_uv", "dz", "rotation", "grip")},
        shrink_count=2,
    )
    values = torch.ones(2, 12).tolist()
    table = FrozenConfidenceTable(config, {"domain:0": values, "domain:1": values}, values)
    module = AoEActionConsistencyLoss(DummyTeacher(), table, ActionConsistencyConfig())
    predicted = torch.rand(1, 3, 3, 8, 8, requires_grad=True)
    start = torch.rand(1, 3, 8, 8)
    target = torch.rand(1, 3, 3, 8, 8)
    action = torch.randn(1, 3, 2, 12)
    state = torch.randn(1, 3, 18)
    mask = torch.ones(1, 3, 2)
    torch.manual_seed(7)
    output = all_time_auxiliary_proxy(
        module,
        start,
        predicted,
        target,
        action,
        state,
        mask,
        torch.tensor([3]),
        ["domain"],
        1.0,
        1.0,
        0.1,
        1.0,
        4.0,
        3.0,
        1,
    )
    gradient = torch.autograd.grad(output.proxy_loss, predicted)[0]
    assert output.pair_count == 3
    assert torch.all(gradient.abs().sum(dim=(1, 3, 4)) > 0)
    predicted_full = predicted.detach().clone().requires_grad_(True)
    torch.manual_seed(7)
    output_full = all_time_auxiliary_proxy(
        module,
        start,
        predicted_full,
        target,
        action,
        state,
        mask,
        torch.tensor([3]),
        ["domain"],
        1.0,
        1.0,
        0.1,
        1.0,
        4.0,
        3.0,
        3,
    )
    gradient_full = torch.autograd.grad(output_full.proxy_loss, predicted_full)[0]
    torch.testing.assert_close(output.proxy_loss, output_full.proxy_loss)
    torch.testing.assert_close(gradient, gradient_full)


# Input is none; output verifies both current and legacy LingBot server sources load.
def test_server_loader_accepts_valid_and_legacy_source(tmp_path: Path) -> None:
    """Avoid requiring a stale vendor syntax error while retaining compatibility with it."""
    project_root = Path(__file__).resolve().parents[1]
    loader = load_tool_module(project_root / "tools" / "launch_server.py")
    valid = tmp_path / "valid_server.py"
    valid.write_text("VALUE = 7\n", encoding="utf-8")
    assert loader.load_server_module(valid).VALUE == 7
    legacy = tmp_path / "legacy_server.py"
    legacy.write_text(
        "class Server:\n"
        "    def configure(self, flag, input_dict):\n"
        "        if flag:\n"
        "            input_dict['grid_id'] = 1\n"
        "        else:\n"
        "        else:\n"
        "            input_dict['grid_id'] = 2\n",
        encoding="utf-8",
    )
    server = loader.load_server_module(legacy).Server()
    payload: dict[str, int] = {}
    server.configure(False, payload)
    assert payload["grid_id"] == 2


# Input is none; output verifies task and episode identities cannot alias across RoboTwin repositories.
def test_alignment_split_uses_stable_composite_keys() -> None:
    """Keep paraphrases in one task while separating identical episode indices across repositories."""
    project_root = Path(__file__).resolve().parents[1]
    manifest = load_tool_module(project_root / "tools" / "build_alignment_manifest.py")
    rows = []
    for repo_id in ("/data/Clean/task_a", "/data/Randomized/task_a"):
        domain = "robotwin_clean" if "Clean" in repo_id else "robotwin_random"
        for episode_index in range(20):
            rows.append(
                {
                    "repo_id": repo_id,
                    "episode_id": f"{repo_id}:{episode_index}",
                    "episode_index": episode_index,
                    "task": f"paraphrase {episode_index}",
                    "task_id": f"{domain}:task_a",
                }
            )
    manifest.assign_splits(rows, seed=42, validation_fraction=0.05, test_fraction=0.05)
    for task_id in {row["task_id"] for row in rows}:
        splits = {row["split"] for row in rows if row["task_id"] == task_id}
        assert splits == {"train", "val", "test"}


# Input is none; output verifies fast manifest refresh derives repository-stable RoboTwin tasks.
def test_alignment_refresh_does_not_use_paraphrases_as_task_ids() -> None:
    """Re-split existing manifests without reopening image sidecars."""
    project_root = Path(__file__).resolve().parents[1]
    manifest = load_tool_module(project_root / "tools" / "build_alignment_manifest.py")
    rows = [
        {
            "repo_id": "/data/Clean/task_a",
            "episode_index": index,
            "task": f"paraphrase {index}",
            "domain": "robotwin_clean",
        }
        for index in range(20)
    ]
    refreshed = manifest.refresh_rows(rows, seed=42, validation_fraction=0.05, test_fraction=0.05)
    assert {row["task_id"] for row in refreshed} == {"robotwin_clean:task_a"}
    assert {row["episode_id"] for row in refreshed} == {f"/data/Clean/task_a:{index}" for index in range(20)}


# Input is none; output verifies checkpointed VAE decoding preserves latent gradients.
def test_checkpointed_vae_decode_recomputes_and_backpropagates() -> None:
    """Release decoder activations without breaking the exact generated-image gradient path."""
    vae = DummyVAE()
    latent = torch.randn(1, 2, 3, 4, 4, requires_grad=True)
    decoded = checkpointed_tensor_call(lambda value: vae.decode(value)[0], latent, enabled=True)
    decoded.square().mean().backward()
    assert latent.grad is not None
    assert torch.isfinite(latent.grad).all()
    assert vae.decode_calls == 2


# Input is a long clean latent and every future image VJP; output verifies bounded all-time VAE gradients.
def test_streaming_vae_vjp_reaches_every_latent_segment() -> None:
    """Cover all future frames without constructing one full-video decoder graph."""
    trainer = AoEGuidedLingBotTrainer.__new__(AoEGuidedLingBotTrainer)
    trainer.vae = DummyStreamingVAE()
    trainer.config = SimpleNamespace(
        aoe_max_latent_frames=3,
        aoe_vae_checkpoint=True,
        aoe_benchmark="libero",
    )
    clean = torch.randn(1, 3, 12, 2, 4)
    image_gradient = torch.ones(1, 3, 44, 2, 2)
    gradient = trainer._streaming_vae_vjp(clean, image_gradient)
    assert gradient.shape == clean.shape
    assert torch.isfinite(gradient).all()
    assert torch.all(gradient.abs().sum(dim=(0, 1, 3, 4)) > 0)


# Input is none; output verifies pair-weighted traversal loads each contiguous episode sidecar once.
def test_pair_dataset_caches_sequential_native_sidecar(tmp_path: Path, monkeypatch) -> None:
    """Make full-pair calibration representative without repeated large sidecar reads."""
    sidecar_path = tmp_path / "episode.pt"
    torch.save(
        {
            "canonical_action": torch.zeros(12, 2, 12),
            "arm_mask": torch.ones(12, 2),
            "state": torch.zeros(12, 18),
            "start_image": torch.zeros(3, 8, 8),
            "future_image": torch.zeros(12, 3, 8, 8),
        },
        sidecar_path,
    )
    manifest_path = tmp_path / "alignment.jsonl"
    manifest_path.write_text(
        '{"profile":"lingbot_native","split":"val","domain":"libero","start_frame":0,'
        f'"end_frame":13,"sidecar_path":"{sidecar_path}","task":"task","episode_id":"episode"}}\n',
        encoding="utf-8",
    )
    calls = 0
    original_load = torch.load

    def counted_load(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original_load(*args, **kwargs)

    monkeypatch.setattr(torch, "load", counted_load)
    dataset = CanonicalPairDataset(manifest_path, "val")
    assert len(dataset) == 12
    dataset[0]
    dataset[1]
    assert calls == 1


# Input is none; output verifies the eager cached mask is block-identical to LingBot's original mask.
def test_cached_self_mask_matches_original_lingbot_mask() -> None:
    """Remove repeated compilation without changing any causal/window attention block."""
    latent_shape = (1, 48, 8, 8, 16)
    action_shape = (1, 30, 8, 4, 1)
    patch_size = (1, 2, 2)
    chunk_size = 3
    window_size = 11
    latent_tokens = 8 * 4 * 8
    action_tokens = 8 * 4
    total_length = 2 * latent_tokens + 2 * action_tokens
    padded_length = (-total_length) % 128
    sequence_ids = torch.cat(
        [torch.zeros(latent_tokens, dtype=torch.long)] * 2
        + [torch.zeros(action_tokens, dtype=torch.long)] * 2
    )
    latent_frame_ids = torch.arange(8).view(-1, 1, 1).expand(-1, 4, 8).flatten()
    action_frame_ids = torch.arange(8).view(-1, 1, 1).expand(-1, 4, 1).flatten()
    frame_ids = torch.cat(
        [latent_frame_ids.div(chunk_size, rounding_mode="floor") * 2] * 2
        + [action_frame_ids.div(chunk_size, rounding_mode="floor") * 2 + 1] * 2
    )
    noise_ids = torch.cat(
        (
            torch.zeros_like(latent_frame_ids),
            torch.ones_like(latent_frame_ids),
            torch.zeros_like(action_frame_ids),
            torch.ones_like(action_frame_ids),
        )
    )
    sequence_ids = F.pad(sequence_ids, (0, padded_length), value=-1)
    frame_ids = F.pad(frame_ids, (0, padded_length), value=-1)
    noise_ids = F.pad(noise_ids, (0, padded_length), value=-1)
    original_mod = FlexAttnFunc._get_mask_mod(sequence_ids, frame_ids, noise_ids, window_size)
    original = create_block_mask(
        original_mod,
        1,
        1,
        sequence_ids.numel(),
        sequence_ids.numel(),
        device="cpu",
        BLOCK_SIZE=128,
    )
    optimized = build_cached_self_mask(
        latent_shape,
        action_shape,
        padded_length,
        chunk_size,
        window_size,
        patch_size,
        torch.device("cpu"),
    )
    torch.testing.assert_close(optimized.to_dense(), original.to_dense())
    assert optimized is build_cached_self_mask(
        latent_shape,
        action_shape,
        padded_length,
        chunk_size,
        window_size,
        patch_size,
        torch.device("cpu"),
    )


# Input is batch-one Q/K/V; output verifies optimized cross-attention equals native SDPA.
def test_batch_one_cross_sdpa_is_exact() -> None:
    """Use unmasked SDPA only where the original batch-one cross mask is entirely valid."""
    query = torch.randn(1, 13, 3, 8)
    key = torch.randn(1, 7, 3, 8)
    value = torch.randn(1, 7, 3, 8)
    expected = F.scaled_dot_product_attention(
        query.transpose(1, 2),
        key.transpose(1, 2),
        value.transpose(1, 2),
    ).transpose(1, 2)
    actual = cross_sdpa_forward(FlexAttnFunc(is_cross=True), query, key, value)
    torch.testing.assert_close(actual, expected)


# Input is none; output verifies rank balancing preserves all samples exactly once.
def test_balanced_sampler_preserves_epoch_samples() -> None:
    """Change only distributed order while retaining complete sample coverage."""
    class CostDataset:
        def __len__(self) -> int:
            return 8

        def estimate_sample_cost(self, index: int) -> float:
            return float((index + 1) ** 2)

    rank_zero = list(BalancedDistributedSampler(CostDataset(), 2, 0, 42, 2))
    rank_one = list(BalancedDistributedSampler(CostDataset(), 2, 1, 42, 2))
    assert len(rank_zero) == len(rank_one) == 4
    assert sorted(rank_zero + rank_one) == list(range(8))


# Input is none; output verifies sparse auxiliary scheduling selects one synchronized global batch.
def test_sparse_auxiliary_schedule() -> None:
    """Apply auxiliary supervision once per interval without changing native accumulation."""
    selected = [
        (step, micro_step)
        for step in range(8)
        for micro_step in range(2)
        if should_apply_auxiliary(step, micro_step, 2, 4)
    ]
    assert selected == [(3, 1), (7, 1)]



def test_server_artifact_path_rewrite(tmp_path: Path) -> None:
    project_root = Path(__file__).resolve().parents[1]
    loader = load_tool_module(project_root / "tools" / "launch_server.py")
    vendor = (project_root / "vendor/lingbot-va/wan_va/wan_va_server.py").read_text()
    start = vendor.index("        self.exp_name =")
    end = vendor.index("        torch.cuda.empty_cache()", start)
    source = tmp_path / "artifact_server.py"
    source.write_text("import os, time\nclass Server:\n    def create(self, prompt):\n" + vendor[start:end])
    server = loader.load_server_module(source).Server()
    server.save_root = tmp_path
    prompt = "../../unexpected/path"
    server.create(prompt)
    output = Path(server.exp_save_root)
    assert output.parent == tmp_path / "real"
    assert (output / "prompt.txt").read_text() == prompt
    source.write_text("class Server:\n    def create(self, prompt):\n        self.exp_name = prompt\n")
    with pytest.raises(RuntimeError, match="artifact path"):
        loader.load_server_module(source)
