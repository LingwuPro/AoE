from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from fastwam.models.wan22.fastwam import FastWAM
from scipy.spatial.transform import Rotation

from aoe_guided_fastwam.canonical import (
    CameraCalibration,
    canonicalize_anchor_sequence,
    rotation_6d_to_matrix,
)
from aoe_guided_fastwam.dataset import NATIVE_SAMPLE_KEYS, confidence_domain, native_sample_view
from aoe_guided_fastwam.domains import fastwam_robotwin_domain
from aoe_guided_fastwam.model import AoEGuidedFastWAM
from aoe_guided_fastwam.trainer import backward_with_isolated_action_auxiliary


# Input is a tool path; output is its importable module without changing package layout.
def load_tool_module(path: Path):
    """Load one repository tool for isolated behavior tests."""
    spec = importlib.util.spec_from_file_location(path.stem, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load tool module: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Input is none; output is a native-plus-sidecar batch with differentiable native tensors.
def make_sample() -> dict[str, Any]:
    action = torch.randn(2, 32, 7, requires_grad=True)
    video = torch.randn(2, 3, 9, 16, 32, requires_grad=True)
    return {
        "video": video,
        "action": action,
        "proprio": torch.randn(2, 32, 8),
        "prompt": ["a", "b"],
        "image_is_pad": torch.zeros(2, 9, dtype=torch.bool),
        "action_is_pad": torch.zeros(2, 32, dtype=torch.bool),
        "proprio_is_pad": torch.zeros(2, 32, dtype=torch.bool),
        "context": torch.randn(2, 128, 4096),
        "context_mask": torch.ones(2, 128, dtype=torch.bool),
        "aoe_action": torch.randn(2, 8, 2, 12),
        "aoe_state": torch.randn(2, 8, 18),
        "aoe_arm_mask": torch.ones(2, 8, 2),
    }


# Input is none; output verifies AoE fields cannot replace any official field.
def test_native_sample_view_preserves_tensor_identity() -> None:
    sample = make_sample()
    native = native_sample_view(sample)
    assert set(native) == set(NATIVE_SAMPLE_KEYS)
    for key, value in native.items():
        assert value is sample[key]
    assert not any(key.startswith("aoe_") for key in native)


# Input is geometry-domain metadata; output verifies exact teacher calibration keys.
def test_confidence_domain_matches_frozen_teacher_table() -> None:
    assert confidence_domain("libero", "libero_spatial") == "libero"
    assert confidence_domain("libero", "libero_object") == "libero"
    assert confidence_domain("robotwin", "robotwin_clean") == "robotwin_clean"
    assert confidence_domain("robotwin", "robotwin_random") == "robotwin_random"


# Input is a released FastWAM episode index; output verifies each task's clean/randomized split boundary.
def test_fastwam_robotwin_merged_domain_boundaries() -> None:
    assert fastwam_robotwin_domain(0) == "robotwin_clean"
    assert fastwam_robotwin_domain(49) == "robotwin_clean"
    assert fastwam_robotwin_domain(50) == "robotwin_random"
    assert fastwam_robotwin_domain(549) == "robotwin_random"
    assert fastwam_robotwin_domain(550) == "robotwin_clean"
    assert fastwam_robotwin_domain(600) == "robotwin_random"


# Input is an official augmented repository name; output verifies full-task discovery.
def test_official_robotwin_augmented_task_name() -> None:
    """Strip the augmented collection suffix before task filtering."""
    module = load_tool_module(Path(__file__).parents[1] / "tools" / "collect_geometry.py")
    repo = Path("collection/adjust_bottle-aloha-agilex_randomized_500-1000")
    assert module.robotwin_task_name(repo) == "adjust_bottle"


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


# Input is a disabled lightweight model; output verifies exact official loss and gradient delegation.
def test_auxiliary_zero_delegates_exact_native_loss(monkeypatch: Any) -> None:
    sample = make_sample()
    baseline_action = sample["action"].detach().clone().requires_grad_(True)
    baseline_video = sample["video"].detach().clone().requires_grad_(True)
    baseline_loss = baseline_action.square().mean() + baseline_video.square().mean()
    baseline_loss.backward()
    observed: dict[str, Any] = {}

    def native_loss(_model: FastWAM, native: dict[str, Any], tiled: bool = False):
        observed["sample"] = native
        observed["tiled"] = tiled
        loss = native["action"].square().mean() + native["video"].square().mean()
        return loss, {"loss_video": 1.0, "loss_action": 2.0}

    monkeypatch.setattr(FastWAM, "training_loss", native_loss)
    model = AoEGuidedFastWAM.__new__(AoEGuidedFastWAM)
    torch.nn.Module.__init__(model)
    model._aoe_training_state = None
    model.aoe_active = False
    loss, metrics = model.training_loss(sample, tiled=True)
    expected = sample["action"].square().mean() + sample["video"].square().mean()
    assert torch.equal(loss, expected)
    assert metrics == {"loss_video": 1.0, "loss_action": 2.0}
    assert observed["tiled"] is True
    for key, value in observed["sample"].items():
        assert value is sample[key]
    loss.backward()
    assert torch.equal(sample["action"].grad, baseline_action.grad)
    assert torch.equal(sample["video"].grad, baseline_video.grad)


# Input is coupled native/auxiliary losses; output verifies auxiliary gradients cannot alter action parameters.
def test_auxiliary_backward_isolates_action_parameters() -> None:
    video_parameter = torch.nn.Parameter(torch.tensor(2.0))
    action_parameter = torch.nn.Parameter(torch.tensor(3.0))
    native_loss = video_parameter.square() + action_parameter.square()
    auxiliary_loss = 5.0 * video_parameter + 7.0 * action_parameter
    backward_calls = 0

    def backward(loss: torch.Tensor, **backward_kwargs: Any) -> None:
        nonlocal backward_calls
        backward_calls += 1
        loss.backward(**backward_kwargs)

    backward_with_isolated_action_auxiliary(
        native_loss,
        auxiliary_loss,
        [action_parameter],
        backward,
        auxiliary_scale=2.0,
    )
    assert backward_calls == 2
    assert torch.equal(video_parameter.grad, torch.tensor(14.0))
    assert torch.equal(action_parameter.grad, torch.tensor(6.0))


# Input is native loss without auxiliary state; output verifies one exact backward delegation.
def test_native_backward_without_auxiliary_delegates_once() -> None:
    parameter = torch.nn.Parameter(torch.tensor(2.0))
    backward_calls = 0

    def backward(loss: torch.Tensor, **backward_kwargs: Any) -> None:
        nonlocal backward_calls
        backward_calls += 1
        loss.backward(**backward_kwargs)

    backward_with_isolated_action_auxiliary(
        parameter.square(),
        None,
        [parameter],
        backward,
        auxiliary_scale=1.0,
    )
    assert backward_calls == 1
    assert torch.equal(parameter.grad, torch.tensor(4.0))


# Input is an active lightweight model; output keeps native loss visible and queues auxiliary loss once.
def test_active_training_loss_queues_auxiliary_without_merging(monkeypatch: Any) -> None:
    model = AoEGuidedFastWAM.__new__(AoEGuidedFastWAM)
    torch.nn.Module.__init__(model)
    model._aoe_training_state = None
    model._aoe_pending_auxiliary = None
    model.aoe_active = True
    native_loss = torch.tensor(2.0, requires_grad=True)
    auxiliary_loss = torch.tensor(3.0, requires_grad=True)

    def components(_sample: dict[str, Any], tiled: bool = False):
        assert tiled
        return native_loss, auxiliary_loss, {"loss_video": 2.0}

    monkeypatch.setattr(model, "training_loss_components", components)
    observed_loss, metrics = model.training_loss({}, tiled=True)
    assert observed_loss is native_loss
    assert metrics == {"loss_video": 2.0}
    assert model.take_auxiliary_proxy() is auxiliary_loss
    assert model.take_auxiliary_proxy() is None


# Input is official sequence lengths; output verifies video queries cannot consume action tokens.
def test_official_attention_mask_blocks_action_to_video_dependency() -> None:
    class VideoExpert:
        # Inputs are video mask dimensions; output is a fully visible video-only mask.
        def build_video_to_video_mask(self, video_seq_len: int, video_tokens_per_frame: int, device: torch.device):
            del video_tokens_per_frame
            return torch.ones(video_seq_len, video_seq_len, dtype=torch.bool, device=device)

    model = FastWAM.__new__(FastWAM)
    torch.nn.Module.__init__(model)
    model.video_expert = VideoExpert()
    mask = model._build_mot_attention_mask(12, 4, 3, torch.device("cpu"))
    assert not bool(mask[:12, 12:].any())
    assert bool(mask[12:, :3].all())
    assert not bool(mask[12:, 3:12].any())


# Input is noisy flow state; output verifies exact official x0 recovery and fixed first latent.
def test_predicted_clean_latent_uses_official_flow_convention() -> None:
    model = AoEGuidedFastWAM.__new__(AoEGuidedFastWAM)
    torch.nn.Module.__init__(model)
    model.train_video_scheduler = SimpleNamespace(num_train_timesteps=1000)
    clean = torch.randn(2, 4, 3, 2, 2)
    velocity = torch.randn_like(clean)
    timestep = torch.tensor([250.0, 750.0])
    sigma = timestep.view(2, 1, 1, 1, 1) / 1000.0
    noisy = clean + sigma * velocity
    model._aoe_capture = (noisy, velocity, timestep)
    recovered = model._predicted_clean_latent()
    assert torch.equal(recovered[:, :, :1], noisy[:, :, :1])
    assert torch.allclose(recovered[:, :, 1:], clean[:, :, 1:], atol=1e-6)
