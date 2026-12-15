"""Core numerical and gradient contracts for AoE-guided training."""

from __future__ import annotations

import importlib.util
import random
from contextlib import nullcontext
from pathlib import Path

import av
import numpy as np
import torch
from torch import nn

from aoe_guided_cosmos.action_flow import recover_clean_action, sample_action_flow
from aoe_guided_cosmos.alignment import COSMOS_PROFILE, cosmos_windows, resampled_frame_ids, sample_cosmos_alignment
from aoe_guided_cosmos.all_time_auxiliary import all_time_auxiliary_proxy
from aoe_guided_cosmos.canonical import transform_uv
from aoe_guided_cosmos.clean_estimator import lingbot_clean_from_velocity
from aoe_guided_cosmos.confidence import ConfidenceConfig, FrozenConfidenceTable, online_confidence
from aoe_guided_cosmos.differentiable_decode import decode_video_with_grad
from aoe_guided_cosmos.losses import ActionConsistencyConfig, AoEActionConsistencyLoss, weighted_action_reduce
from aoe_guided_cosmos.roi import build_roi_weight
from aoe_guided_cosmos.video_loss import reduce_real_video_loss


# Input is a tool path; output is an importable module without changing the source package layout.
def load_tool_module(path: Path):
    """Load one repository tool for isolated behavior tests."""
    spec = importlib.util.spec_from_file_location(path.stem, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load tool module: {path}")
    module = importlib.util.module_from_spec(spec)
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


class DummyVideoDecoder:
    # Inputs are normalized latents [B,C,T,H,W] and scale; output is a decoded tensor of equal shape.
    def decode(self, latent: torch.Tensor, scale: list[torch.Tensor]) -> torch.Tensor:
        """Expose a differentiable stand-in for the frozen Cosmos VAE decoder."""
        del scale
        return latent * 3.0


class DummyTokenizerWrapper:
    # Input is none; output is the nested state used by TokenizerInterface.
    def __init__(self) -> None:
        """Match the normalization and inference-wrapper attributes used by Cosmos."""
        self.model = DummyVideoDecoder()
        self.img_mean = torch.zeros(1, 1, 1, 1, 1)
        self.img_std = torch.ones(1, 1, 1, 1, 1)
        self.video_mean = torch.zeros(1, 1, 4, 1, 1)
        self.video_std = torch.full((1, 1, 4, 1, 1), 2.0)
        self.context = nullcontext()
        self.is_amp = False
        self.dtype = torch.float32
        self.scale = [torch.zeros(1), torch.ones(1)]

    # Input is a latent [B,C,T,H,W]; output imitates the native detached inference path.
    @torch.no_grad()
    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        """Make accidental use of the inference wrapper fail the gradient assertion."""
        return self.model.decode(latent, self.scale)


class DummyTokenizer:
    # Input is none; output is a tokenizer with the native nested VAE wrapper.
    def __init__(self) -> None:
        """Provide the TokenizerInterface surface needed by the project decoder."""
        self.model = DummyTokenizerWrapper()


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


# Input is none; output verifies source videos and robot states share the GR1 16 FPS clock.
def test_cosmos_resampling_indices() -> None:
    """Use exact nearest timestamps for both 20 FPS LIBERO and 15 FPS RoboTwin."""
    libero = resampled_frame_ids(9, 20.0, 16.0)
    robotwin = resampled_frame_ids(10, 15.0, 16.0)
    torch.testing.assert_close(torch.from_numpy(libero), torch.tensor([0, 1, 3, 4, 5, 6, 8]))
    torch.testing.assert_close(torch.from_numpy(robotwin), torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 8, 8]))


# Input is none; output proves the project decoder bypasses native no-grad inference.
def test_cosmos_decode_preserves_latent_gradient() -> None:
    """Keep a nonzero gradient from decoded video pixels to Cosmos x0 latents."""
    latent = torch.randn(1, 1, 4, 2, 2, requires_grad=True)
    decoded = decode_video_with_grad(DummyTokenizer(), latent, use_checkpoint=True)
    gradient = torch.autograd.grad(decoded.square().mean(), latent)[0]
    assert decoded.requires_grad
    assert torch.isfinite(gradient).all()
    assert gradient.abs().sum() > 0


# Input is none; output verifies that short episodes use real pairs and padding-only latents have zero weight.
def test_short_cosmos_episode_alignment_and_loss_mask() -> None:
    """Keep every real frame while excluding repeated-tail-only latent targets."""
    item = sample_cosmos_alignment("short", 38, 16.0, "libero", "task", "train", random.Random(0))
    assert item.valid_frames == 38
    assert item.clip_end - item.clip_start == COSMOS_PROFILE.source_frames
    assert item.end_frame < item.valid_frames
    loss = torch.ones(1, 2, 24, 3, 4)
    loss[:, :, 11:] = 1000.0
    reduced, valid_latent_frames = reduce_real_video_loss(loss, torch.tensor([38]), 4, "mean")
    torch.testing.assert_close(valid_latent_frames, torch.tensor([11]))
    torch.testing.assert_close(reduced, torch.tensor(1.0))


# Input is none; output verifies CP shards jointly equal the global masked mean.
def test_short_cosmos_loss_mask_with_context_parallelism() -> None:
    """Use global temporal offsets and compensate context-parallel gradient averaging."""
    global_loss = torch.ones(1, 2, 24, 3, 4)
    global_loss[:, :, 11:] = 1000.0
    for cp_size in (4, 8):
        local_frames = global_loss.shape[2] // cp_size
        local_losses = []
        for cp_rank in range(cp_size):
            local = global_loss[:, :, cp_rank * local_frames : (cp_rank + 1) * local_frames]
            reduced, valid_latent_frames = reduce_real_video_loss(
                local, torch.tensor([38]), 4, "mean", cp_rank=cp_rank, cp_size=cp_size
            )
            local_losses.append(reduced)
            torch.testing.assert_close(valid_latent_frames, torch.tensor([11]))
        torch.testing.assert_close(torch.stack(local_losses).mean(), torch.tensor(1.0))
        assert all(loss.item() == 0.0 for loss in local_losses[(11 + local_frames - 1) // local_frames :])


# Input is none; output verifies continuous Cosmos windows cover every transition exactly once.
def test_cosmos_windows_cover_all_transitions() -> None:
    """Reuse each boundary endpoint as the next window anchor without dropping time steps."""
    windows = cosmos_windows(250)
    assert windows == [(0, 93), (92, 93), (184, 66)]
    assert sum(valid_frames - 1 for _, valid_frames in windows) == 249


# Input is none; output verifies 15-to-16 FPS conversion emits repeated nearest-neighbor frames.
def test_resampled_video_supports_duplicate_source_frames(tmp_path: Path) -> None:
    """Encode every target timestamp even when upsampling selects one source frame twice."""
    source = tmp_path / "source.mp4"
    output = tmp_path / "output.mp4"
    with av.open(str(source), mode="w") as container:
        stream = container.add_stream("libx264", rate=15)
        stream.width = 16
        stream.height = 16
        stream.pix_fmt = "yuv420p"
        for frame_index in range(3):
            pixels = np.full((16, 16, 3), frame_index * 80, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    prepare_tool = load_tool_module(Path(__file__).parents[1] / "tools" / "prepare_cosmos_data.py")
    prepare_tool.write_resampled_video(source, output, np.array([0, 1, 1, 2]), 16)
    with av.open(str(output)) as container:
        decoded = list(container.decode(container.streams.video[0]))
    assert len(decoded) == 4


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
