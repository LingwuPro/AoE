"""FastWAM extension that adds AoE only to the predicted-video branch."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from fastwam.models.wan22.fastwam import FastWAM
from fastwam.runtime import create_fastwam
from omegaconf import DictConfig, OmegaConf
from torch.utils.checkpoint import checkpoint

from .batched_auxiliary import BatchedAuxiliaryOutput, batched_auxiliary_proxy
from .confidence import FrozenConfidenceTable
from .dataset import native_sample_view
from .losses import ActionConsistencyConfig, AoEActionConsistencyLoss
from .teacher import FrozenAoETeacher


class AoEGuidedFastWAM(FastWAM):
    """Official FastWAM with an optional frozen-teacher video auxiliary."""

    # Input is an official FastWAM instance and auxiliary config; output is an AoE-guided instance.
    @classmethod
    def from_native(cls, native: FastWAM, auxiliary: dict[str, Any]) -> AoEGuidedFastWAM:
        """Preserve all official modules and initialize only auxiliary state."""
        native.__class__ = cls
        model = native
        model.aoe_lambda_match = float(auxiliary["lambda_match"])
        model.aoe_lambda_gt = float(auxiliary["lambda_gt"])
        model.aoe_lambda_roi = float(auxiliary["lambda_roi"])
        model.aoe_warmup_steps = int(auxiliary["warmup_steps"])
        model.aoe_roi_alpha = float(auxiliary["roi_alpha"])
        model.aoe_roi_sigma_px = float(auxiliary["roi_sigma_px"])
        model.aoe_chunk_size = int(auxiliary["chunk_size"])
        model.aoe_interval = int(auxiliary["interval"])
        model.aoe_vae_checkpoint = bool(auxiliary["vae_checkpoint"])
        model.aoe_enabled = any(
            value != 0.0 for value in (model.aoe_lambda_match, model.aoe_lambda_gt, model.aoe_lambda_roi)
        )
        if model.aoe_interval <= 0 or model.aoe_chunk_size <= 0:
            raise ValueError("AoE interval and chunk size must be positive")
        model.aoe_active = False
        model.aoe_step = 0
        model._aoe_capture = None
        model._aoe_training_state = None
        model._aoe_pending_auxiliary = None
        model.aoe_teacher = None
        model.aoe_loss = None
        if bool(model.video_expert.action_conditioned):
            raise ValueError("AoE-guided FastWAM requires the official action_conditioned=false video expert")
        if model.aoe_enabled:
            checkpoint_path = Path(auxiliary["teacher_checkpoint"])
            manifest_path = Path(auxiliary["teacher_manifest"]) if auxiliary.get("teacher_manifest") else None
            confidence_path = Path(auxiliary["confidence_table"])
            for path in (checkpoint_path, confidence_path):
                if not path.is_file():
                    raise FileNotFoundError(path)
            model.aoe_teacher = FrozenAoETeacher.from_files(
                checkpoint_path,
                manifest_path,
                device=model.device,
                dtype=model.torch_dtype,
            )
            confidence = FrozenConfidenceTable.from_json(confidence_path)
            model.aoe_loss = AoEActionConsistencyLoss(
                model.aoe_teacher,
                confidence,
                ActionConsistencyConfig(lambda_match=model.aoe_lambda_match, lambda_gt=model.aoe_lambda_gt),
            )
        return model

    # Input is a callback returning optimizer step and synchronization state; output binds official trainer state.
    def bind_training_state(self, provider: Callable[[], tuple[int, bool]]) -> None:
        """Read scheduling state without replacing the official trainer loop."""
        self._aoe_training_state = provider

    # Input is none; output is the pending auxiliary scalar and clears it from model state.
    def take_auxiliary_proxy(self) -> torch.Tensor | None:
        """Transfer auxiliary backward ownership to the trainer exactly once."""
        auxiliary = self._aoe_pending_auxiliary
        self._aoe_pending_auxiliary = None
        return auxiliary

    # Inputs are step and synchronization state; output selects whether this microbatch carries AoE.
    def set_auxiliary_context(self, optimizer_step: int, synchronize: bool) -> None:
        """Apply auxiliary supervision only on configured optimizer steps and synchronized microbatches."""
        self.aoe_step = int(optimizer_step)
        self.aoe_active = self.aoe_enabled and synchronize and (optimizer_step + 1) % self.aoe_interval == 0

    # Inputs are the official joint-denoise tensors; output is the unchanged official prediction pair.
    def _joint_denoise_core(self, *args: Any, **kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
        """Capture clean-video recovery inputs without changing joint denoising."""
        prediction = super()._joint_denoise_core(*args, **kwargs)
        if self.aoe_active:
            latents_video = kwargs["latents_video"] if "latents_video" in kwargs else args[0]
            timestep_video = kwargs["timestep_video"] if "timestep_video" in kwargs else args[2]
            self._aoe_capture = (latents_video, prediction[0], timestep_video)
        return prediction

    # Input is noisy latent, predicted velocity, and timestep; output is the predicted clean video latent.
    def _predicted_clean_latent(self) -> torch.Tensor:
        """Invert FastWAM's exact linear flow convention x_sigma=x0+sigma*(noise-x0)."""
        if self._aoe_capture is None:
            raise RuntimeError("FastWAM denoise capture is unavailable")
        noisy, velocity, timestep = self._aoe_capture
        sigma = (timestep / float(self.train_video_scheduler.num_train_timesteps)).to(noisy)
        sigma = sigma.view(-1, *([1] * (noisy.ndim - 1)))
        clean = noisy - sigma * velocity
        return torch.cat((noisy[:, :, :1], clean[:, :, 1:]), dim=2)

    # Input is clean latent [B,C,F,H,W]; output is differentiable decoded video [B,3,T,H,W].
    def _decode_clean_latent(self, latent: torch.Tensor) -> torch.Tensor:
        """Decode through the frozen official VAE while retaining gradients to FastWAM."""

        def decode(value: torch.Tensor) -> torch.Tensor:
            return self.vae.model.decode(value, self.vae.scale)

        if self.aoe_vae_checkpoint:
            outputs = [checkpoint(decode, value, use_reentrant=False) for value in latent.split(1)]
            return torch.cat(outputs, dim=0)
        return decode(latent)

    # Input is decoded official canvas [B,3,T,H,W]; output is AoE's external camera [B,T,3,H,W].
    def _external_video(self, video: torch.Tensor, benchmark: str) -> torch.Tensor:
        """Use the same camera crop as the dataset sidecar path."""
        if benchmark == "libero":
            video = video[..., : video.shape[-1] // 2]
        elif benchmark == "robotwin":
            video = video[..., :256, :]
        else:
            raise ValueError(f"unsupported benchmark: {benchmark}")
        return ((video + 1.0) * 0.5).clamp(0.0, 1.0).permute(0, 2, 1, 3, 4)

    # Input is a native-plus-sidecar batch; output is native loss, optional AoE proxy, and metrics.
    def training_loss_components(
        self,
        sample: dict[str, Any],
        tiled: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, dict[str, float]]:
        """Call the official loss first and keep every native input and target untouched."""
        self._aoe_capture = None
        native_loss, metrics = super().training_loss(native_sample_view(sample), tiled=tiled)
        if not self.aoe_active:
            return native_loss, None, metrics
        if self.aoe_loss is None or self.aoe_teacher is None:
            raise RuntimeError("AoE modules are unavailable while auxiliary supervision is active")
        clean_latent = self._predicted_clean_latent()
        benchmark_values = list(sample["aoe_benchmark"])
        benchmark = benchmark_values[0]
        if any(value != benchmark for value in benchmark_values):
            raise ValueError("one FastWAM batch cannot mix benchmark canvas layouts")
        decoded = self._external_video(self._decode_clean_latent(clean_latent), benchmark)
        future_prediction = decoded[:, 1:]
        expected = sample["aoe_future_image_gt"].shape[1]
        if future_prediction.shape[1] != expected:
            raise ValueError(
                f"decoded future count {future_prediction.shape[1]} does not match labels {expected}"
            )
        warmup_start = self.aoe_step + 1 - self.aoe_interval
        warmup = sum(
            min(1.0, (warmup_start + offset + 1) / max(1, self.aoe_warmup_steps))
            for offset in range(self.aoe_interval)
        ) / self.aoe_interval
        auxiliary: BatchedAuxiliaryOutput = batched_auxiliary_proxy(
            self.aoe_loss,
            sample["aoe_start_image"].to(future_prediction),
            future_prediction,
            sample["aoe_future_image_gt"].to(future_prediction),
            sample["aoe_action"].to(future_prediction),
            sample["aoe_state"].to(future_prediction),
            sample["aoe_arm_mask"].to(future_prediction),
            sample["aoe_future_mask"].to(device=future_prediction.device),
            list(sample["aoe_domain"]),
            self.aoe_lambda_match,
            self.aoe_lambda_gt,
            self.aoe_lambda_roi,
            warmup,
            self.aoe_roi_alpha,
            self.aoe_roi_sigma_px,
            self.aoe_chunk_size,
        )
        metrics.update(
            {
                "aoe_match_loss": float(auxiliary.match_loss.item()),
                "aoe_gt_loss": float(auxiliary.gt_loss.item()),
                "aoe_roi_loss": float(auxiliary.roi_loss.item()),
                "aoe_pair_count": float(auxiliary.pair_count),
            }
        )
        self.aoe_teacher.assert_frozen()
        return native_loss, auxiliary.proxy_loss, metrics

    # Input is any official sample; output matches the official trainer's scalar-loss API.
    def training_loss(self, sample: dict[str, Any], tiled: bool = False) -> tuple[torch.Tensor, dict[str, float]]:
        """Remain byte-for-byte on the official loss path whenever auxiliary supervision is inactive."""
        self._aoe_pending_auxiliary = None
        if self._aoe_training_state is not None:
            step, synchronize = self._aoe_training_state()
            self.set_auxiliary_context(step, synchronize and self.dit.training)
        if not self.aoe_active:
            return super().training_loss(native_sample_view(sample), tiled=tiled)
        native_loss, auxiliary_loss, metrics = self.training_loss_components(sample, tiled=tiled)
        if auxiliary_loss is None:
            return native_loss, metrics
        self._aoe_pending_auxiliary = auxiliary_loss
        return native_loss, metrics


# Input is Hydra's official FastWAM config plus auxiliary fields; output is an AoE-guided FastWAM.
def create_aoe_guided_fastwam(auxiliary: DictConfig | dict[str, Any], **native_config: Any) -> AoEGuidedFastWAM:
    """Delegate all native construction to the official FastWAM factory."""
    if isinstance(auxiliary, DictConfig):
        payload = OmegaConf.to_container(auxiliary, resolve=True)
    else:
        payload = dict(auxiliary)
    if not isinstance(payload, dict):
        raise TypeError("auxiliary config must resolve to a dictionary")
    native = create_fastwam(**native_config)
    return AoEGuidedFastWAM.from_native(native, payload)
