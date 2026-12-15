"""Cosmos Video2World integration for differentiable AoE supervision."""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path

import attrs
import torch
from cosmos_predict2.models.video2world_model import Predict2Video2WorldModel, Predict2Video2WorldModelConfig
from cosmos_predict2.utils.context_parallel import cat_outputs_cp_with_grad

from .alignment import COSMOS_PROFILE
from .all_time_auxiliary import all_time_auxiliary_proxy
from .confidence import FrozenConfidenceTable
from .differentiable_decode import decode_video_with_grad
from .losses import ActionConsistencyConfig, AoEActionConsistencyLoss
from .teacher import FrozenAoETeacher
from .video_loss import reduce_real_video_loss


@attrs.define(slots=False)
class AoECosmosConfig(Predict2Video2WorldModelConfig):
    teacher_checkpoint: str = ""
    teacher_manifest: str = ""
    confidence_table: str = ""
    lambda_match: float = 1.0
    lambda_gt: float = 1.0
    lambda_roi: float = 0.1
    auxiliary_warmup_steps: int = 1000
    roi_alpha: float = 4.0
    roi_sigma_px: float = 10.0
    # Appendix I evaluates teacher pairs in chunks of eight.
    auxiliary_chunk_size: int = 8
    teacher_backward_offload: bool = True
    dit_activation_offload: bool = True
    vae_activation_offload: bool = True


class AoEGuidedCosmosModel(Predict2Video2WorldModel):
    def __init__(self, config: AoECosmosConfig):
        super().__init__(config)
        self.pipe.text_encoder = None
        torch.cuda.empty_cache()
        self.aoe_config = config
        self.action_teacher: FrozenAoETeacher | None = None
        self.action_loss: AoEActionConsistencyLoss | None = None
        if self._auxiliary_enabled:
            self.action_teacher = FrozenAoETeacher.from_files(
                Path(config.teacher_checkpoint),
                Path(config.teacher_manifest) if config.teacher_manifest else None,
                device=self.device,
                dtype=self.precision,
            )
            confidence = FrozenConfidenceTable.from_json(Path(config.confidence_table))
            loss_config = ActionConsistencyConfig(lambda_match=config.lambda_match, lambda_gt=config.lambda_gt)
            self.action_loss = AoEActionConsistencyLoss(self.action_teacher, confidence, loss_config)

    @property
    # Input is none; output reports whether any auxiliary term is active.
    def _auxiliary_enabled(self) -> bool:
        """Preserve exact baseline behavior when all auxiliary weights are zero."""
        return any(value != 0.0 for value in (self.aoe_config.lambda_match, self.aoe_config.lambda_gt, self.aoe_config.lambda_roi))

    # Input is none; output is the frozen teacher resident on the current CUDA device.
    def _ensure_teacher_on_device(self) -> None:
        """Restore the teacher before computing the image-gradient proxy."""
        if self.action_teacher is None:
            raise RuntimeError("AoE teacher is unavailable while auxiliary loss is enabled")
        parameter = next(self.action_teacher.parameters())
        target = torch.device(self.device)
        if parameter.device != target:
            self.action_teacher.to(device=target, dtype=self.precision)

    # Input is none; output is the frozen teacher offloaded before world-model backward.
    def _offload_teacher_before_backward(self) -> None:
        """Release teacher weights before the checkpointed Cosmos VAE backward peak."""
        if self.action_teacher is None:
            raise RuntimeError("AoE teacher is unavailable while auxiliary loss is enabled")
        self.action_teacher.assert_frozen()
        if self.aoe_config.teacher_backward_offload:
            self.action_teacher.to(device="cpu")
            torch.cuda.empty_cache()

    # Inputs are a training batch and index; output is Cosmos diagnostics and total per-element loss.
    def training_step(self, data_batch: dict, data_batch_idx: int) -> tuple[dict, torch.Tensor]:
        """Add action sufficiency to the native Cosmos x0-prediction path."""
        self.pipe.device = self.device
        if "num_conditional_frames" in data_batch:
            conditional_frames = data_batch["num_conditional_frames"]
            if isinstance(conditional_frames, torch.Tensor):
                if not torch.all(conditional_frames == conditional_frames.flatten()[0]):
                    raise ValueError("Cosmos training requires one shared num_conditional_frames value per batch")
                data_batch["num_conditional_frames"] = int(conditional_frames.flatten()[0].item())
        self._update_train_stats(data_batch)
        _, clean_latent, condition = self.pipe.get_data_and_condition(data_batch)
        sigma, epsilon = self.draw_training_sigma_and_epsilon(clean_latent.size(), condition)
        clean_latent, condition, epsilon, sigma = self.pipe.broadcast_split_for_model_parallelsim(
            clean_latent, condition, epsilon, sigma
        )
        activation_context = (
            torch.autograd.graph.save_on_cpu(pin_memory=True)
            if self.aoe_config.dit_activation_offload
            else nullcontext()
        )
        with activation_context:
            output_batch, base_loss, _, _ = self.compute_loss_with_epsilon_and_sigma(
                clean_latent, condition, epsilon, sigma
            )
        cp_group = self.pipe.get_context_parallel_group()
        cp_size = 1 if cp_group is None else cp_group.size()
        cp_rank = 0 if cp_group is None else cp_group.rank()
        masked_video_loss, valid_latent_frames = reduce_real_video_loss(
            base_loss,
            data_batch["video_valid_frames"],
            COSMOS_PROFILE.temporal_compression,
            self.loss_reduce,
            cp_rank=cp_rank,
            cp_size=cp_size,
        )
        base_loss = masked_video_loss * self.loss_scale
        output_batch["edm_loss"] = masked_video_loss.detach()
        output_batch["loss_video"] = base_loss.detach()
        output_batch["video_valid_latent_frames"] = valid_latent_frames.float().mean()
        if not self._auxiliary_enabled:
            output_batch["loss"] = base_loss
            return output_batch, base_loss
        predicted_clean = output_batch["model_pred"].x0
        if cp_group is not None and cp_size > 1:
            predicted_clean = cat_outputs_cp_with_grad(predicted_clean, seq_dim=2, cp_group=cp_group)
        auxiliary_latent = predicted_clean.detach().requires_grad_(True)
        vae_context = (
            torch.autograd.graph.save_on_cpu(pin_memory=True)
            if self.aoe_config.vae_activation_offload
            else nullcontext()
        )
        with vae_context:
            decoded = decode_video_with_grad(self.pipe.tokenizer, auxiliary_latent / self.pipe.sigma_data)
        if not decoded.requires_grad:
            raise RuntimeError("AoE decoded video is detached from the Cosmos prediction")
        future_prediction = ((decoded[:, :, 1:] + 1.0) / 2.0).clamp(0.0, 1.0)
        start_image = data_batch["aoe_start_image"].to(device=future_prediction.device, dtype=future_prediction.dtype)
        future_gt = data_batch["aoe_future_image_gt"].to(device=future_prediction.device, dtype=future_prediction.dtype)
        state = data_batch["aoe_state"].to(device=future_prediction.device, dtype=future_prediction.dtype)
        action = data_batch["aoe_action"].to(device=future_prediction.device, dtype=future_prediction.dtype)
        arm_mask = data_batch["aoe_arm_mask"].to(device=future_prediction.device, dtype=future_prediction.dtype)
        domains = list(data_batch["aoe_domain"])
        if self.action_loss is None or self.action_teacher is None:
            raise RuntimeError("AoE auxiliary modules were not initialized")
        self._ensure_teacher_on_device()
        step = int(data_batch_idx)
        warmup = min(1.0, (step + 1) / max(1, self.aoe_config.auxiliary_warmup_steps))
        auxiliary = all_time_auxiliary_proxy(
            self.action_loss,
            start_image,
            future_prediction,
            future_gt,
            action,
            state,
            arm_mask,
            data_batch["aoe_future_count"],
            domains,
            self.aoe_config.lambda_match,
            self.aoe_config.lambda_gt,
            self.aoe_config.lambda_roi,
            warmup,
            self.aoe_config.roi_alpha,
            self.aoe_config.roi_sigma_px,
            self.aoe_config.auxiliary_chunk_size,
        )
        auxiliary_proxy = auxiliary.proxy_loss
        if cp_size > 1:
            scaled_proxy = auxiliary_proxy * cp_size
            auxiliary_proxy = scaled_proxy + auxiliary_proxy.detach() - scaled_proxy.detach()
        auxiliary_value = auxiliary_proxy.detach()
        match_loss = auxiliary.match_loss
        gt_loss = auxiliary.gt_loss
        roi_loss = auxiliary.roi_loss
        pair_count = auxiliary.pair_count
        self._offload_teacher_before_backward()
        latent_gradient = torch.autograd.grad(auxiliary_proxy, auxiliary_latent)[0]
        latent_proxy = (predicted_clean.float() * latent_gradient.detach().float()).sum()
        auxiliary_proxy = latent_proxy + auxiliary_value - latent_proxy.detach()
        total = base_loss + auxiliary_proxy
        output_batch.update(
            {
                "loss": total,
                "loss_video": base_loss.detach(),
                "loss_aoe_match": match_loss,
                "loss_aoe_gt": gt_loss,
                "loss_roi": roi_loss,
                "aoe_pair_count": torch.tensor(pair_count, device=base_loss.device),
            }
        )
        return output_batch, total
