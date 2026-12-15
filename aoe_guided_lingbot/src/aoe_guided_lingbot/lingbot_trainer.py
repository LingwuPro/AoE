"""LingBot trainer extension whose AoE path consumes predicted clean future latent."""

from __future__ import annotations

import json
import os
from datetime import timedelta
from functools import partial
from pathlib import Path
from typing import Any

import torch
from diffusers.models.autoencoders.autoencoder_kl_wan import unpatchify
from torch._functorch import config as functorch_config
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader, DistributedSampler
from wan_va.distributed.fsdp import apply_ac
from wan_va.distributed.fsdp import shard_model as native_shard_model
from wan_va.distributed.util import _configure_model
from wan_va.modules.utils import load_transformer, load_vae
from wan_va.train import Trainer
from wan_va.utils import FlowMatchScheduler, data_seq_to_patch, logger, warmup_constant_lambda

from .all_time_auxiliary import all_time_auxiliary_proxy
from .clean_estimator import lingbot_clean_from_velocity
from .confidence import FrozenConfidenceTable
from .dataset import AlignedLingBotDataset
from .length_sampler import LengthBucketSampler
from .lingbot_performance import (
    BalancedDistributedSampler,
    install_attention_optimizations,
    shard_lingbot_transformer,
)
from .losses import ActionConsistencyConfig, AoEActionConsistencyLoss
from .teacher import FrozenAoETeacher

NATIVE_BATCH_KEYS = ("latents", "actions", "actions_mask", "text_emb")
ACTION_PARAMETER_MARKERS = ("action_embedder", "condition_embedder_action", "action_proj_out", "action_norm")


# Input is an aligned batch; output is the untouched official LingBot training batch.
def native_training_batch(batch: dict[str, Any]) -> dict[str, Any]:
    """Prevent any aoe_* field from replacing a native model input or target."""
    return {key: batch[key] for key in NATIVE_BATCH_KEYS}


# Input is a LingBot transformer; output is the current native gradient of every action-only parameter.
def snapshot_action_gradients(model: torch.nn.Module) -> list[tuple[torch.nn.Parameter, torch.Tensor | None]]:
    """Capture action-exclusive gradients before applying video auxiliary supervision."""
    snapshots = []
    for name, parameter in model.named_parameters():
        if any(marker in name for marker in ACTION_PARAMETER_MARKERS):
            gradient = None if parameter.grad is None else parameter.grad.detach().clone()
            snapshots.append((parameter, gradient))
    if not snapshots:
        raise RuntimeError("LingBot transformer exposes no action-exclusive parameters")
    return snapshots


# Input is action parameters and saved gradients; output restores exact native-only action gradients.
def restore_action_gradients(snapshots: list[tuple[torch.nn.Parameter, torch.Tensor | None]]) -> None:
    """Remove every auxiliary-gradient contribution from the native action branch."""
    for parameter, gradient in snapshots:
        if gradient is None:
            parameter.grad = None
        elif parameter.grad is None:
            parameter.grad = gradient
        else:
            parameter.grad.copy_(gradient)


# Inputs are optimizer/micro-step indices; output selects one global auxiliary batch at the configured interval.
def should_apply_auxiliary(
    optimizer_step: int,
    micro_step: int,
    accumulation_steps: int,
    interval: int,
) -> bool:
    """Run auxiliary supervision only on the synchronized micro-step."""
    return (optimizer_step + 1) % interval == 0 and micro_step + 1 == accumulation_steps


class AoEGuidedLingBotTrainer(Trainer):
    def __init__(self, config: Any):
        dataset = self._build_aligned_dataset(config)
        self._initialize_native_training(config)
        sampler = None
        if config.batch_size > 1:
            sampler = LengthBucketSampler(
                [dataset.latent_length(index) for index in range(len(dataset))],
                batch_size=config.batch_size,
                num_replicas=config.world_size,
                rank=config.rank,
                accumulation_steps=config.gradient_accumulation_steps,
            )
        elif config.world_size > 1:
            if config.aoe_balanced_sampler:
                sampler = BalancedDistributedSampler(
                    dataset,
                    num_replicas=config.world_size,
                    rank=config.rank,
                    seed=42,
                    accumulation_steps=config.gradient_accumulation_steps,
                )
            else:
                sampler = DistributedSampler(
                    dataset,
                    num_replicas=config.world_size,
                    rank=config.rank,
                    shuffle=True,
                    seed=42,
                )
        self.train_loader = DataLoader(
            dataset,
            batch_size=config.batch_size,
            shuffle=sampler is None,
            sampler=sampler,
            num_workers=config.aoe_data_loader_workers,
        )
        self.train_loader_iter = None
        self.auxiliary_enabled = any(
            value != 0.0 for value in (config.aoe_lambda_match, config.aoe_lambda_gt, config.aoe_lambda_roi)
        )
        self.aoe_teacher: FrozenAoETeacher | None = None
        self.aoe_loss: AoEActionConsistencyLoss | None = None
        self.vae: torch.nn.Module | None = None
        if self.auxiliary_enabled:
            self.aoe_teacher = FrozenAoETeacher.from_files(
                Path(config.aoe_teacher_checkpoint),
                Path(config.aoe_teacher_manifest) if config.aoe_teacher_manifest else None,
                device=self.device,
                dtype=self.dtype,
            )
            confidence = FrozenConfidenceTable.from_json(Path(config.aoe_confidence_table))
            loss_config = ActionConsistencyConfig(lambda_match=config.aoe_lambda_match, lambda_gt=config.aoe_lambda_gt)
            self.aoe_loss = AoEActionConsistencyLoss(self.aoe_teacher, confidence, loss_config)
            self.vae = load_vae(
                str(Path(config.wan22_pretrained_model_name_or_path) / "vae"),
                torch_dtype=self.dtype,
                torch_device=self.device,
            ).eval()
            self.vae.requires_grad_(False)

    # Input is a native LingBot config; output is model/FSDP/optimizer/schedulers without a duplicate dataset.
    def _initialize_native_training(self, config: Any) -> None:
        """Reproduce the official trainer state while deferring data construction to the aligned dataset."""
        if config.enable_wandb:
            raise ValueError("AoE-guided training requires enable_wandb=False")
        self.step = 0
        self.config = config
        self.device = torch.device("cuda", config.local_rank)
        self.dtype = config.param_dtype
        self.patch_size = config.patch_size
        if any(value != 0.0 for value in (config.aoe_lambda_match, config.aoe_lambda_gt, config.aoe_lambda_roi)):
            functorch_config.donated_buffer = False
        logger.info("Loading models...")
        logger.info("Loading transformer...")
        if hasattr(config, "resume_from") and config.resume_from:
            transformer_path = os.path.join(config.resume_from, "transformer")
            if config.rank == 0:
                logger.info(f"Resuming from checkpoint: {transformer_path}")
        else:
            transformer_path = os.path.join(config.wan22_pretrained_model_name_or_path, "transformer")
        self.transformer = load_transformer(
            transformer_path,
            torch_dtype=torch.float32,
            torch_device="cpu",
            attn_mode="flex",
        )
        if config.aoe_optimized_attention:
            install_attention_optimizations(self.transformer, int(config.batch_size))
        logger.info("Setting up activation checkpointing ...")
        apply_ac(self.transformer)
        logger.info("Setting up FSDP...")
        shard_fn = native_shard_model
        if config.aoe_optimized_fsdp:
            shard_fn = partial(
                shard_lingbot_transformer,
                world_size=config.world_size,
                shard_size=config.aoe_fsdp_shard_size,
                param_dtype=self.dtype,
            )
        self.transformer = _configure_model(
            model=self.transformer,
            shard_fn=shard_fn,
            param_dtype=self.dtype,
            device=self.device,
            eval_mode=False,
        )
        self.transformer.train()
        self.transformer.requires_grad_(True)
        self.optimizer = torch.optim.AdamW(
            [parameter for parameter in self.transformer.parameters() if parameter.requires_grad],
            lr=config.learning_rate,
            betas=(config.beta1, config.beta2),
            eps=1e-8,
            weight_decay=config.weight_decay,
            fused=True,
            foreach=False,
        )
        self.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer,
            lr_lambda=lambda step: warmup_constant_lambda(step, warmup_steps=config.warmup_steps),
        )
        self.train_scheduler_latent = FlowMatchScheduler(shift=config.snr_shift, sigma_min=0.0, extra_one_step=True)
        self.train_scheduler_latent.set_timesteps(1000, training=True)
        self.train_scheduler_action = FlowMatchScheduler(
            shift=config.action_snr_shift,
            sigma_min=0.0,
            extra_one_step=True,
        )
        self.train_scheduler_action.set_timesteps(1000, training=True)
        self.save_dir = Path(config.save_root) / "checkpoints"
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.gradient_accumulation_steps = config.gradient_accumulation_steps
        self.train_loader_iter = None

    # Input is a distributed config; output is one aligned dataset after node-local cache warmup.
    def _build_aligned_dataset(self, config: Any) -> AlignedLingBotDataset:
        """Let one local rank build Arrow caches before peer ranks open the same repositories."""
        if config.world_size == 1:
            return AlignedLingBotDataset(config, config.aoe_alignment_manifest, seed=42)
        local_world_size = int(os.environ["LOCAL_WORLD_SIZE"])
        if local_world_size <= 0 or config.world_size % local_world_size != 0:
            raise ValueError(
                f"world size {config.world_size} must be divisible by local world size {local_world_size}"
            )
        node_groups = []
        for node_start in range(0, config.world_size, local_world_size):
            node_groups.append(
                torch.distributed.new_group(
                    list(range(node_start, node_start + local_world_size)),
                    backend="gloo",
                    timeout=timedelta(hours=2),
                )
            )
        local_group = node_groups[config.rank // local_world_size]
        dataset = None
        if config.local_rank == 0:
            dataset = AlignedLingBotDataset(config, config.aoe_alignment_manifest, seed=42)
        torch.distributed.barrier(group=local_group)
        if dataset is None:
            dataset = AlignedLingBotDataset(config, config.aoe_alignment_manifest, seed=42)
        torch.distributed.barrier(group=local_group)
        return dataset

    # Input is none; output is a frozen teacher resident on the active CUDA device.
    def _ensure_teacher_on_device(self) -> None:
        """Restore the teacher before computing the memory-bounded image-gradient proxy."""
        if self.aoe_teacher is None:
            raise RuntimeError("AoE teacher is unavailable while auxiliary loss is enabled")
        parameter = next(self.aoe_teacher.parameters())
        target = torch.device(self.device)
        if parameter.device != target:
            self.aoe_teacher.to(device=target, dtype=self.dtype)

    # Input is none; output is a frozen teacher moved off GPU after its graph has been released.
    def _offload_teacher_before_backward(self) -> None:
        """Free teacher weights before the checkpointed VAE backward peak."""
        if self.aoe_teacher is None:
            raise RuntimeError("AoE teacher is unavailable while auxiliary loss is enabled")
        self.aoe_teacher.assert_frozen()
        if self.config.aoe_teacher_backward_offload:
            self.aoe_teacher.to(device="cpu")
            torch.cuda.empty_cache()

    # Inputs are LingBot timesteps [B,F]; output is scheduler sigma [B,F].
    def _sigma_from_timestep(self, timesteps: torch.Tensor) -> torch.Tensor:
        """Map the native shifted timestep grid back to its exact sigma values."""
        scheduler_timesteps = self.train_scheduler_latent.timesteps.to(timesteps.device)
        indices = (scheduler_timesteps[:, None, None] - timesteps[None]).abs().argmin(dim=0)
        return self.train_scheduler_latent.sigmas.to(timesteps.device)[indices]

    # Input is normalized latent [B,C,F,H,W]; output is denormalized VAE latent with the same shape.
    def _denormalize_latent(self, latent: torch.Tensor) -> torch.Tensor:
        """Invert LingBot's cached-latent normalization."""
        if self.vae is None:
            raise RuntimeError("VAE is unavailable while auxiliary loss is disabled")
        mean = torch.tensor(self.vae.config.latents_mean, device=latent.device, dtype=latent.dtype).view(
            1, self.vae.config.z_dim, 1, 1, 1
        )
        std = torch.tensor(self.vae.config.latents_std, device=latent.device, dtype=latent.dtype).view(
            1, self.vae.config.z_dim, 1, 1, 1
        )
        return (latent * std + mean).to(self.vae.dtype)

    # Input is normalized latent [B,C,F,H,W]; output is differentiable RGB video [B,3,T,H,W].
    def _decode_latent(self, latent: torch.Tensor) -> torch.Tensor:
        """Invert normalization and decode with bounded temporal activation memory."""
        denormalized = self._denormalize_latent(latent)
        if self.config.aoe_vae_checkpoint:
            return self._decode_temporally_checkpointed(denormalized)
        return self._decode_denormalized(denormalized)

    # Input is denormalized latent [B,C,F,H,W]; output is decoded RGB video [B,3,T,H,W].
    def _decode_temporally_checkpointed(self, latent: torch.Tensor) -> torch.Tensor:
        """Checkpoint causal decoder frames while carrying every temporal feature cache explicitly."""
        if self.vae is None:
            raise RuntimeError("VAE is unavailable while auxiliary loss is disabled")
        self.vae.clear_cache()
        transformed = self.vae.post_quant_conv(latent)
        feature_cache: list[torch.Tensor | str | None] = [None] * self.vae._conv_num
        outputs = []
        for frame_index in range(transformed.shape[2]):
            frame = transformed[:, :, frame_index : frame_index + 1]
            if frame_index < 2:
                feature_index = [0]
                output = self.vae.decoder(
                    frame,
                    feat_cache=feature_cache,
                    feat_idx=feature_index,
                    first_chunk=frame_index == 0,
                )
                feature_cache = feature_cache[: feature_index[0]]
                if frame_index == 1 and any(not isinstance(value, torch.Tensor) for value in feature_cache):
                    raise RuntimeError("Wan VAE temporal cache did not become tensor-valued after two frames")
            else:

                def decode_frame(
                    frame_value: torch.Tensor, *cached_values: torch.Tensor
                ) -> tuple[torch.Tensor, ...]:
                    updated_cache = list(cached_values)
                    feature_index = [0]
                    frame_output = self.vae.decoder(
                        frame_value,
                        feat_cache=updated_cache,
                        feat_idx=feature_index,
                    )
                    if feature_index[0] != len(updated_cache):
                        raise RuntimeError("Wan VAE temporal cache count changed between frames")
                    return (frame_output, *updated_cache)

                tensor_cache = [value for value in feature_cache if isinstance(value, torch.Tensor)]
                checkpoint_output = checkpoint(decode_frame, frame, *tensor_cache, use_reentrant=False)
                output = checkpoint_output[0]
                feature_cache = list(checkpoint_output[1:])
            outputs.append(output)
        decoded = torch.cat(outputs, dim=2)
        if self.vae.config.patch_size is not None:
            decoded = unpatchify(decoded, patch_size=self.vae.config.patch_size)
        decoded = decoded.clamp(-1.0, 1.0)
        self.vae.clear_cache()
        return decoded

    # Inputs are one latent segment and causal cache; output is its RGB frames and updated cache.
    def _decode_latent_segment(
        self,
        latent: torch.Tensor,
        feature_cache: list[torch.Tensor | None],
        global_start: int,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Decode one bounded segment while preserving the official causal cache values."""
        if self.vae is None:
            raise RuntimeError("VAE is unavailable while auxiliary loss is disabled")
        transformed = self.vae.post_quant_conv(self._denormalize_latent(latent))
        outputs = []
        active_cache: list[torch.Tensor | None] = feature_cache
        for local_index in range(transformed.shape[2]):
            global_index = global_start + local_index
            frame = transformed[:, :, local_index : local_index + 1]
            cache_is_ready = all(isinstance(value, torch.Tensor) for value in active_cache)
            if self.config.aoe_vae_checkpoint and cache_is_ready:

                def decode_frame(
                    frame_value: torch.Tensor, *cached_values: torch.Tensor
                ) -> tuple[torch.Tensor, ...]:
                    updated_cache = list(cached_values)
                    feature_index = [0]
                    frame_output = self.vae.decoder(
                        frame_value,
                        feat_cache=updated_cache,
                        feat_idx=feature_index,
                    )
                    if feature_index[0] != len(updated_cache):
                        raise RuntimeError("Wan VAE temporal cache count changed between frames")
                    return (frame_output, *updated_cache)

                tensor_cache = [value for value in active_cache if isinstance(value, torch.Tensor)]
                checkpoint_output = checkpoint(decode_frame, frame, *tensor_cache, use_reentrant=False)
                output = checkpoint_output[0]
                active_cache = list(checkpoint_output[1:])
            else:
                feature_index = [0]
                output = self.vae.decoder(
                    frame,
                    feat_cache=active_cache,
                    feat_idx=feature_index,
                    first_chunk=global_index == 0,
                )
                active_cache = active_cache[: feature_index[0]]
            outputs.append(output)
        if any(not isinstance(value, torch.Tensor) for value in active_cache):
            raise RuntimeError("Wan VAE temporal cache did not become tensor-valued within the first segment")
        decoded = torch.cat(outputs, dim=2)
        if self.vae.config.patch_size is not None:
            decoded = unpatchify(decoded, patch_size=self.vae.config.patch_size)
        return decoded.clamp(-1.0, 1.0), [value for value in active_cache if isinstance(value, torch.Tensor)]

    # Inputs are clean latent [B,C,F,H,W] and image VJP [B,3,4*(F-1),H,W]; output is clean-latent VJP.
    def _streaming_vae_vjp(
        self,
        clean_latent: torch.Tensor,
        image_gradient: torch.Tensor,
    ) -> torch.Tensor:
        """Backpropagate every future-frame gradient through bounded causal VAE segments."""
        if self.vae is None:
            raise RuntimeError("VAE is unavailable while auxiliary loss is disabled")
        latent_frames = int(clean_latent.shape[2])
        expected_futures = (latent_frames - 1) * 4
        if image_gradient.shape[2] != expected_futures:
            raise ValueError(
                f"image gradient has {image_gradient.shape[2]} futures for {latent_frames} latent frames; "
                f"expected {expected_futures}"
            )
        clean_gradient = torch.zeros_like(clean_latent)
        segment_size = self.config.aoe_max_latent_frames
        self.vae.clear_cache()
        feature_cache: list[torch.Tensor | None] = [None] * self.vae._conv_num
        for segment_start in range(0, latent_frames, segment_size):
            segment_end = min(latent_frames, segment_start + segment_size)
            segment = clean_latent[:, :, segment_start:segment_end].detach().clone().requires_grad_(True)
            decoded, graph_cache = self._decode_latent_segment(segment, feature_cache, segment_start)
            prediction = ((self._external_view(decoded) + 1.0) / 2.0).clamp(0.0, 1.0)
            if segment_start == 0:
                prediction = prediction[:, :, 1:]
                future_start = 0
            else:
                future_start = (segment_start - 1) * 4
            future_end = (segment_end - 1) * 4
            if prediction.shape[2] != future_end - future_start:
                raise RuntimeError(
                    f"Wan VAE segment [{segment_start}, {segment_end}) produced {prediction.shape[2]} futures; "
                    f"expected {future_end - future_start}"
                )
            segment_proxy = (prediction * image_gradient[:, :, future_start:future_end]).sum()
            segment_gradient = torch.autograd.grad(segment_proxy, segment)[0]
            clean_gradient[:, :, segment_start:segment_end] = segment_gradient
            feature_cache = [value.detach() for value in graph_cache]
            del decoded, graph_cache, prediction, segment, segment_gradient, segment_proxy
        self.vae.clear_cache()
        return clean_gradient

    # Input is denormalized latent [B,C,F,H,W]; output is decoded RGB video [B,3,T,H,W].
    def _decode_denormalized(self, latent: torch.Tensor) -> torch.Tensor:
        """Decode through the frozen official VAE while retaining gradients to the latent."""
        if self.vae is None:
            raise RuntimeError("VAE is unavailable while auxiliary loss is disabled")
        return self.vae.decode(latent, return_dict=False)[0]

    # Input is none; output is a verified native-format checkpoint or an exception on save failure.
    def save_checkpoint(self) -> None:
        """Require the vendored saver to leave a non-empty transformer artifact on shared storage."""
        super().save_checkpoint()
        model_file = self.save_dir / f"checkpoint_step_{self.step}" / "transformer" / "diffusion_pytorch_model.safetensors"
        saved = model_file.is_file() and model_file.stat().st_size > 0
        status = torch.tensor(int(saved), device=self.device)
        if torch.distributed.is_initialized():
            torch.distributed.all_reduce(status, op=torch.distributed.ReduceOp.MIN)
        if not bool(status.item()):
            raise RuntimeError(f"checkpoint was not persisted successfully: {model_file}")

    # Inputs are decoded canvas [B,3,T,H,W] and benchmark; output is the external camera crop.
    def _external_view(self, video: torch.Tensor) -> torch.Tensor:
        """Undo LingBot's native multi-camera canvas layout for AoE's external view."""
        if self.config.aoe_benchmark == "libero":
            return video[..., : video.shape[-1] // 2]
        if self.config.aoe_benchmark == "robotwin":
            return video[..., video.shape[-2] // 3 :, :]
        raise ValueError(f"unsupported benchmark {self.config.aoe_benchmark}")

    # Inputs are a native training input and latent velocity output; output is predicted clean latent.
    def _predicted_clean_latent(self, input_dict: dict[str, Any], latent_prediction: torch.Tensor) -> torch.Tensor:
        """Recover x0 from x_sigma and the model's noise-minus-clean velocity."""
        target_shape = input_dict["latent_dict"]["targets"].shape
        velocity = data_seq_to_patch(
            self.patch_size,
            latent_prediction,
            target_shape[-3],
            target_shape[-2],
            target_shape[-1],
            batch_size=latent_prediction.shape[0],
        )
        sigma = self._sigma_from_timestep(input_dict["latent_dict"]["timesteps"])
        return lingbot_clean_from_velocity(input_dict["latent_dict"]["noisy_latents"], velocity, sigma)

    # Inputs are a native LingBot batch and accumulation index; output is logged losses.
    def _train_step(self, batch: dict[str, Any], batch_idx: int) -> dict[str, Any]:
        """Preserve original dynamics/action losses and add training-only AoE supervision."""
        native_batch = native_training_batch(batch)
        apply_auxiliary = self.auxiliary_enabled and should_apply_auxiliary(
            self.step,
            batch_idx,
            self.gradient_accumulation_steps,
            self.config.aoe_aux_interval,
        )
        if not apply_auxiliary:
            losses = super()._train_step(native_batch, batch_idx)
            if os.environ.get("AOE_PROFILE_OUTPUT") and (batch_idx + 1) % self.gradient_accumulation_steps == 0:
                from evaluation.training_cost import finish_update
                finish_update()
            return losses
        native_batch = self.convert_input_format(native_batch)
        input_dict = self._prepare_input_dict(native_batch)
        should_sync = (batch_idx + 1) % self.gradient_accumulation_steps == 0
        self.transformer.set_requires_gradient_sync(should_sync)
        latent_prediction, action_prediction = self.transformer(input_dict, train_mode=True)
        latent_loss, action_loss = self.compute_loss(input_dict, (latent_prediction, action_prediction))
        clean_latent = self._predicted_clean_latent(input_dict, latent_prediction)
        with torch.no_grad():
            decoded = self._external_view(self._decode_denormalized(self._denormalize_latent(clean_latent.detach())))
            future_prediction = ((decoded[:, :, 1:] + 1.0) / 2.0).clamp(0.0, 1.0)
        future_prediction = future_prediction.detach().requires_grad_(True)
        start = batch["aoe_start_image"].to(future_prediction)
        future_gt = batch["aoe_future_image_gt"].to(future_prediction)
        action = batch["aoe_action"].to(future_prediction)
        state = batch["aoe_state"].to(future_prediction)
        arm_mask = batch["aoe_arm_mask"].to(future_prediction)
        if self.aoe_loss is None or self.aoe_teacher is None:
            raise RuntimeError("AoE modules were not initialized")
        self._ensure_teacher_on_device()
        warmup = min(1.0, (self.step + 1) / max(1, self.config.aoe_warmup_steps))
        auxiliary = all_time_auxiliary_proxy(
            self.aoe_loss,
            start,
            future_prediction,
            future_gt,
            action,
            state,
            arm_mask,
            batch["aoe_future_count"],
            list(batch["aoe_domain"]),
            self.config.aoe_lambda_match,
            self.config.aoe_lambda_gt,
            self.config.aoe_lambda_roi,
            warmup,
            self.config.aoe_roi_alpha,
            self.config.aoe_roi_sigma_px,
            self.config.aoe_aux_chunk_size,
        )
        self._offload_teacher_before_backward()
        scaled_proxy = auxiliary.proxy_loss * self.config.aoe_aux_interval
        image_gradient = torch.autograd.grad(scaled_proxy, future_prediction)[0]
        auxiliary_metrics = (
            auxiliary.match_loss,
            auxiliary.gt_loss,
            auxiliary.roi_loss,
            auxiliary.pair_count,
        )
        del scaled_proxy, auxiliary, decoded, future_prediction
        clean_gradient = self._streaming_vae_vjp(clean_latent.detach(), image_gradient)
        latent_gradient = torch.autograd.grad(
            clean_latent,
            latent_prediction,
            grad_outputs=clean_gradient,
        )[0]
        del clean_latent, clean_gradient, image_gradient
        native_loss = latent_loss + action_loss
        native_loss.backward(retain_graph=True)
        action_gradients = snapshot_action_gradients(self.transformer)
        latent_prediction.backward(latent_gradient)
        restore_action_gradients(action_gradients)
        self.aoe_teacher.assert_frozen()
        losses: dict[str, Any] = {
            "latent_loss": latent_loss.detach(),
            "action_loss": action_loss.detach(),
            "aoe_match_loss": auxiliary_metrics[0],
            "aoe_gt_loss": auxiliary_metrics[1],
            "aoe_roi_loss": auxiliary_metrics[2],
            "aoe_pair_count": auxiliary_metrics[3],
            "should_log": should_sync,
        }
        if should_sync:
            losses["total_norm"] = torch.nn.utils.clip_grad_norm_(self.transformer.parameters(), 2.0)
            self.optimizer.step()
            if os.environ.get("AOE_PROFILE_OUTPUT"):
                from evaluation.training_cost import finish_update
                finish_update()
            self.lr_scheduler.step()
            self.optimizer.zero_grad()
            if self.config.rank == 0:
                print(
                    json.dumps(
                        {
                            "step": self.step,
                            "aoe_match_loss": float(losses["aoe_match_loss"].cpu()),
                            "aoe_gt_loss": float(losses["aoe_gt_loss"].cpu()),
                            "aoe_roi_loss": float(losses["aoe_roi_loss"].cpu()),
                            "aoe_pair_count": int(losses["aoe_pair_count"]),
                        }
                    ),
                    flush=True,
                )
        return losses
