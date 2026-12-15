"""Fine-tune AoE on paired RGB frames and canonical robot actions."""

from __future__ import annotations

import argparse
import json
import os
import warnings
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler, Subset

from aoe_idm.action_flow import sample_action_flow
from aoe_idm.confidence import GROUP_SLICES
from aoe_idm.inference import integrate_action_flow
from aoe_idm.metrics import action_metrics
from aoe_idm.pair_dataset import CanonicalPairDataset
from aoe_idm.teacher import load_teacher_weights
from aoe_idm.teacher_architecture import AoETeacherModel


# Input is the current process environment; output is rank/local-rank/world-size.
def initialize_distributed() -> tuple[int, int, int]:
    """Initialize NCCL when launched with torchrun."""
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if not torch.cuda.is_available():
        raise RuntimeError(
            "Teacher fine-tuning requires CUDA. For CPU use tools.predict or tools.calibrate_confidence."
        )
    torch.cuda.set_device(local_rank)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("Teacher fine-tuning requires BF16 support")
    if world_size > 1:
        dist.init_process_group("nccl")
    return rank, local_rank, world_size


# Input is an AoE model; output is trainable optimizer parameters.
def trainable_parameters(model: AoETeacherModel) -> list[torch.nn.Parameter]:
    """Return every parameter because Stage 1 is continued full-model training."""
    return [parameter for parameter in model.parameters() if parameter.requires_grad]


def _flow_terms(prediction: torch.Tensor, target: torch.Tensor, arm_mask: torch.Tensor):
    """Return a weighted error sum and active weight per sample, in FP32."""
    group_scale = {"start_uv": 1.0, "end_uv": 1.0, "dz": 0.5, "rotation": 0.5, "grip": 1.0}
    weights = torch.ones(12, device=prediction.device, dtype=torch.float32)
    for group, action_slice in GROUP_SLICES.items():
        weights[action_slice] = group_scale[group]
    mask = arm_mask[..., None].to(weights) * weights
    residual = (prediction.float() - target.float()).masked_fill(mask == 0, 0)
    return (residual.square() * mask).sum(dim=(1, 2)), mask.sum(dim=(1, 2))


def masked_flow_loss(prediction: torch.Tensor, target: torch.Tensor, arm_mask: torch.Tensor) -> torch.Tensor:
    """Use the native flow target while balancing canonical action groups."""
    errors, weights = _flow_terms(prediction, target, arm_mask)
    return errors.sum() / weights.sum().clamp_min(1e-8)


# Inputs are a model and canonical batch; output is the native masked flow-matching loss.
def training_loss(
    model: torch.nn.Module,
    batch: dict[str, torch.Tensor],
    device: torch.device,
    state_dropout: float = 0.5,
) -> torch.Tensor:
    """Train on the exact manifest-selected pair with the paper's state dropout."""
    dtype = next(model.parameters()).dtype
    start = batch["start_image"].to(device=device, dtype=dtype)
    future = batch["future_image"].to(device=device, dtype=dtype)
    action = batch["action"].to(device=device, dtype=dtype)
    state = batch["state"].to(device=device, dtype=dtype)
    if not 0.0 <= state_dropout <= 1.0:
        raise ValueError(f"state_dropout must be in [0,1], got {state_dropout}")
    if state_dropout:
        keep = (torch.rand(state.shape[0], device=device) >= state_dropout).to(state.dtype)
        state = state * keep[:, None]
    arm_mask = batch["arm_mask"].to(device=device)
    flow = sample_action_flow(action)
    prediction = model(start, future, state, flow.noisy_action, flow.action_tau)
    return masked_flow_loss(prediction, flow.target_velocity, arm_mask)


def validation_subset(dataset: CanonicalPairDataset, pairs_per_domain: int) -> Subset:
    """Sample each domain evenly over its row, window, or native pair index."""
    if pairs_per_domain <= 0:
        raise ValueError("validation pairs per domain must be positive")
    by_domain = defaultdict(list)
    if hasattr(dataset, "cumulative_pair_counts"):
        start = 0
        for row, stop in zip(dataset.rows, dataset.cumulative_pair_counts, strict=True):
            by_domain[row["domain"]].extend(range(start, stop))
            start = stop
    else:
        rows = (sample[0] for sample in dataset.samples) if hasattr(dataset, "samples") else dataset.rows
        for index, row in enumerate(rows):
            by_domain[row["domain"]].append(index)
    selected = []
    for indices in by_domain.values():
        n = min(len(indices), pairs_per_domain)
        positions = torch.linspace(0, len(indices) - 1, n).round().long().tolist()
        selected.extend(indices[index] for index in positions)
    return Subset(dataset, selected)


@torch.no_grad()
def validate(
    model: AoETeacherModel,
    loader: DataLoader,
    device: torch.device,
    step: int,
    grip_threshold: float = 0.0,
) -> list[dict[str, object]]:
    """Reuse the two visual streams for decoding and all five flow-time diagnostics."""
    was_training = model.training
    model.eval()
    generator = torch.Generator(device=device).manual_seed(0)
    dtype = next(model.parameters()).dtype
    predictions = defaultdict(list)
    targets = defaultdict(list)
    masks = defaultdict(list)
    domain_terms = defaultdict(lambda: torch.zeros((5, 2), dtype=torch.float64))
    try:
        for batch in loader:
            start = batch["start_image"].to(device=device, dtype=dtype)
            future = batch["future_image"].to(device=device, dtype=dtype)
            state = batch["state"].to(device=device, dtype=dtype)
            vision = model.vision(start, future)
            prediction = integrate_action_flow(model, vision, state).cpu()
            action = batch["action"].to(device=device, dtype=dtype)
            mask = batch["arm_mask"].to(device=device)
            terms = []
            for tau_bin in range(5):
                tau = action.new_full((len(action),), (tau_bin + 0.5) / 5.0)
                flow = sample_action_flow(action, tau, generator=generator)
                velocity = model.expert.predict_velocity(vision, flow.noisy_action, state, tau)
                terms.append(torch.stack(_flow_terms(velocity, flow.target_velocity, mask), dim=-1))
            terms = torch.stack(terms, dim=1).cpu()
            for index, domain in enumerate(batch["domain"]):
                predictions[domain].append(prediction[index])
                targets[domain].append(batch["action"][index].float().cpu())
                masks[domain].append(batch["arm_mask"][index].float().cpu())
                domain_terms[domain] += terms[index]
    finally:
        model.train(was_training)
    rows = []
    for domain in sorted(predictions):
        metric = action_metrics(
            torch.stack(predictions[domain]),
            torch.stack(targets[domain]),
            torch.stack(masks[domain]),
            grip_threshold=grip_threshold,
        )
        errors, weights = domain_terms[domain].unbind(dim=-1)
        losses = errors / weights
        rows.append(
            {
                "step": step,
                "domain": domain,
                "after_lr_decay": False,
                "flow_loss": float(losses.mean()),
                **{f"flow_loss_tau_bin_{i}": float(value) for i, value in enumerate(losses)},
                **metric,
            }
        )
    return rows


# Inputs are a DDP/plain model and path; output is a continued-training checkpoint.
def save_checkpoint(model: torch.nn.Module, step: int, path: Path) -> None:
    """Save teacher weights and the completed update count."""
    module = model.module if isinstance(model, DistributedDataParallel) else model
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": module.state_dict(),
            "step": step,
            "action_space": "camera_pixel_absuv_dz_dual",
            "flow_path": "linear_action_tau",
        },
        path,
    )


# Input is CLI arguments; output is a completed distributed Stage 1 run.
def main(dataset_cls=CanonicalPairDataset) -> None:
    """Run continued AoE training and periodic per-domain validation."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--bootstrap", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    # Defaults mirror Table 10 of the paper: BF16, global batch 1024,
    # 600K optimizer steps, warmup 3K, and 0.5 state dropout.
    parser.add_argument("--steps", type=int, default=600000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--global-batch-size", type=int, default=1024)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--warmup-steps", type=int, default=3000)
    parser.add_argument(
        "--decay-step",
        type=int,
        default=0,
        help="deprecated; the paper specifies warmup without a decay",
    )
    parser.add_argument("--state-dropout", type=float, default=0.5)
    parser.add_argument("--grip-threshold", type=float, default=0.0, help="Threshold for validation grip accuracy/F1")
    parser.add_argument("--eval-interval", type=int, default=1000)
    parser.add_argument("--save-interval", type=int, default=1000)
    parser.add_argument("--validation-pairs-per-domain", type=int)
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.global_batch_size, args.eval_interval, args.save_interval) <= 0:
        parser.error("step count, batch sizes and intervals must be positive")
    if args.workers < 0 or args.learning_rate <= 0 or not 0 <= args.state_dropout <= 1:
        parser.error("invalid worker count, learning rate or state dropout")
    if not 0 <= args.warmup_steps <= args.steps:
        parser.error("warmup-steps must be between zero and steps")
    if args.decay_step:
        warnings.warn("--decay-step is deprecated and ignored by the warmup-only schedule", stacklevel=2)
    rank, local_rank, world_size = initialize_distributed()
    distributed_batch_size = args.batch_size * world_size
    if args.global_batch_size % distributed_batch_size != 0:
        raise ValueError("global batch size must be divisible by batch_size * world_size")
    accumulation_steps = args.global_batch_size // distributed_batch_size
    device = torch.device("cuda", local_rank)
    model = AoETeacherModel()
    load_teacher_weights(model, args.bootstrap)
    for dino in model.vision.dinos:
        dino.embeddings.mask_token.requires_grad_(False)
        if hasattr(dino, "gradient_checkpointing_enable"):
            dino.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.to(device=device, dtype=torch.bfloat16).train()
    wrapped: torch.nn.Module = model
    if world_size > 1:
        wrapped = DistributedDataParallel(model, device_ids=[local_rank], find_unused_parameters=False)
    optimizer = torch.optim.AdamW(trainable_parameters(model), lr=args.learning_rate, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: min(1.0, (step + 1) / max(1, args.warmup_steps)),
    )
    train_dataset = dataset_cls(args.manifest, "train")
    validation_dataset = dataset_cls(args.manifest, "val")
    if args.validation_pairs_per_domain is not None:
        validation_dataset = validation_subset(validation_dataset, args.validation_pairs_per_domain)
    if len(train_dataset) < distributed_batch_size:
        raise ValueError("training split must contain at least batch_size * world_size pairs")
    train_sampler = DistributedSampler(train_dataset, world_size, rank, shuffle=True) if world_size > 1 else None
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        sampler=train_sampler,
        shuffle=train_sampler is None,
        drop_last=True,
        num_workers=args.workers,
        pin_memory=True,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    log_path = args.output / "validation.jsonl"
    data_epoch = 0
    train_dataset.set_epoch(data_epoch)
    if train_sampler is not None:
        train_sampler.set_epoch(data_epoch)
    iterator = iter(train_loader)
    optimizer.zero_grad(set_to_none=True)
    if rank == 0:
        print(
            json.dumps(
                {
                    "global_batch_size": args.global_batch_size,
                    "micro_batch_size": args.batch_size,
                    "world_size": world_size,
                    "gradient_accumulation_steps": accumulation_steps,
                    "train_units": len(train_dataset),
                    "train_frame_pairs": train_dataset.frame_pair_count,
                }
            ),
            flush=True,
        )
    for step in range(1, args.steps + 1):
        accumulated_loss = torch.zeros((), device=device)
        for micro_step in range(accumulation_steps):
            try:
                batch = next(iterator)
            except StopIteration:
                data_epoch += 1
                train_dataset.set_epoch(data_epoch)
                if train_sampler is not None:
                    train_sampler.set_epoch(data_epoch)
                iterator = iter(train_loader)
                batch = next(iterator)
            sync_context = (
                wrapped.no_sync()
                if isinstance(wrapped, DistributedDataParallel) and micro_step + 1 < accumulation_steps
                else nullcontext()
            )
            with sync_context:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    micro_loss = training_loss(wrapped, batch, device, args.state_dropout)
                (micro_loss / accumulation_steps).backward()
            accumulated_loss += micro_loss.detach()
        loss = accumulated_loss / accumulation_steps
        torch.nn.utils.clip_grad_norm_(wrapped.parameters(), 2.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        scheduler.step()
        if step % 20 == 0:
            logged_loss = loss.detach().clone()
            if world_size > 1:
                dist.all_reduce(logged_loss, op=dist.ReduceOp.SUM)
                logged_loss /= world_size
            if rank == 0:
                print(json.dumps({"step": step, "train_flow_loss": float(logged_loss.cpu())}), flush=True)
        if step % args.eval_interval == 0 or step == args.steps:
            if rank == 0:
                rows = validate(model, validation_loader, device, step, grip_threshold=args.grip_threshold)
                with log_path.open("a", encoding="utf-8") as handle:
                    for row in rows:
                        handle.write(json.dumps(row, allow_nan=False) + "\n")
            if world_size > 1:
                dist.barrier()
        if rank == 0 and step % args.save_interval == 0:
            save_checkpoint(wrapped, step, args.output / f"aoe_teacher_step_{step}.pt")
    if rank == 0:
        save_checkpoint(wrapped, args.steps, args.output / "aoe_teacher_final.pt")
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
