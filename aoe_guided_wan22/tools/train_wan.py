import argparse
import json
import os
from pathlib import Path

import torch
from safetensors.torch import save_file
from accelerate import Accelerator
from accelerate.utils import set_seed
from diffusers import FlowMatchEulerDiscreteScheduler, WanImageToVideoPipeline
from torch.utils.data import DataLoader

from aoe_guided_wan22.alignment import WAN_PROFILE
from aoe_guided_wan22.batch import collate_aligned
from aoe_guided_wan22.confidence import FrozenConfidenceTable
from aoe_guided_wan22.dataset import AlignedWanDataset
from aoe_guided_wan22.losses import ActionConsistencyConfig, AoEActionConsistencyLoss
from aoe_guided_wan22.teacher import FrozenAoETeacher
from aoe_guided_wan22.wan_model import train_loss


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--objective", choices=["native", "vita"], required=True)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    for key, var in [("batch_size", "WAN_BATCH_SIZE"), ("accumulation", "WAN_ACCUMULATION"),
                     ("steps", "TRAIN_STEPS"), ("seed", "WAN_SEED"), ("save_every", "SAVE_INTERVAL")]:
        cfg[key] = int(os.environ.get(var, cfg[key]))
    if cfg["frames"] != WAN_PROFILE.source_frames or min(cfg[k] for k in ("steps","batch_size","accumulation","save_every")) < 1:
        raise ValueError("Invalid clip length, batch or training schedule")
    model = os.environ.get("WAN_INITIAL_CHECKPOINT", cfg["model"])
    accelerator = Accelerator(mixed_precision="bf16", gradient_accumulation_steps=cfg["accumulation"],
                              step_scheduler_with_optimizer=False)
    set_seed(cfg["seed"])
    dataset = AlignedWanDataset(str(args.manifest), (cfg["height"], cfg["width"]))
    if len(dataset) < cfg["batch_size"]:
        raise ValueError("Training split smaller than one local batch")
    loader = DataLoader(dataset, batch_size=cfg["batch_size"], shuffle=True, drop_last=True,
                        collate_fn=collate_aligned, num_workers=int(os.environ.get("WORKERS", 4)))
    pipe = WanImageToVideoPipeline.from_pretrained(model, torch_dtype=torch.bfloat16)
    if not pipe.config.expand_timesteps:
        raise ValueError("Expected a Wan2.2 TI2V-5B image-conditioned checkpoint")
    pipe.register_modules(scheduler=FlowMatchEulerDiscreteScheduler(
        num_train_timesteps=1000, shift=float(cfg.get("flow_shift", 5.0))))
    pipe.vae.requires_grad_(False).eval().to(accelerator.device, dtype=torch.float32)
    pipe.vae.enable_tiling()
    pipe.text_encoder.requires_grad_(False).eval()
    pipe.transformer.requires_grad_(True).enable_gradient_checkpointing()
    optimizer = torch.optim.AdamW(pipe.transformer.parameters(), lr=cfg["learning_rate"])
    warmup = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda n: min(1.0, (n + 1) / max(1, cfg["warmup"])))
    transformer, optimizer, loader, warmup = accelerator.prepare(pipe.transformer, optimizer, loader, warmup)
    transformer.train()
    teacher_loss = None
    if args.objective == "vita":
        teacher = FrozenAoETeacher.from_files(Path(os.environ["AOE_TEACHER_CHECKPOINT"]),
            Path(os.environ["AOE_TEACHER_MANIFEST"]) if os.getenv("AOE_TEACHER_MANIFEST") else None,
            device=accelerator.device, dtype=torch.bfloat16)
        confidence = FrozenConfidenceTable.from_json(Path(os.environ["AOE_TEACHER_CONFIDENCE"]))
        teacher_loss = AoEActionConsistencyLoss(teacher, confidence, ActionConsistencyConfig())
    if not len(loader):
        raise ValueError("No complete training batches after distributed sharding")
    launch = dict(cfg, model=model, objective=args.objective, manifest=str(args.manifest.resolve()),
                  processes=accelerator.num_processes,
                  global_batch=cfg["batch_size"] * cfg["accumulation"] * accelerator.num_processes)
    step = epoch = start_batch = 0
    if args.resume:
        state = json.loads((args.resume / "progress.json").read_text())
        previous = state["launch"]
        if any(previous[k] != launch[k] for k in launch if k not in ("steps", "save_every")):
            raise ValueError("Resume configuration does not match saved run")
        accelerator.load_state(str(args.resume / "state"))
        step, epoch, start_batch = (state[k] for k in ("step", "epoch", "next_batch"))
    args.output.mkdir(parents=True, exist_ok=True)
    if accelerator.is_main_process:
        (args.output / "launch.json").write_text(json.dumps(launch, indent=2))
    while step < cfg["steps"]:
        loader.set_epoch(epoch)
        active_loader = accelerator.skip_first_batches(loader, start_batch) if start_batch else loader
        for index, batch in enumerate(active_loader, start_batch):
            with accelerator.accumulate(transformer):
                loss = train_loss(pipe, transformer, batch, cfg, accelerator.device, step, teacher_loss)
                accelerator.backward(loss)
                optimizer.step()
                if accelerator.sync_gradients:
                    warmup.step()
                optimizer.zero_grad()
            if not accelerator.sync_gradients:
                continue
            step += 1
            if os.environ.get("AOE_PROFILE_OUTPUT"):
                from evaluation.training_cost import finish_update
                finish_update()
            if step % cfg["save_every"] == 0 or step == cfg["steps"]:
                final = args.output / f"step-{step:07d}"
                stage = args.output / (final.name + ".partial")
                if final.exists() or stage.exists():
                    raise FileExistsError(final if final.exists() else stage)
                accelerator.wait_for_everyone()
                accelerator.save_state(str(stage / "state"))
                weights = accelerator.get_state_dict(transformer)
                if accelerator.is_main_process:
                    export = stage / "transformer"
                    accelerator.unwrap_model(transformer).save_config(export)
                    save_file({k: v.detach().cpu().contiguous() for k, v in weights.items()},
                              str(export / "diffusion_pytorch_model.safetensors"), metadata={"format": "pt"})
                    progress = dict(step=step, epoch=epoch, next_batch=index+1, launch=launch)
                    (stage / "progress.json").write_text(json.dumps(progress, indent=2))
                accelerator.wait_for_everyone()
                if accelerator.is_main_process:
                    stage.rename(final)
                accelerator.wait_for_everyone()
            if step >= cfg["steps"]:
                break
        epoch += 1
        start_batch = 0


if __name__ == "__main__":
    main()
