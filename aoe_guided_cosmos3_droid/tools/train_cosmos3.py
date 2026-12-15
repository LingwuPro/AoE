import argparse
import json
import os
from pathlib import Path

import torch
from huggingface_hub import save_torch_state_dict
from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs, set_seed
from torch.utils.data import DataLoader

from aoe_guided_cosmos3_droid.alignment import DROID_PROFILE
from aoe_guided_cosmos3_droid.batch import collate_aligned
from aoe_guided_cosmos3_droid.confidence import FrozenConfidenceTable
from aoe_guided_cosmos3_droid.dataset import AlignedDroidDataset
from aoe_guided_cosmos3_droid.losses import ActionConsistencyConfig, AoEActionConsistencyLoss
from aoe_guided_cosmos3_droid.teacher import FrozenAoETeacher
from aoe_guided_cosmos3_droid.cosmos3_model import train_loss


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--objective", choices=["native", "vita"], required=True)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    from diffusers import Cosmos3OmniPipeline

    cfg = json.loads(args.config.read_text())
    for key, var in [("batch_size", "COSMOS3_BATCH_SIZE"), ("accumulation", "COSMOS3_ACCUMULATION"),
                     ("steps", "TRAIN_STEPS"), ("seed", "COSMOS3_SEED"), ("save_every", "SAVE_INTERVAL")]:
        cfg[key] = int(os.environ.get(var, cfg[key]))
    if cfg["frames"] != DROID_PROFILE.source_frames or min(cfg[k] for k in ("steps","batch_size","accumulation","save_every")) < 1:
        raise ValueError("Invalid clip length, batch or training schedule")
    model = os.environ.get("COSMOS3_INITIAL_CHECKPOINT", cfg["model"])
    accelerator = Accelerator(mixed_precision="bf16", gradient_accumulation_steps=cfg["accumulation"],
                              step_scheduler_with_optimizer=False,
                              kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True)])
    set_seed(cfg["seed"])
    dataset = AlignedDroidDataset(str(args.manifest), (cfg["height"], cfg["width"]))
    if len(dataset) < cfg["batch_size"]:
        raise ValueError("Training split smaller than one local batch")
    loader = DataLoader(dataset, batch_size=cfg["batch_size"], shuffle=True, drop_last=True,
                        collate_fn=collate_aligned, num_workers=int(os.environ.get("WORKERS", 4)))
    if cfg["batch_size"] != 1 or cfg["fps"] != DROID_PROFILE.fps:
        raise ValueError("Use one clip per process, accumulation for larger batches, and the manifest frame rate")
    revision = cfg.get("revision") if model == cfg["model"] else None
    pipe = Cosmos3OmniPipeline.from_pretrained(model, revision=revision, torch_dtype=torch.bfloat16,
                                             enable_safety_checker=False)
    pipe.vae.requires_grad_(False).eval().to(accelerator.device, dtype=torch.float32)
    pipe.vae.enable_tiling()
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
    launch = dict(cfg, model=model, revision=revision, objective=args.objective, manifest=str(args.manifest.resolve()),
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
                    save_torch_state_dict(weights, str(export), max_shard_size="4GB",
                                          filename_pattern="diffusion_pytorch_model{suffix}.safetensors")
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
