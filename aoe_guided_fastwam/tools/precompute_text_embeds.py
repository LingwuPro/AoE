"""Write FastWAM text caches from the existing official UMT5-XXL checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import uuid
from pathlib import Path

import torch
import torch.distributed as dist
from fastwam.models.wan22.wan_video_text_encoder import basic_clean, whitespace_clean
from transformers import AutoTokenizer, UMT5EncoderModel

PROMPT_TEMPLATE = "A video recorded from a robot's point of view executing the following instruction: {task}"


# Input is a LeRobot repository list; output is the sorted unique official FastWAM prompts.
def collect_prompts(datasets: list[Path]) -> list[str]:
    """Read only task metadata and preserve FastWAM's prompt template."""
    prompts: set[str] = set()
    for dataset in datasets:
        task_path = dataset / "meta" / "tasks.jsonl"
        if not task_path.is_file():
            raise FileNotFoundError(task_path)
        for line in task_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                task = str(json.loads(line)["task"])
                prompts.add(PROMPT_TEMPLATE.format(task=task))
    return sorted(prompts)


# Input is a cache payload and target path; output is an atomically written torch file.
def atomic_save(payload: dict[str, torch.Tensor], output: Path) -> None:
    """Prevent partially written cache files from being observed by training ranks."""
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.parent / f".{output.name}.{uuid.uuid4().hex}.partial"
    torch.save(payload, staging)
    os.replace(staging, output)


# Inputs are a prompt, cache root, and token length; output is the official FastWAM cache path.
def cache_path(prompt: str, cache_dir: Path, context_len: int) -> Path:
    """Resolve the exact filename consumed by RobotVideoDataset."""
    name = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    return cache_dir / f"{name}.t5_len{context_len}.wan22ti2v5b.pt"


# Input is local rank topology; output initializes NCCL and selects the local CUDA device.
def initialize_distributed() -> tuple[int, int, torch.device]:
    """Use torchrun topology while retaining a valid single-process path."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    if world_size > 1:
        dist.init_process_group("nccl")
    return rank, world_size, device


# Input is local UMT5 paths and LeRobot metadata; output is FastWAM-compatible context caches.
def main() -> None:
    """Encode each unique task once without changing prompt or padding semantics."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, action="append", required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--context-len", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    rank, world_size, device = initialize_distributed()
    prompts = collect_prompts(args.dataset)[rank::world_size]
    pending = []
    for prompt in prompts:
        output = cache_path(prompt, args.cache_dir, args.context_len)
        if not output.is_file():
            pending.append((prompt, output))
    pending_total = torch.tensor([len(pending)], device=device)
    if world_size > 1:
        dist.all_reduce(pending_total)
    if int(pending_total.item()) == 0:
        if world_size > 1:
            dist.destroy_process_group()
        if rank == 0:
            print({"cache_dir": str(args.cache_dir), "created": 0, "world_size": world_size})
        return
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    encoder = UMT5EncoderModel.from_pretrained(args.model, torch_dtype=torch.bfloat16).eval().to(device)
    created = 0
    with torch.no_grad():
        for start in range(0, len(pending), args.batch_size):
            batch_items = pending[start : start + args.batch_size]
            batch = [prompt for prompt, _ in batch_items]
            cleaned_batch = [whitespace_clean(basic_clean(prompt)) for prompt in batch]
            tokens = tokenizer(
                cleaned_batch,
                padding="max_length",
                truncation=True,
                max_length=args.context_len,
                add_special_tokens=True,
                return_attention_mask=True,
                return_tensors="pt",
            )
            mask = tokens.attention_mask.to(device=device, dtype=torch.bool)
            context = encoder(tokens.input_ids.to(device), attention_mask=mask).last_hidden_state
            for index, (_, output) in enumerate(batch_items):
                if output.is_file():
                    continue
                atomic_save(
                    {
                        "context": context[index].to(device="cpu", dtype=torch.bfloat16).contiguous(),
                        "mask": mask[index].to(device="cpu", dtype=torch.bool).contiguous(),
                    },
                    output,
                )
                created += 1
    if world_size > 1:
        count = torch.tensor([created], device=device)
        dist.all_reduce(count)
        created = int(count.item())
        dist.destroy_process_group()
    if rank == 0:
        print({"cache_dir": str(args.cache_dir), "created": created, "world_size": world_size})


if __name__ == "__main__":
    main()
