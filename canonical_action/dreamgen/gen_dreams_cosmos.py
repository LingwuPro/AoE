"""Stage-3 (DreamGen step 2): generate dream videos for held-out LIBERO suites with
the libero_goal-finetuned Cosmos-Predict2 model (run in the cosmos env).

This is DreamGen's "imagine novel behaviors" step: prompt the video world model with a
held-out task's INITIAL FRAME + language instruction; the model dreams a plausible
rollout of that task in that scene, even though it was only trained on libero_goal.

Thin wrapper over examples.video2world_gr00t: builds one batch entry per init frame
(input_path=<tag>.png, prompt=instruction, output=dreams/<tag>.mp4), loads OUR
finetuned DiT via --dit_path, aspect_ratio 1:1 (square, matches training), guardrail
off. The dream mp4s then feed the MAE-IDM labellers (gen_dream_lerobot / gen_dream_targets).

Usage (Cosmos environment):
    python -m canonical_action.dreamgen.gen_dreams_cosmos \
        --init-root canonical_action/out/dreamgen/init/libero_spatial \
        --dit-path <.../checkpoints/model/iter_000006000.pt> \
        --out canonical_action/out/dreamgen/dreams/libero_spatial \
        --num-gpus 1
"""
from __future__ import annotations

import argparse
import glob
import os
from pathlib import Path

import numpy as np


def build_batch(init_root, out_dir, prompt_prefix, name_suffix=""):
    """One batch entry per init frame: {input_video(png), prompt, output_video(mp4)}.
    ``name_suffix`` (e.g. "__s3") is appended to the tag so repeated cycles with
    different seeds write DISTINCT files and never overwrite each other."""
    fr_dir = os.path.join(init_root, "init_frames")
    nz_dir = os.path.join(init_root, "init")
    entries = []
    for png in sorted(glob.glob(os.path.join(fr_dir, "*.png"))):
        tag = os.path.splitext(os.path.basename(png))[0]
        nz = os.path.join(nz_dir, f"{tag}.npz")
        if not os.path.exists(nz):
            print(f"[skip] {tag}: no init sidecar"); continue
        instr = str(np.load(nz, allow_pickle=True)["instruction"])
        entries.append({"input_video": png,
                        "prompt": prompt_prefix + instr,
                        "output_video": os.path.join(out_dir, f"{tag}{name_suffix}.mp4")})
    return entries


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-root", required=True,
                    help="a <suite> dir from dump_libero_init (has init_frames/ + init/)")
    ap.add_argument("--dit-path", required=True, help="our finetuned Cosmos DiT iter_*.pt")
    ap.add_argument("--out", required=True, help="dir for dream mp4s")
    ap.add_argument("--model-size", default="2B", choices=["2B", "14B"])
    ap.add_argument("--aspect-ratio", default="1:1")
    ap.add_argument("--guidance", type=float, default=7.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--num-gpus", type=int, default=1)
    ap.add_argument("--prompt-prefix", default="",
                    help="must match what was used for the libero_goal T5 embeddings (empty)")
    ap.add_argument("--limit", type=int, default=0, help="0 = all init frames")
    ap.add_argument("--resume", action="store_true",
                    help="skip init frames whose output mp4 already exists (restartable 14B jobs)")
    ap.add_argument("--num-chunks", type=int, default=1,
                    help="long-video-generation: chain N clips of 93 frames each "
                         "(chunk k>0 continues from the previous clip's last frame). "
                         "total frames ~= 93 + (N-1)*(93-num_conditional_frames). "
                         ">1 for long-horizon suites (e.g. libero_10).")
    ap.add_argument("--name-suffix", default="",
                    help="appended to each dream tag (e.g. '__s3') so cycles with "
                         "different seeds write distinct files and never overwrite.")
    args = ap.parse_args()

    rank = int(os.environ.get("RANK", "0"))
    def rlog(*a):
        if rank == 0:
            print(*a, flush=True)

    # import the official pipeline lazily (needs the cosmos env). setup_pipeline from the
    # gr00t variant keeps the prompt-refiner OFF (matches our libero_goal T5 training); the
    # chunked process_single_generation from the LVG variant does the frame-chaining.
    import torch  # noqa
    from examples.video2world_gr00t import setup_pipeline, cleanup_distributed
    from examples.video2world_gr00t import process_single_generation as _gen_single
    from examples.video2world_lvg import process_single_generation as _gen_chunked
    from examples.video2world import _DEFAULT_NEGATIVE_PROMPT

    Path(args.out).mkdir(parents=True, exist_ok=True)
    entries = build_batch(args.init_root, args.out, args.prompt_prefix, args.name_suffix)
    if args.limit:
        entries = entries[: args.limit]
    if args.resume:
        kept = [e for e in entries if not os.path.exists(e["output_video"])]
        rlog(f"[resume] {len(entries) - len(kept)}/{len(entries)} dream(s) already done, "
             f"{len(kept)} remaining")
        entries = kept
    rlog(f"[gen] {len(entries)} dream(s) to generate from {args.init_root}")

    # setup_pipeline reads these attributes off the args namespace
    class _A:
        model_size = args.model_size
        dit_path = args.dit_path
        gr00t_variant = "gr1"           # required by their parser; unused when dit_path is set
        aspect_ratio = args.aspect_ratio
        seed = args.seed
        num_gpus = args.num_gpus
        disable_guardrail = True
        load_ema = False
    pipe = setup_pipeline(_A())

    nchunks = max(1, int(args.num_chunks))
    rlog(f"[gen] num_chunks={nchunks} (~{93 + (nchunks - 1) * 92} frames / "
         f"~{(93 + (nchunks - 1) * 92) / 16:.1f}s per dream)")

    try:
        n_ok = 0
        for e in entries:
            if nchunks > 1:
                ok = _gen_chunked(
                    pipe=pipe, input_path=e["input_video"], prompt=e["prompt"],
                    output_path=e["output_video"], negative_prompt=_DEFAULT_NEGATIVE_PROMPT,
                    aspect_ratio=args.aspect_ratio, num_conditional_frames=1,
                    num_chunks=nchunks, guidance=args.guidance, seed=args.seed)
            else:
                ok = _gen_single(
                    pipe=pipe, input_path=e["input_video"], prompt=e["prompt"],
                    output_path=e["output_video"], negative_prompt=_DEFAULT_NEGATIVE_PROMPT,
                    aspect_ratio=args.aspect_ratio, num_conditional_frames=1,
                    guidance=args.guidance, seed=args.seed, prompt_prefix="")
            n_ok += int(bool(ok))
            rlog(f"[{'ok' if ok else 'FAIL'}] {os.path.basename(e['output_video'])}")
        rlog(f"[done] generated {n_ok}/{len(entries)} dreams -> {args.out}")
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
