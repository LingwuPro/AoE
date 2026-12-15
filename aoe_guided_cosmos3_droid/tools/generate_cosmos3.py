import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--batch", type=Path)
    inputs.add_argument("--reset-bundle", type=Path)
    parser.add_argument("--prompt")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--candidate", type=int, default=0)
    args = parser.parse_args()
    from diffusers import Cosmos3OmniPipeline, Cosmos3OmniTransformer
    from diffusers.utils import export_to_video

    cfg = json.loads((args.checkpoint / "progress.json").read_text())["launch"]
    transformer = Cosmos3OmniTransformer.from_pretrained(args.checkpoint / "transformer", torch_dtype=torch.bfloat16)
    pipe = Cosmos3OmniPipeline.from_pretrained(cfg["model"], revision=cfg.get("revision"),
                                              transformer=transformer, torch_dtype=torch.bfloat16,
                                              enable_safety_checker=False)
    pipe.enable_model_cpu_offload()
    pipe.vae.enable_tiling()
    if args.reset_bundle:
        if not args.prompt or not args.output:
            parser.error("--reset-bundle requires --prompt and --output")
        with np.load(args.reset_bundle) as reset:
            initial = Image.fromarray(reset["ext"][0]).convert("RGB")
        jobs = [{"prompt": args.prompt, "output_video": str(args.output)}]
    else:
        initial = None
        jobs = json.loads(args.batch.read_text())
    if args.candidate < 0:
        raise ValueError("candidate index must be non-negative")
    for index, item in enumerate(jobs):
        path = Path(item["output_video"])
        path.parent.mkdir(parents=True, exist_ok=True)
        if initial is None:
            with Image.open(item["input_video"]) as frame:
                image = frame.convert("RGB")
        else:
            image = initial
        condition = image.resize((cfg["width"], cfg["height"]), Image.Resampling.BILINEAR)
        sample = pipe(image=condition, prompt=item["prompt"], height=cfg["height"], width=cfg["width"],
                      fps=cfg["fps"], num_frames=cfg["frames"], num_inference_steps=cfg["inference_steps"],
                      guidance_scale=cfg["guidance_scale"],
                      generator=torch.Generator().manual_seed(args.seed + index + args.candidate * len(jobs)))
        temp = path.with_suffix(".partial.mp4")
        export_to_video(sample.video, str(temp), fps=cfg["fps"])
        temp.replace(path)


if __name__ == "__main__":
    main()
