"""Predict one canonical two-arm action from two RGB images."""

import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms.functional import pil_to_tensor

from aoe_idm.inference import sample_canonical_action
from aoe_idm.teacher import FrozenAoETeacher, inference_dtype


# Convert one RGB file to a [1,3,H,W] tensor in [0,1].
def read_rgb(path: Path, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    with Image.open(path) as image:
        rgb = pil_to_tensor(image.convert("RGB")).float().div(255)
    return rgb.unsqueeze(0).to(device=device, dtype=dtype)


# Read two frames and optional state [18], then write the action [2,12] as JSON.
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--start", type=Path, required=True)
    parser.add_argument("--future", type=Path, required=True)
    parser.add_argument("--state", type=Path, help="JSON array with 18 values, defaults to zeros")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    device = torch.device(args.device)
    if args.steps <= 0:
        parser.error("--steps must be positive")
    dtype = inference_dtype(device)
    values = json.loads(args.state.read_text(encoding="utf-8")) if args.state else [0.0] * 18
    state = torch.tensor(values, device=device, dtype=dtype)
    if state.shape != (18,) or not torch.isfinite(state).all():
        parser.error("--state must contain 18 finite values")
    first = read_rgb(args.start, device, dtype)
    last = read_rgb(args.future, device, dtype)
    teacher = FrozenAoETeacher.from_files(args.checkpoint, device=device, dtype=dtype)
    prediction = sample_canonical_action(
        teacher,
        first,
        last,
        state[None],
        steps=args.steps,
        seed=args.seed,
    )
    payload = json.dumps({"action": prediction[0].tolist(), "steps": args.steps, "seed": args.seed}, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
