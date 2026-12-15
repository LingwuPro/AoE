"""Assemble LingBot inference components while keeping the base model untouched."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory


def assemble(base: Path, trained: Path, output: Path) -> Path:
    """Reuse an identical assembly and refuse to mix files from different checkpoints."""
    transformer = trained / "transformer" if (trained / "transformer").is_dir() else trained
    if not transformer.is_dir():
        raise FileNotFoundError(transformer)
    config = json.loads((transformer / "config.json").read_text(encoding="utf-8"))
    config["attn_mode"] = "torch"
    weights = sorted(transformer.glob("*.safetensors"))
    if not weights:
        raise FileNotFoundError(f"no transformer safetensors found in {transformer}")
    index = transformer / "diffusion_pytorch_model.safetensors.index.json"
    if index.is_file():
        weights.append(index)
    links = {}
    for name in ("vae", "tokenizer", "text_encoder"):
        path = base / name
        if not path.is_dir():
            raise FileNotFoundError(path)
        links[name] = path.resolve()
    for weight in weights:
        if not weight.is_file():
            raise FileNotFoundError(weight)
        links[f"transformer/{weight.name}"] = weight.resolve()

    if output.exists() or output.is_symlink():
        previous_config = output / "transformer" / "config.json"
        expected = {previous_config.parent / weight.name for weight in weights}
        if (
            previous_config.is_file()
            and set(previous_config.parent.iterdir()) == expected | {previous_config}
            and all((output / name).resolve() == source for name, source in links.items())
            and json.loads(previous_config.read_text(encoding="utf-8")) == config
        ):
            return output.resolve()
        raise FileExistsError(f"An incompatible assembly already exists at {output}. Select a new output directory.")

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}.", dir=output.parent) as temp:
        staging = Path(temp) / "model"
        (staging / "transformer").mkdir(parents=True)
        for name, source in links.items():
            (staging / name).symlink_to(source)
        (staging / "transformer" / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        staging.rename(output)
    return output.resolve()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--trained", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(assemble(args.base, args.trained, args.output))


if __name__ == "__main__":
    main()
