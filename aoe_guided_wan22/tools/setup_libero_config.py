"""Create a non-interactive LIBERO path configuration for cluster jobs."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml


# Inputs are the LIBERO checkout and output directory; output is config.yaml.
def main() -> None:
    """Write the official path keys before importing LIBERO."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--libero-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    benchmark_root = args.libero_root.resolve() / "libero" / "libero"
    if not (benchmark_root / "__init__.py").is_file():
        raise FileNotFoundError(benchmark_root)
    args.output.mkdir(parents=True, exist_ok=True)
    datasets_root = args.output.resolve() / "datasets"
    datasets_root.mkdir(exist_ok=True)
    config = {
        "benchmark_root": str(benchmark_root),
        "bddl_files": str(benchmark_root / "bddl_files"),
        "init_states": str(benchmark_root / "init_files"),
        "datasets": str(datasets_root),
        "assets": str(benchmark_root / "assets"),
    }
    (args.output / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    print(args.output / "config.yaml", flush=True)


if __name__ == "__main__":
    main()
