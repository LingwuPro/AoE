"""Create an isolated LIBERO path configuration for geometry collection."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml


# Input is a LIBERO checkout; output is an isolated config.yaml directory.
def main() -> None:
    """Write paths expected by LIBERO without touching the user's global config."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--libero-root", type=Path, required=True)
    parser.add_argument("--datasets-root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    package_root = args.libero_root.resolve() / "libero" / "libero"
    if not package_root.is_dir():
        raise FileNotFoundError(package_root)
    datasets_root = args.libero_root.resolve() / "libero" / "datasets"
    if args.datasets_root is not None:
        datasets_root = args.datasets_root.resolve()
    payload = {
        "benchmark_root": str(package_root),
        "bddl_files": str(package_root / "bddl_files"),
        "init_states": str(package_root / "init_files"),
        "datasets": str(datasets_root),
        "assets": str(package_root / "assets"),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "config.yaml").write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")


if __name__ == "__main__":
    main()
