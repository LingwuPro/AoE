"""Extract a conda-v2 package into an isolated runtime directory."""

from __future__ import annotations

import argparse
import io
import tarfile
import zipfile
from pathlib import Path

import zstandard


# Inputs are a conda archive and output directory; output is its validated package payload.
def main() -> None:
    """Extract the package payload while rejecting paths outside the output root."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    output_root = args.output.resolve()
    with zipfile.ZipFile(args.archive) as outer:
        package_name = next(name for name in outer.namelist() if name.startswith("pkg-") and name.endswith(".tar.zst"))
        package_bytes = zstandard.ZstdDecompressor().decompress(outer.read(package_name))
    with tarfile.open(fileobj=io.BytesIO(package_bytes)) as package:
        for member in package.getmembers():
            destination = (output_root / member.name).resolve()
            if not destination.is_relative_to(output_root):
                raise ValueError(f"unsafe package path: {member.name}")
        package.extractall(output_root)


if __name__ == "__main__":
    main()
