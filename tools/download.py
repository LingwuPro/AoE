"""Fetch one AoE release from ModelScope, resume partial downloads and verify SHA-256."""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

# Only the tensor archive and (where supplied) the corresponding calibration.
RELEASES = {
    "AoE-Base": {
        "aoe_base.pt": (2287628573, "ae8c2d70beb2c0488383d68347d7e10cd55c8251d45180de8f38d01ff08f85ff"),
    },
    "AoE-16fps": {
        "aoe_teacher_final.pt": (2287717789, "be6eff3e11cda4a0db3f187b9d75941ea408f127b164209dbb147eff4a9be50b"),
        "aoe_teacher_confidence.json": (23764, "8381203f0305db52ab62b953b45eea75663c2f31cb73fc67ba7ec5d9083514b5"),
    },
    "AoE-Native": {
        "aoe_teacher_final.pt": (2287717789, "1cebbdc6f00ed76a4d455c2ed71bd03569bb9e519610717ca9691ae3e185dd75"),
        "aoe_teacher_confidence.json": (12376, "28ad9aee2c78451077fef002a4cbaf8c7deba051c1d6f752f23ece270f6a3369"),
    },
}


def digest(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as src:
        for chunk in iter(lambda: src.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def fetch(url: str, dest: Path, size: int, sha: str, *, verify_only: bool = False) -> None:
    if dest.exists():
        if dest.stat().st_size != size or digest(dest) != sha:
            raise ValueError(f"Unexpected size or SHA-256 for {dest}. Move it aside before downloading again.")
        return
    if verify_only:
        raise FileNotFoundError(f"Missing file: {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_suffix(dest.suffix + ".part")
    offset = partial.stat().st_size if partial.exists() else 0
    if offset > size:
        raise ValueError(f"Oversize partial download: {partial}. Move it aside and retry.")
    if offset < size:
        req = Request(url, headers={"Range": f"bytes={offset}-"} if offset else {})
        with urlopen(req, timeout=90) as response:
            if response.status == 200:
                # Some object stores ignore Range and return the whole archive.
                offset = 0
            elif response.status != 206 or not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                raise ValueError(f"Unexpected byte range for {dest.name}")
            with partial.open("ab" if offset else "wb") as out:
                written = offset
                for block in iter(lambda: response.read(1024 * 1024), b""):
                    written += len(block)
                    if written > size:
                        raise ValueError(f"Response too large for {dest.name}. Check the release version.")
                    out.write(block)
                    if written == size or written // 2**26 != (written - len(block)) // 2**26:
                        print(f"{dest.name}  {written / size:.1%}", file=sys.stderr)
    if partial.stat().st_size != size:
        raise ValueError(f"Incomplete download: {partial}. Run the same command to resume.")
    if digest(partial) != sha:
        partial.unlink()
        raise ValueError(f"SHA-256 mismatch for {dest.name}. Discarded the partial file.")
    partial.replace(dest)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=(*RELEASES, "all"))
    parser.add_argument("--root", type=Path, default=Path("checkpoints"), help="Parent of the AoE-* folders")
    parser.add_argument("--verify-only", action="store_true", help="Check local files without network access")
    args = parser.parse_args()
    for model in RELEASES if args.model == "all" else [args.model]:
        for name, (size, sha) in RELEASES[model].items():
            url = f"https://www.modelscope.cn/models/LingwuPro/{model}/resolve/master/{name}"
            dest = args.root / model / name
            try:
                fetch(url, dest, size, sha, verify_only=args.verify_only)
            except (OSError, ValueError, URLError) as exc:
                parser.exit(1, f"{model}: {exc}\n")
            print(f"Verified  {dest}")


if __name__ == "__main__":
    main()
