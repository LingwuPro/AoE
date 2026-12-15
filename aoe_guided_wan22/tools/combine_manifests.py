"""Combine benchmark manifests while preserving their existing episode splits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


# Input is two or more JSONL manifests; output is one duplicate-free JSONL manifest.
def main() -> None:
    """Merge by domain and episode identifier without computing source fingerprints."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    seen = set()
    for path in args.input:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                key = (row["domain"], row["episode_id"])
                if key in seen:
                    raise ValueError(f"duplicate episode: {key}")
                seen.add(key)
                rows.append(row)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({"episodes": len(rows), "domains": sorted({row["domain"] for row in rows})}))


if __name__ == "__main__":
    main()
