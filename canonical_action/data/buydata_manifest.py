"""Build a SHUFFLED manifest of every buy_data leaf to hand-label, across one or more
suppliers. The label tool consumes this so you just label straight through in a random
order — no manual leaf picking, and "label as far as you like, use as far as you got"
(the solver only fits the leaves you actually labeled).

Each --supplier is  src,preset,cam,tagprefix  (cam optional -> head).
  python -m canonical_action.data.buydata_manifest \
    --supplier /.../buy_data/bodeng/0622/松灵,cartesian,head,songling \
    --supplier /.../buy_data/xingzhi0630,kuavo,head,xz0630 \
    --out canonical_action/out/buydata_calib/manifest.json --seed 0

Manifest: [{tag, path, cam, preset, supplier}, ...] shuffled. Read-only on source.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random


def leaves(src: str) -> list[str]:
    infos = sorted(glob.glob(os.path.join(src, "**", "meta", "info.json"), recursive=True))
    return [os.path.dirname(os.path.dirname(i)) for i in infos]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--supplier", action="append", required=True,
                    help="src,preset,cam,tagprefix (cam optional)")
    ap.add_argument("--out", default="canonical_action/out/buydata_calib/manifest.json")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    entries = []
    for spec in args.supplier:
        parts = spec.split(",")
        src, preset = parts[0], parts[1]
        cam = parts[2] if len(parts) > 2 and parts[2] else "head"
        prefix = parts[3] if len(parts) > 3 else os.path.basename(src.rstrip("/"))
        ls = leaves(src)
        for i, p in enumerate(ls):
            entries.append({"tag": f"{prefix}_{i:05d}", "path": os.path.abspath(p),
                            "cam": cam, "preset": preset, "supplier": prefix})
        print(f"[manifest] {prefix}: {len(ls)} leaves ({preset}, {cam}) under {src}")

    random.Random(args.seed).shuffle(entries)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(entries, open(args.out, "w"), indent=2)
    print(f"[manifest] wrote {len(entries)} shuffled leaves -> {args.out}")
