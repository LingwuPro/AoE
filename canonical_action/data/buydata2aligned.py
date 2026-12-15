"""Flatten a deeply-nested buy_data supplier subtree into a depth-1 dir of symlinks
so lerobot_data.find_tasks (depth-1/2 only) — used by the training stream,
build_camera_scale and build_norm — discovers every leaf.

Motivation: bodeng/0616/星海图-R1 nests LeRobot leaves 5 levels deep
    星海图-R1/OpenloongData-N/xht-M/<task-text>/<hash>/meta/info.json
which find_tasks never reaches. 星海图's head camera_extrinsics is a REAL, GLOBALLY
CONSTANT base->cam E (verified identical across all 405 leaves; choose_ext_calib gives
in_frac 1.00), so no re-calibration is needed — only the directory structure has to be
made discoverable. We create ONE symlink per leaf:
    <out>/<slug> -> <source leaf dir>
The symlink's target still holds meta/ data/ videos/, so find_tasks sees a depth-1 leaf
and the normal per-episode-E projection path handles it. STRICTLY READ-ONLY on source
(symlinks only; never writes into buy_data).

Run:
  python -m canonical_action.data.buydata2aligned \
    --src /.../buy_data/bodeng/0616/星海图-R1 \
    --out canonical_action/out/buydata2aligned/datasets_bodeng_xinghai
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import os


def flatten(src: str, out: str) -> int:
    os.makedirs(out, exist_ok=True)
    infos = sorted(glob.glob(os.path.join(src, "**", "meta", "info.json"), recursive=True))
    n = 0
    for ij in infos:
        leaf = os.path.dirname(os.path.dirname(ij))          # .../<hash>
        rel = os.path.relpath(leaf, src)
        h = hashlib.md5(rel.encode()).hexdigest()[:6]
        slug = f"{os.path.basename(leaf)}__{h}"              # <hash>__<pathhash> (unique)
        link = os.path.join(out, slug)
        if os.path.islink(link) or os.path.exists(link):
            continue
        os.symlink(os.path.abspath(leaf), link)
        n += 1
    return n


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="deep supplier subtree (one embodiment)")
    ap.add_argument("--out", required=True, help="flat depth-1 dir of symlinks to create")
    args = ap.parse_args()
    n = flatten(args.src, args.out)
    total = len(glob.glob(os.path.join(args.out, "*", "meta", "info.json")))
    print(f"[buydata2aligned] linked {n} new leaves -> {args.out} (total discoverable: {total})")
