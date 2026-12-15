#!/usr/bin/env python
"""Pick a DIVERSE set of xingzhi datasets to hand-label (seed set for a gripper
keypoint detector).

Each dataset needs its own base->cam E (verified: E is NOT shareable even within a
vendor-E cluster), so to train a detector that generalizes we want the labeled seed
set to span as many distinct head geometries / scenes as possible -- not a random
draw dominated by the 822-dataset cluster 0.

Strategy: greedy max-min on the vendor head extrinsics. Start from the already-labeled
datasets (so we extend, not repeat), then repeatedly add the dataset whose vendor E is
FARTHEST (max-min L-inf distance) from everything picked so far. This spreads picks
across the 69 vendor-E clusters and the long tail. Reproducible (no randomness).

Prints absolute .../lerobot paths, one per line, for label_xingzhi.sh to consume.

Run:
  python -m canonical_action.data.xingzhi_select --count 30
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

BUY_ROOT = os.environ.get("XINGZHI_ROOT", "data/xingzhi")
LABELS_JSON = "canonical_action/out/xingzhi_calibcheck/hand_labels.json"


def _collect_vendor_E(buy_root: str) -> dict[str, tuple[str, np.ndarray]]:
    """dataset_id -> (lerobot_path, vendor head E flattened 16-d)."""
    out = {}
    for ds in sorted(glob.glob(os.path.join(buy_root, "part*", "*"))):
        dl = os.path.join(ds, "lerobot")
        pqs = glob.glob(os.path.join(dl, "data", "chunk-*", "episode_*.parquet"))
        if not pqs:
            continue
        try:
            E = np.asarray(pd.read_parquet(sorted(pqs)[0], columns=["camera_extrinsics.head"])
                           ["camera_extrinsics.head"].iloc[0], float).reshape(16)
        except Exception:
            continue
        out[os.path.basename(ds)] = (dl, E)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--buy-root", default=BUY_ROOT)
    ap.add_argument("--count", type=int, default=30, help="total datasets to end up with")
    ap.add_argument("--labels", default=LABELS_JSON)
    ap.add_argument("--include-labeled", action="store_true",
                    help="also print the already-labeled datasets (default: only NEW ones)")
    args = ap.parse_args()

    cat = _collect_vendor_E(args.buy_root)
    if not cat:
        raise SystemExit(f"no datasets under {args.buy_root}")
    ids = list(cat)
    E = np.stack([cat[i][1] for i in ids])                       # (N,16)

    # seed the greedy with already-labeled datasets so we EXTEND coverage
    labeled = set()
    if os.path.exists(args.labels):
        try:
            labeled = set(json.load(open(args.labels)).keys())
        except Exception:
            pass
    picked = [i for i, d in enumerate(ids) if d in labeled]
    if not picked:                                               # nothing labeled yet -> start from dataset 0
        picked = [0]

    # greedy max-min on L-inf distance in vendor-E space
    picked_set = set(picked)
    # distance of every dataset to the nearest already-picked
    dmin = np.full(len(ids), np.inf)
    for p in picked:
        dmin = np.minimum(dmin, np.abs(E - E[p]).max(axis=1))
    target_new = max(0, args.count - len(labeled))
    new_idx = []
    for _ in range(target_new):
        cand = int(np.argmax(dmin))
        if dmin[cand] <= 0:                                      # exhausted distinct geometries
            break
        new_idx.append(cand); picked_set.add(cand)
        dmin = np.minimum(dmin, np.abs(E - E[cand]).max(axis=1))

    show = (sorted(picked) if args.include_labeled else []) + new_idx
    for k in show:
        print(cat[ids[k]][0])


if __name__ == "__main__":
    main()
