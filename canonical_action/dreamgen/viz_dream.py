"""Tile dream video frames into a single comparison PNG for quick visual inspection.

Given the init frame (Cosmos prompt) and one or more dream mp4s, sample N evenly-spaced
frames from each and stack rows: [init | dream_a frames...], [dream_b ...]. Writes one
PNG you can scp/open.

Usage (any env with cv2):
    python -m canonical_action.dreamgen.viz_dream --out preview.png \
        --init init_frames/<tag>.png \
        --dream iter500=<...>.mp4 --dream iter1500=<...>.mp4 --n 8
"""
from __future__ import annotations

import argparse
import os

import cv2
import numpy as np


def _sample(mp4, n):
    cap = cv2.VideoCapture(mp4)
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    if not frames:
        return []
    idx = np.linspace(0, len(frames) - 1, n).astype(int)
    return [frames[i] for i in idx]


def _label(img, text):
    img = img.copy()
    cv2.rectangle(img, (0, 0), (img.shape[1], 22), (0, 0, 0), -1)
    cv2.putText(img, text, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--init", default=None, help="init frame png (Cosmos prompt)")
    ap.add_argument("--dream", action="append", default=[], help="name=path.mp4 (repeatable)")
    ap.add_argument("--n", type=int, default=8, help="frames sampled per dream")
    ap.add_argument("--cell", type=int, default=192, help="cell size px")
    args = ap.parse_args()

    C = args.cell
    rows = []
    for spec in args.dream:
        name, path = spec.split("=", 1)
        fs = _sample(path, args.n)
        if not fs:
            print(f"[warn] no frames in {path}"); continue
        cells = []
        # optional leading init frame on each row for reference
        if args.init and os.path.exists(args.init):
            ini = cv2.resize(cv2.imread(args.init), (C, C))
            cells.append(_label(ini, "init"))
        for i, f in enumerate(fs):
            f = cv2.resize(f, (C, C))
            cells.append(_label(f, f"{name} f{i}"))
        rows.append(np.hstack(cells))
    if not rows:
        raise SystemExit("no dreams to tile")
    w = max(r.shape[1] for r in rows)
    rows = [np.pad(r, ((0, 0), (0, w - r.shape[1]), (0, 0)), constant_values=32) for r in rows]
    grid = np.vstack(rows)
    cv2.imwrite(args.out, grid)
    print(f"[ok] wrote {args.out}  ({grid.shape[1]}x{grid.shape[0]})")


if __name__ == "__main__":
    main()
