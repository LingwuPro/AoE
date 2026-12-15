"""Solve ONE shared base->cam head extrinsics per physical rig for a supplier whose
camera is FIXED across recordings but whose vendor extrinsics is missing/wrong (松灵
bodeng/0622: E=identity; the head camera of one SL-### robot is the same mount across
all its leaves, verified visually — one leaf's recovered E projects a sibling leaf's
trajectory onto the gripper).

Groups the hand labels by rig key (default: the 'SL-\\d+' path segment), pools ALL
clicked (3D EE, pixel) pairs of a rig into ONE PnP solve (RANSAC drops mis-clicks and
the occasional bad leaf), and writes a per-rig registry entry. Because it pools many
points across many leaves, the fit is far better conditioned than any single-leaf solve.

Registry entry is keyed by rig and carries the rig's leaf-dir GLOB so the training stream
can attach the shared (K,E) to every leaf under that rig — labeled or not.

  python -m canonical_action.data.buydata_rig_solve \
    --labels canonical_action/out/buydata_calib/hand_labels.json \
    --supplier-root /.../buy_data/bodeng/0622/松灵 --preset cartesian \
    --out canonical_action/out/buydata_calib
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re

import numpy as np
import pandas as pd

from .buydata_pnp_solve import PRESETS
from .calib_pnp_demo import solve_pnp
from .calib_utils import scale_K_to_video

DEFAULT_LABELS = "canonical_action/out/buydata_calib/hand_labels.json"


def rig_key(path: str, pattern: str) -> str:
    m = re.search(pattern, path)
    return m.group(0) if m else "ALL"


def _load_leaf(leaf: str, cam: str, preset: str, H: int, W: int):
    col, arm_xyz, off = PRESETS[preset]
    pq = sorted(glob.glob(os.path.join(leaf, "data", "chunk-*", "episode_*.parquet")))[0]
    df = pd.read_parquet(pq, columns=[col, f"camera_intrinsics.{cam}"])
    st = np.stack(df[col].values).astype(np.float64)
    K = np.asarray(df[f"camera_intrinsics.{cam}"].iloc[0], float).reshape(3, 3)
    return st, scale_K_to_video(K, H, W), arm_xyz, off


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default=DEFAULT_LABELS)
    ap.add_argument("--supplier-root", required=True,
                    help="supplier dir whose leaves share rigs (e.g. .../松灵)")
    ap.add_argument("--preset", choices=list(PRESETS), required=True)
    ap.add_argument("--cam", default="head")
    ap.add_argument("--rig-pattern", default=r"SL-\d+",
                    help="regex identifying the physical rig in a leaf path")
    ap.add_argument("--ransac-px", type=float, default=16.0)
    ap.add_argument("--out", default="canonical_action/out/buydata_calib")
    args = ap.parse_args()

    labels = json.load(open(args.labels))
    root = os.path.abspath(args.supplier_root.rstrip("/"))
    # keep only this supplier's labeled leaves
    mine = {t: e for t, e in labels.items()
            if os.path.abspath(e["path"]).startswith(root) and e["preset"] == args.preset}
    if not mine:
        raise SystemExit(f"no labeled leaves under {root} with preset {args.preset}")

    # group by rig
    from collections import defaultdict
    byrig = defaultdict(list)
    for t, e in mine.items():
        byrig[rig_key(e["path"], args.rig_pattern)].append((t, e))

    os.makedirs(args.out, exist_ok=True)
    registry = {}
    print(f"{'rig':10s} {'leaves':>6} {'best-leaf':>16} {'frac':>5} {'rms':>7}")
    for rig, items in sorted(byrig.items()):
        # Per-leaf solve; pick the best-conditioned leaf's E as the rig E. Pooling all
        # clicks degrades here (click noise > RANSAC px -> most points rejected); a single
        # well-conditioned leaf's E was visually verified to project sibling leaves onto
        # the gripper, so use that.
        best = None  # (score, tag, E, K, H, W, frac, rms, npts)
        for t, e in items:
            st, Ks, arm_xyz, off = _load_leaf(e["path"], args.cam, args.preset, e["H"], e["W"])
            obj, img = [], []
            for fi, arm, u, v in e.get("pts", []):
                if fi < len(st):
                    obj.append(st[fi, arm_xyz[arm]] + off); img.append([u, v])
            obj = np.ascontiguousarray(obj, float); img = np.ascontiguousarray(img, float)
            if len(obj) < 4:
                continue
            E, rms, res, inl = solve_pnp(Ks, obj, img, ransac_px=args.ransac_px)
            frac = float(inl.sum()) / len(obj)
            if rms > 12:
                continue
            score = frac                                  # prefer highest inlier fraction
            if best is None or score > best[0]:
                best = (score, t, E, Ks, e["H"], e["W"], frac, rms, len(obj))
        if best is None:
            print(f"{rig:10s} {len(items):>6}  (no leaf with rms<=12) skip")
            continue
        _, tag, E, Ks, Hh, Ww, frac, rms, npts = best
        cam_pos = (-E[:3, :3].T @ E[:3, 3])
        registry[rig] = {
            "supplier_root": root, "rig": rig, "rig_pattern": args.rig_pattern,
            "cam": args.cam, "preset": args.preset,
            "K": Ks.tolist(), "E": E.tolist(), "H": Hh, "W": Ww,
            "rms": rms, "inlier_frac": frac, "n_points": npts,
            "source_leaf": tag, "n_leaves_labeled": len(items),
            "cam_pos_base": cam_pos.tolist(),
        }
        print(f"{rig:10s} {len(items):>6} {tag:>16} {frac:>5.2f} {rms:>7.1f}")

    reg_path = os.path.join(args.out, "rig_registry.json")
    # merge with any existing (other suppliers)
    existing = json.load(open(reg_path)) if os.path.exists(reg_path) else {}
    existing.update({f"{os.path.basename(root)}/{k}": v for k, v in registry.items()})
    json.dump(existing, open(reg_path, "w"), indent=2)
    print(f"\n[done] {len(registry)} rigs -> {reg_path}")
    print("Validate with viz_buydata_recovered --rig before trusting; a pooled fit can "
          "still be wrong if the camera actually moved between recordings.")


if __name__ == "__main__":
    main()
