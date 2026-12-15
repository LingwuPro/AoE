"""Estimate per-task px_per_m from calibrated LeRobot datasets.

This builds the ``camera_scale.json`` manifest consumed by ``build_norm.py
--scale-mode geometric-px``. For each task, it projects sampled end-effector
translation deltas into the resolved exterior camera and estimates:

    px_per_m = median(||project(p1)-project(p0)|| / ||p1-p0||)

The result pins normalized length 1 to a fixed image length without requiring a
global physical unit across datasets.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import lerobot_data as lr
from . import calib_utils as cu
from .video_dataset_fast import EXTERIOR_CANDIDATES, _resolve_cam


def _calib_name(video_key: str) -> str:
    prefix = "observation.images."
    return video_key[len(prefix):] if video_key.startswith(prefix) else video_key


def _project(K: np.ndarray, T: np.ndarray, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pts_h = np.concatenate([pts, np.ones((len(pts), 1), dtype=np.float64)], axis=1)
    cam = (T @ pts_h.T).T[:, :3]
    z = cam[:, 2]
    uv = (K @ cam.T).T
    uv = uv[:, :2] / uv[:, 2:3]
    return uv, z


def _decode_positions(cart: np.ndarray, arm: int) -> np.ndarray:
    sl = slice(arm * 6, arm * 6 + 3)
    return np.asarray(cart[:, sl], dtype=np.float64)


def _valid_ratios_for_transform(K: np.ndarray, T: np.ndarray, p0: np.ndarray, p1: np.ndarray) -> np.ndarray:
    uv0, z0 = _project(K, T, p0)
    uv1, z1 = _project(K, T, p1)
    dp_m = np.linalg.norm(p1 - p0, axis=1)
    dp_px = np.linalg.norm(uv1 - uv0, axis=1)
    m = (
        np.isfinite(dp_px)
        & np.isfinite(dp_m)
        & (dp_m > 1e-5)
        & (dp_px > 0.05)
        & (dp_px < 500.0)
        & (z0 > 1e-4)
        & (z1 > 1e-4)
    )
    return dp_px[m] / dp_m[m]


def estimate_task_px_per_m(
    task: lr.TaskRef,
    max_episodes: int | None,
    stride: int,
    max_pairs: int,
) -> dict:
    # Use the SAME exterior camera + resolution-scaled K + extrinsics direction as the
    # training stream (calib_utils.choose_ext_calib), so px_per_m is measured in the
    # exact pixel space the camera_pixel_dz label lives in.
    cc = cu.choose_ext_calib(task, stride)
    if cc is None:
        return {"task": task.name, "status": "missing_calibration"}
    video_key, K_scaled, E_eff, transform, _in_frac, pos_off = cc
    cam = _calib_name(video_key)

    files = lr.episode_parquets(task)
    if max_episodes is not None:
        files = files[:max_episodes]
    n_arms = max(1, lr.cartesian_width(task) // 6)
    ratios: list[np.ndarray] = []
    n_pairs = 0

    for parquet_path in files:
        try:
            df = pd.read_parquet(parquet_path, columns=[lr.CARTESIAN_KEY])
        except Exception:
            continue
        cart = np.stack(df[lr.CARTESIAN_KEY].values).astype(np.float64)
        if len(cart) <= stride:
            continue
        idx = np.arange(0, len(cart) - stride, stride)
        for arm in range(n_arms):
            pos = _decode_positions(cart, arm)
            p0 = pos[idx]
            p1 = pos[idx + stride]
            ratios.append(_valid_ratios_for_transform(K_scaled, E_eff, p0, p1))
            n_pairs += len(idx)
            if n_pairs >= max_pairs:
                break
        if n_pairs >= max_pairs:
            break

    ratios = np.concatenate([r for r in ratios if len(r)]) if any(len(r) for r in ratios) else np.zeros(0)
    if len(ratios) < 10:
        return {
            "task": task.name,
            "status": "insufficient_projected_pairs",
            "camera": video_key,
            "n_valid": int(len(ratios)),
        }

    px_per_m = float(np.median(ratios))
    return {
        "task": task.name,
        "status": "ok",
        "camera": video_key,
        "calibration_camera": cam,
        "px_per_m": px_per_m,
        "n_valid": int(len(ratios)),
        "transform": transform,
        "p10": float(np.quantile(ratios, 0.10)),
        "p90": float(np.quantile(ratios, 0.90)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-episodes", type=int, default=20)
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--max-pairs", type=int, default=20000)
    ap.add_argument("--tasks", nargs="*", default=None)
    args = ap.parse_args()

    tasks: list[lr.TaskRef] = []
    for root in args.root:
        found = lr.find_tasks(root)
        if args.tasks:
            want = set(args.tasks)
            found = [t for t in found if t.name in want or f"{t.embodiment}/{t.task}" in want]
        tasks.extend(found)

    manifest = {
        "version": "1.0",
        "method": "median_projected_ee_delta",
        "stride": int(args.stride),
        "max_episodes": int(args.max_episodes),
        "tasks": {},
        "skipped": {},
    }
    ok = 0
    for i, task in enumerate(tasks):
        res = estimate_task_px_per_m(task, args.max_episodes, args.stride, args.max_pairs)
        if res["status"] == "ok":
            manifest["tasks"][task.name] = {
                "px_per_m": res["px_per_m"],
                "camera": res["camera"],
                "calibration_camera": res["calibration_camera"],
                "n_valid": res["n_valid"],
                "transform": res["transform"],
                "p10": res["p10"],
                "p90": res["p90"],
            }
            ok += 1
            print(f"[{i+1}/{len(tasks)}] {task.name:55s} px_per_m={res['px_per_m']:.2f} n={res['n_valid']}")
        else:
            manifest["skipped"][task.name] = res
            print(f"[{i+1}/{len(tasks)}] {task.name:55s} {res['status']}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(f"\nwrote {ok}/{len(tasks)} camera scale entries -> {out}")


if __name__ == "__main__":
    main()
