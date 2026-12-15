"""Build ONE norm_stats.json per <embodiment>/<task> leaf dataset.

Per the user's instruction: one norm json per task (NOT a single dataset-wide
norm), and the source data is treated as strictly read-only -- all outputs go to
this package's workspace (``out/norm/`` by default), never the dataset root.

Default granularity = per-source self-norm with source := task (spec §4.1). The
scale_s for a task is quantile_q(||dp||) over the base-frame translation deltas
pooled across all that task's episodes and arms.

For image-equalized labels, use ``--scale-mode geometric-px --unit-px U`` with a
camera-scale manifest that provides px_per_m. Then scale_s=U/px_per_m, so
normalized length 1 corresponds to U pixels in that task/camera image. The
physical length of that 1 is allowed to differ across cameras.

Usage:
    python -m canonical_action.build_norm \
        --root /.../RoboCOIN-all-aligned \
        --out  canonical_action/out/norm \
        --max-episodes 20            # subset for a quick trial; omit for all
        --tasks Split_aloha_S1/pour_rice ...   # optional explicit subset

    python -m canonical_action.data.build_norm \
        --root /.../AgiBotWorld-Beta-all-aligned \
        --out canonical_action/out/norm_px \
        --scale-mode geometric-px --unit-px 80 \
        --camera-scale-json camera_scale.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from ..core import geometry as geo
from ..core import normalize as nz
from . import lerobot_data as lr


PER_SOURCE_MODES = {"per-source", "per-task", "per-source-self-norm"}
FIXED_METRIC_MODES = {"fixed-metric", "metric", "fixed"}
GEOMETRIC_MODES = {"geometric-px", "geometric", "camera-geometric"}


def _canonical_scale_mode(mode: str) -> str:
    mode = mode.strip().lower()
    if mode in PER_SOURCE_MODES:
        return "per-source-self-norm"
    if mode in FIXED_METRIC_MODES:
        return "fixed-metric"
    if mode in GEOMETRIC_MODES:
        return "geometric-px"
    raise ValueError(
        f"unknown scale mode {mode!r}; expected one of "
        "per-source-self-norm, fixed-metric, geometric-px"
    )


def _load_camera_scale_manifest(path: str | None) -> dict:
    if not path:
        return {}
    return json.loads(Path(path).read_text())


def _coerce_px_per_m(value) -> tuple[float, dict]:
    """Accept compact or explicit camera-scale entries.

    Supported forms:
      1200.0
      {"px_per_m": 1200.0, "camera": "observation.images.head"}
      {"box_px": 96.0, "ref_m": 0.08}
    """
    if isinstance(value, (int, float)):
        px_per_m = float(value)
        meta = {"px_per_m": px_per_m}
    elif isinstance(value, dict):
        meta = dict(value)
        if "px_per_m" in meta:
            px_per_m = float(meta["px_per_m"])
        elif "box_px" in meta and "ref_m" in meta:
            px_per_m = float(meta["box_px"]) / float(meta["ref_m"])
            meta["px_per_m"] = px_per_m
        else:
            raise ValueError("camera-scale entry needs px_per_m or box_px/ref_m")
    else:
        raise ValueError(f"unsupported camera-scale entry: {value!r}")
    if px_per_m <= 0:
        raise ValueError(f"px_per_m must be positive, got {px_per_m}")
    return px_per_m, meta


def _lookup_camera_scale(manifest: dict, task: lr.TaskRef) -> tuple[float, dict, str]:
    """Find a px_per_m entry for a task.

    Lookup order is specific-to-general, so one manifest can mix per-task,
    embodiment-level, and default calibration.
    """
    keys = [
        task.name,
        f"{task.embodiment}/{task.task}",
        task.task,
        task.embodiment,
        "default",
    ]
    tables = []
    for name in ("tasks", "sources", "embodiments"):
        if isinstance(manifest.get(name), dict):
            tables.append(manifest[name])
    tables.append(manifest)
    for table in tables:
        for key in keys:
            if key in table:
                px_per_m, meta = _coerce_px_per_m(table[key])
                return px_per_m, meta, key
    raise KeyError(
        f"no camera scale for {task.name}; add '{task.name}' or 'default' "
        "to the --camera-scale-json manifest"
    )


def task_translation_deltas(task: lr.TaskRef, max_episodes: int | None, stride: int) -> np.ndarray:
    """Pool ||dp||-bearing 10-d deltas across all episodes/arms of a task."""
    chunks = []
    n_traj = 0
    for frames in lr.iter_task_arm_trajectories(task, max_episodes=max_episodes):
        d, _ = _traj_deltas(frames, stride)
        if len(d):
            chunks.append(d)
            n_traj += 1
    if not chunks:
        return np.zeros((0, geo.ACTION_DIM)), 0
    return np.concatenate(chunks), n_traj


def _traj_deltas(frames, stride):
    from ..core.pipeline import trajectory_deltas
    return trajectory_deltas(frames, stride)


def build_task_norm(
    task: lr.TaskRef,
    out_dir: Path,
    max_episodes: int | None,
    scale_q: float,
    stride: int,
    scale_mode: str = "per-source-self-norm",
    unit_m: float = 0.10,
    unit_px: float = 80.0,
    camera_scale_manifest: dict | None = None,
) -> dict:
    t0 = time.time()
    scale_mode = _canonical_scale_mode(scale_mode)
    deltas, n_traj = task_translation_deltas(task, max_episodes, stride)
    if len(deltas) == 0:
        return {"task": task.name, "status": "empty"}

    norms = nz.translation_norms(deltas)
    camera_meta = None
    if scale_mode == "per-source-self-norm":
        scale_s = nz.source_scale(deltas, q=scale_q)
    elif scale_mode == "fixed-metric":
        scale_s = nz.fixed_metric_scale(unit_m)
    elif scale_mode == "geometric-px":
        manifest = camera_scale_manifest or {}
        px_per_m, camera_meta, matched_key = _lookup_camera_scale(manifest, task)
        scale_s, implied_unit_m = nz.geometric_pixel_scale(px_per_m, unit_px)
        camera_meta = {
            **camera_meta,
            "matched_key": matched_key,
            "unit_px": float(unit_px),
            "implied_unit_m": float(implied_unit_m),
        }
    else:
        raise AssertionError(f"unhandled scale_mode {scale_mode}")

    stats = nz.NormStats(
        scale_mode=scale_mode,
        per_source_scale={task.name: scale_s},
    )
    # attach trial provenance (kept inside our own json, not the dataset)
    payload = json.loads(json.dumps(stats.__dict__, default=lambda o: o))
    payload["source"] = "task"
    payload["embodiment"] = task.embodiment
    payload["task_name"] = task.task
    payload["n_arm_trajectories"] = int(n_traj)
    payload["n_delta_samples"] = int(len(deltas))
    payload["scale_s"] = float(scale_s)
    payload["scale_quantile"] = float(scale_q)
    payload["stride"] = int(stride)
    payload["unit_m"] = float(unit_m) if scale_mode == "fixed-metric" else None
    payload["unit_px"] = float(unit_px) if scale_mode == "geometric-px" else None
    if camera_meta is not None:
        payload["camera_scale"] = camera_meta
    payload["dp_norm_stats"] = {
        "p50": float(np.quantile(norms, 0.5)),
        "p90": float(np.quantile(norms, 0.9)),
        "max": float(np.max(norms)),
        "mean": float(np.mean(norms)),
    }
    payload["max_episodes_used"] = (-1 if max_episodes is None else int(max_episodes))

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{task.name}.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))

    return {
        "task": task.name,
        "status": "ok",
        "scale_s": scale_s,
        "n_samples": len(deltas),
        "n_traj": n_traj,
        "secs": round(time.time() - t0, 1),
        "out": str(out_path),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="canonical_action/out/norm")
    ap.add_argument("--max-episodes", type=int, default=None,
                    help="cap episodes per task for a quick trial; omit for all")
    ap.add_argument("--scale-q", type=float, default=0.5)
    ap.add_argument("--scale-mode", default="per-source-self-norm",
                    choices=["per-source-self-norm", "per-source", "per-task",
                             "fixed-metric", "metric", "fixed",
                             "geometric-px", "geometric", "camera-geometric"],
                    help="per-task statistical scale, fixed metric unit, or camera-grounded metric unit")
    ap.add_argument("--unit-m", type=float, default=0.10,
                    help="physical meters represented by normalized translation length 1")
    ap.add_argument("--unit-px", type=float, default=80.0,
                    help="image pixels represented by normalized translation length 1 "
                         "for --scale-mode geometric-px")
    ap.add_argument("--camera-scale-json", default=None,
                    help="JSON manifest with px_per_m entries for --scale-mode geometric-px")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--tasks", nargs="*", default=None,
                    help="optional explicit 'embodiment/task' subset")
    ap.add_argument("--limit-tasks", type=int, default=None,
                    help="process only the first N discovered tasks")
    args = ap.parse_args()

    all_tasks = lr.find_tasks(args.root)
    if args.tasks:
        want = set(args.tasks)
        all_tasks = [t for t in all_tasks if f"{t.embodiment}/{t.task}" in want]
    if args.limit_tasks:
        all_tasks = all_tasks[: args.limit_tasks]

    out_dir = Path(args.out)
    scale_mode = _canonical_scale_mode(args.scale_mode)
    camera_scale_manifest = _load_camera_scale_manifest(args.camera_scale_json)
    if scale_mode == "geometric-px" and not camera_scale_manifest:
        raise ValueError("--scale-mode geometric-px requires --camera-scale-json")
    print(f"discovered {len(all_tasks)} task(s); writing per-task norm json -> {out_dir}/")
    print(f"scale_mode={scale_mode} unit_m={args.unit_m:g} unit_px={args.unit_px:g}")
    rows = []
    for i, task in enumerate(all_tasks):
        res = build_task_norm(
            task, out_dir, args.max_episodes, args.scale_q, args.stride,
            scale_mode=scale_mode,
            unit_m=args.unit_m,
            unit_px=args.unit_px,
            camera_scale_manifest=camera_scale_manifest,
        )
        rows.append(res)
        if res["status"] == "ok":
            print(f"[{i+1}/{len(all_tasks)}] {task.name:50s} "
                  f"scale_s={res['scale_s']:.5f}  n={res['n_samples']:>7d}  "
                  f"traj={res['n_traj']:>4d}  {res['secs']}s")
        else:
            print(f"[{i+1}/{len(all_tasks)}] {task.name:50s} {res['status']}")

    ok = [r for r in rows if r["status"] == "ok"]
    print(f"\nwrote {len(ok)} norm json(s) to {out_dir}/  (one per task)")


if __name__ == "__main__":
    main()
