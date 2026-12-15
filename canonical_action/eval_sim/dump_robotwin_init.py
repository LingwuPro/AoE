"""Dump RoboTwin sim INIT frames + sidecars for DreamGen video generation (easy + hard).

RoboTwin analogue of eval_sim/dump_libero_init.py. For each task_config (demo_clean = easy,
demo_randomized = hard) and each task, reset the sim (setup_demo(seed)) and capture the
FRAME-0 head_camera RGB + the scene's static camera K/E + both arms' initial EE pose. Writes
the layout gen_dreams_cosmos.py consumes:

    <out>/<config>/init_frames/<tag>.png        # Cosmos prompt image (480^2, square)
    <out>/<config>/init/<tag>.npz               # K, E, L/R anchor pos/rot/grip,
                                                #   instruction, resolution
    tag = "<config>__<task>_seed{s}"

The instruction (Cosmos text prompt) is read from the RoboTwin_av1_all/Clean LeRobot
dataset's <task>/meta/tasks.jsonl (tasks[0]) so it matches the captions the world model
was trained on. head_camera is center-cropped to square then resized to `--resolution`
(480, matching the 480^2 cosmos training data) -- no flip (sim + dataset share orientation).

Run in the ROBOTWIN env (SAPIEN), same as rollout_robotwin.py:
    export ROBOTWIN_PATH=/path/to ; cd $ROBOTWIN_PATH
    export PYTHONPATH=$ROBOTWIN_PATH:$MAE
    $ROBOTWIN_PYTHON -m canonical_action.eval_sim.dump_robotwin_init \
        --config demo_clean --tasks all --num-inits 5 --resolution 480 \
        --datasets /path/to \
        --out canonical_action/out/dreamgen/init_robotwin
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path

import cv2
import numpy as np

from .rollout_robotwin import _make_env, _load_cfg, _obs_head_and_arms


def _all_tasks(robotwin_path: str) -> list[str]:
    envs = glob.glob(os.path.join(robotwin_path, "envs", "*.py"))
    names = [os.path.splitext(os.path.basename(p))[0] for p in envs]
    return sorted(n for n in names if not n.startswith("_") and n != "utils")


def _instruction(datasets: str, task: str) -> str:
    """Representative language for a task from the Clean LeRobot tasks.jsonl (tasks[0])."""
    tj = os.path.join(datasets, task, "meta", "tasks.jsonl")
    try:
        with open(tj) as f:
            for line in f:
                line = line.strip()
                if line:
                    return (json.loads(line).get("task") or "").strip()
    except Exception:
        pass
    return task.replace("_", " ")


def _square480(img: np.ndarray, size: int) -> np.ndarray:
    h, w = img.shape[:2]
    s = min(h, w)
    y0 = (h - s) // 2; x0 = (w - s) // 2
    img = img[y0:y0 + s, x0:x0 + s]
    if img.shape[0] != size:
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(img)


def dump_task(task, config, datasets, out_root, num_inits, resolution, seed0, max_tries):
    fr_dir = Path(out_root) / config / "init_frames"
    nz_dir = Path(out_root) / config / "init"
    fr_dir.mkdir(parents=True, exist_ok=True); nz_dir.mkdir(parents=True, exist_ok=True)
    instr = _instruction(datasets, task)
    got, s, tries = 0, seed0, 0
    while got < num_inits and tries < max_tries:
        tries += 1; cur = s; s += 1
        tag = f"{config}__{task}_seed{cur}"
        if (nz_dir / f"{tag}.npz").exists() and (fr_dir / f"{tag}.png").exists():
            got += 1; continue
        try:
            env = _make_env(task); cfg = _load_cfg(task, config)
            cfg["save_freq"] = 15; cfg["save_data"] = True
            env.setup_demo(now_ep_num=0, seed=cur, is_test=True, **cfg)
            obs = env.get_obs()
            head, arms = _obs_head_and_arms(obs)                 # head RGB, {0:(pos,rot,grip),1:...}
            hc = obs["observation"]["head_camera"]
            K = np.asarray(hc["intrinsic_cv"], dtype=np.float64).reshape(3, 3)
            E = np.eye(4); E[:3, :4] = np.asarray(hc["extrinsic_cv"], dtype=np.float64).reshape(3, 4)
            env.close_env()
        except Exception as e:
            print(f"[skip] {tag}: {type(e).__name__} {e}")
            try: env.close_env()
            except Exception: pass
            continue
        frame = _square480(head, resolution)
        cv2.imwrite(str(fr_dir / f"{tag}.png"), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        np.savez(nz_dir / f"{tag}.npz",
                 K=K, E=E, resolution=resolution, instruction=instr, config=config, task=task,
                 L_pos=arms[0][0], L_rot=arms[0][1], L_grip=arms[0][2],
                 R_pos=arms[1][0], R_rot=arms[1][1], R_grip=arms[1][2])
        got += 1
    print(f"[ok] {config}/{task}: '{instr}' -> {got} inits ({tries} tries)")
    return got


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="demo_clean", help="demo_clean (easy) | demo_randomized (hard)")
    ap.add_argument("--tasks", nargs="+", default=["all"])
    ap.add_argument("--datasets", required=True, help="RoboTwin Clean dir (for per-task instruction)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--num-inits", type=int, default=5, help="init states (seeds) per task")
    ap.add_argument("--resolution", type=int, default=480)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--max-seed-tries", type=int, default=40)
    ap.add_argument("--max-tasks", type=int, default=0)
    args = ap.parse_args()

    rt = os.environ.get("ROBOTWIN_PATH", os.getcwd())
    tasks = _all_tasks(rt) if args.tasks == ["all"] else args.tasks
    if args.max_tasks > 0:
        tasks = tasks[: args.max_tasks]
    print(f"[dump_robotwin_init] config={args.config} tasks={len(tasks)} inits/task={args.num_inits}")
    total = 0
    for t in tasks:
        total += dump_task(t, args.config, args.datasets, args.out,
                           args.num_inits, args.resolution, args.seed0, args.max_seed_tries)
    print(f"[done] {args.config}: {total} init frames+sidecars -> {args.out}/{args.config}")


if __name__ == "__main__":
    main()
