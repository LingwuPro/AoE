"""Stage-2 input dump for DreamGen cross-suite generalization (run in the LIBERO env).

DreamGen prompts the (libero_goal-finetuned) video world model with an INITIAL FRAME
+ a language instruction of a *held-out* task to imagine that task's rollout. For each
task of a held-out suite (libero_spatial / libero_object / libero_10) we reset the
LIBERO env to a demo's initial state, render the agentview frame-0 (square, mirrored
to match the Cosmos training orientation), and record the scene's fixed camera + the
robot's true frame-0 EE pose (the MAE-IDM anchor):

    <out>/<suite>/init_frames/<tag>.png        # Cosmos prompt image (square)
    <out>/<suite>/init/<tag>.npz               # K, E, anchor_pos, anchor_rot,
                                               #   anchor_grip, instruction, resolution

tag = "<suite>_task{tid}_demo{i}". These feed:
  gen_dreams_cosmos.py  (init_frames + instruction -> dream mp4)
  make_neural_traj.py from-mp4 / gen_dream_lerobot.py  (init npz = MAE anchor sidecar)

Usage (LIBERO env):
    python -m canonical_action.eval_sim.dump_libero_init \
        --suite libero_spatial --num-inits 5 --resolution 480 \
        --datasets <LIBERO datasets dir> --out canonical_action/out/dreamgen/init
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import cv2
import h5py
import numpy as np

from libero.libero import benchmark
from .rollout_libero import get_env, mujoco_KE, quat_xyzw_to_mat, _demo_file, DUMMY  # noqa


def dump_suite(suite, datasets, out_root, num_inits, resolution, seed, max_tasks):
    bench = benchmark.get_benchmark_dict()[suite]()
    n_tasks = bench.n_tasks if max_tasks <= 0 else min(max_tasks, bench.n_tasks)
    fr_dir = Path(out_root) / suite / "init_frames"
    nz_dir = Path(out_root) / suite / "init"
    fr_dir.mkdir(parents=True, exist_ok=True); nz_dir.mkdir(parents=True, exist_ok=True)

    n_ok = 0
    for tid in range(n_tasks):
        task = bench.get_task(tid)
        demo = _demo_file(datasets, suite, task)
        if demo is None:
            print(f"[skip] {suite} task{tid}: no demo hdf5"); continue
        env = get_env(task, resolution, seed)
        with h5py.File(demo, "r") as f:
            dkeys = sorted(f["data"].keys(), key=lambda k: int(k.split("_")[-1]))
            for i, dk in enumerate(dkeys[:num_inits]):
                states = f["data"][dk]["states"][()]
                env.reset(); obs = env.set_init_state(states[0])
                # frame-0 agentview, mirrored exactly like rollout_libero / the Cosmos
                # training data (obs[::-1,::-1]); square already (res x res).
                frame = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                K, E = mujoco_KE(env.sim, "agentview", resolution, resolution)
                anchor_pos = np.asarray(obs["robot0_eef_pos"], dtype=np.float64)
                anchor_rot = quat_xyzw_to_mat(obs["robot0_eef_quat"])
                g0 = float(np.asarray(obs["robot0_gripper_qpos"]).reshape(-1)[0])
                tag = f"{suite}_task{tid}_demo{i}"
                cv2.imwrite(str(fr_dir / f"{tag}.png"), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
                np.savez(nz_dir / f"{tag}.npz", K=K, E=E, anchor_pos=anchor_pos,
                         anchor_rot=anchor_rot, anchor_grip=g0, resolution=resolution,
                         instruction=str(task.language))
                n_ok += 1
        env.close()
        print(f"[ok] {suite} task{tid}: '{task.language}' -> {min(num_inits, len(dkeys))} inits")
    print(f"[done] {suite}: {n_ok} init frames + sidecars -> {fr_dir.parent}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", required=True)
    ap.add_argument("--datasets", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--num-inits", type=int, default=5, help="init states (demos) per task")
    ap.add_argument("--resolution", type=int, default=480)
    ap.add_argument("--max-tasks", type=int, default=0, help="0 = all tasks in the suite")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    dump_suite(args.suite, args.datasets, args.out, args.num_inits, args.resolution,
               args.seed, args.max_tasks)


if __name__ == "__main__":
    main()
