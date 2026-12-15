"""One-time agentview K/E extraction for LIBERO -> calib override JSON.

LIBERO's agentview is a FIXED world camera (same pose across tasks of a suite), so a
single extraction is representative. We pull the OpenCV K (at the dataset's render
resolution) and world->cam E via robosuite camera_utils, exactly like
dumpers/_calib.mujoco_KE, and dump a JSON consumable by _calib.load_calib_override
and dump_libero --cam-calib-json.

Run in the libero env (openvla-oft), e.g.:
  MUJOCO_GL=egl python -m canonical_action.eval_sim.dumpers.extract_libero_calib \
    --suite libero_object --resolution 256 \
    --out canonical_action/out/sim_calib/libero_agentview_calib.json
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

try:
    from ._calib import mujoco_KE
except ImportError:
    from _calib import mujoco_KE


def _sim_handle(env):
    return getattr(env, "sim", None) or env.env.sim


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="libero_object")
    ap.add_argument("--task-id", type=int, default=0)
    ap.add_argument("--resolution", type=int, default=256)
    ap.add_argument("--camera", default="agentview")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from robosuite.utils.camera_utils import (
        get_camera_intrinsic_matrix, get_camera_extrinsic_matrix)
    import pathlib

    suite = benchmark.get_benchmark_dict()[args.suite]()
    task = suite.get_task(args.task_id)
    bddl = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env = OffScreenRenderEnv(bddl_file_name=str(bddl),
                             camera_heights=args.resolution, camera_widths=args.resolution)
    env.seed(0)
    env.reset()
    sim = _sim_handle(env)

    # IMPORTANT (empirically verified on this robosuite/LIBERO build):
    # get_camera_extrinsic_matrix returns cam->world ALREADY in OpenCV camera axes, so
    # the world->cam extrinsic is simply inv(c2w) -- the OpenGL->OpenCV FLIP baked into
    # _calib.mujoco_KE is WRONG here (it puts the EE behind the camera). Verified by
    # projecting robot0_eef_pos: inv(c2w) -> z>0 and in-frame; FLIP@inv(c2w) -> z<0.
    # NOTE: robosuite's rendered agentview image is stored 180-deg rotated vs this
    # projection frame (origin bottom-left); training/collection apply [::-1,::-1].
    # So absolute-uv must be taken against the 180-flipped image (or flip uv to
    # (W-1-u, H-1-v)). The LeRobot dataset's stored orientation decides which.
    K = np.asarray(get_camera_intrinsic_matrix(sim, args.camera, args.resolution, args.resolution),
                   dtype=np.float64)
    c2w = np.asarray(get_camera_extrinsic_matrix(sim, args.camera), dtype=np.float64)
    E = np.linalg.inv(c2w)
    # The stored LeRobot agentview frame is HORIZONTALLY MIRRORED vs this projection
    # (verified by overlay: vertical tracks the gripper, horizontal was reflected).
    # Negate the camera x-axis so projected u mirrors around the (centered) principal
    # point: u -> 2*cx - u. Keeps z>0 and a centered, positive K (scale_K_to_video-safe).
    E = np.diag([-1.0, 1.0, 1.0, 1.0]) @ E
    env.close()

    out = {
        "exterior": {"K": K.reshape(-1).tolist(), "E": E.reshape(-1).tolist()},
        "_meta": {"suite": args.suite, "task_id": args.task_id, "camera": args.camera,
                  "resolution": args.resolution,
                  "convention": "OpenCV world->cam = diag(-1,1,1,1) @ inv(c2w) (x-axis negated for the mirrored agentview), NO GL flip",
                  "cam2world": c2w.reshape(-1).tolist(),
                  "image_note": "stored agentview is horizontally mirrored; x-flip baked into E"},
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[libero-calib] K=\n{np.round(K,3)}\nE(world->cam)=\n{np.round(E,4)}")
    print(f"[libero-calib] wrote {args.out}")


if __name__ == "__main__":
    main()
