"""Robocasa GR1 offline dumper -- run in the robocasa conda env.

This follows the replay path used in ``robocasa_plus/data_gen.py``:

  1. ``prep_actions_from_parquet.py`` has already converted LeRobot parquet
     actions into ``episode_XXXXXX.npy`` files.
  2. Build the GR1 gymnasium env with ``gym.make(env_name, enable_render=True)``.
  3. Convert each 44-D flat action into the Robocasa wrapper dict and step it.
  4. Record the realized left/right EE poses from ``inner._get_observations``.

The Robocasa setup used for data generation has an ego camera but not a native
canonical wrist stream. If no wrist camera name is provided, this dumper writes
the ego image as the wrist image as a clearly marked fallback so the offline
scorer can still run; add a mounted wrist camera and pass ``--left-wrist-cam`` /
``--right-wrist-cam`` before trusting wrist-conditioned metrics.
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np

try:
    from ._common import write_episode, quat_xyzw_to_mat
    from ._calib import mujoco_KE, load_calib_override
except ImportError:  # direct script execution from this directory
    from _common import write_episode, quat_xyzw_to_mat
    from _calib import mujoco_KE, load_calib_override


CAMERA_NAME = "egoview"
IMAGE_RESOLUTION = 256


def flat_action_to_dict(a):
    """44-D LeRobot action -> robocasa wrapper dict; matches robocasa_plus."""
    a = np.asarray(a, dtype=np.float32)
    return {
        "action.left_arm": a[0:7],
        "action.left_hand": a[7:13],
        "action.right_arm": a[22:29],
        "action.right_hand": a[29:35],
        "action.waist": a[41:44],
    }


def _render(sim, camera_name):
    return np.ascontiguousarray(
        sim.render(camera_name=camera_name, width=IMAGE_RESOLUTION,
                   height=IMAGE_RESOLUTION)[::-1]
    )


def _egoview(raw, sim):
    if "egoview_image" in raw:
        im = np.asarray(raw["egoview_image"])
        if im.shape[:2] == (IMAGE_RESOLUTION, IMAGE_RESOLUTION):
            return np.ascontiguousarray(im)
        # Robocasa raw observations can carry 800x1280 egoview frames. Re-render
        # the same camera at the canonical dump size to keep score-time memory sane.
        return _render(sim, CAMERA_NAME)
    return _render(sim, CAMERA_NAME)


def _episode_ids(actions_dir, episode, max_episodes, episode_start=0):
    if episode is not None:
        return [episode]
    ids = []
    for fp in sorted(glob.glob(os.path.join(actions_dir, "episode_*.npy"))):
        base = os.path.basename(fp)
        if base.endswith(".state.npy"):
            continue
        ids.append(int(base.split("_")[1].split(".")[0]))
    ids = ids[episode_start:]
    return ids[:max_episodes] if max_episodes else ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump-root", required=True)
    ap.add_argument("--env-name", required=True,
                    help="gym env id, e.g. gr1_unified/..._Env")
    ap.add_argument("--actions-dir", required=True,
                    help="dir with episode_XXXXXX.npy from robocasa_plus/prep_actions_from_parquet.py")
    ap.add_argument("--task-short-name", default="gr1")
    ap.add_argument("--episode", type=int, default=None)
    ap.add_argument("--episode-start", type=int, default=0,
                    help="skip this many leading episodes (for sharding one task across GPUs)")
    ap.add_argument("--max-episodes", type=int, default=5)
    ap.add_argument("--frame-skip", type=int, default=1)
    ap.add_argument("--left-wrist-cam", default=None)
    ap.add_argument("--right-wrist-cam", default=None)
    ap.add_argument("--with-calib", action="store_true",
                    help="extract+store egoview K/E (world->cam OpenCV) for the aligned-data path")
    ap.add_argument("--cam-calib-json", default=None,
                    help="explicit exterior/wrist K/E override (see _calib.load_calib_override)")
    args = ap.parse_args()

    import gymnasium as gym
    import robocasa  # noqa: F401  registers envs
    import robosuite  # noqa: F401
    from robocasa.utils.gym_utils import GrootRoboCasaEnv  # noqa: F401

    env = gym.make(args.env_name, enable_render=True)
    inner = env.unwrapped.env

    for ep in _episode_ids(args.actions_dir, args.episode, args.max_episodes, args.episode_start):
        action_fp = os.path.join(args.actions_dir, f"episode_{ep:06d}.npy")
        meta_fp = os.path.join(args.actions_dir, f"episode_{ep:06d}.meta.json")
        if not os.path.exists(action_fp):
            print(f"[robocasa] SKIP ep{ep}: missing {action_fp}")
            continue
        actions = np.load(action_fp)
        meta = {}
        if os.path.exists(meta_fp):
            with open(meta_fp) as f:
                meta = json.load(f)
        print(f"[robocasa] episode {ep}: T={len(actions)} lang={meta.get('lang', '')!r}")

        env.reset()
        sim = inner.sim
        ext_K = ext_E = None
        if args.cam_calib_json:
            (ext_K, ext_E), _ = load_calib_override(args.cam_calib_json)
        elif args.with_calib:
            try:
                ext_K, ext_E = mujoco_KE(sim, CAMERA_NAME, IMAGE_RESOLUTION, IMAGE_RESOLUTION)
            except Exception as exc:  # noqa: BLE001
                print(f"[robocasa] WARN calib extraction failed ({exc}); dumping eval-only")
        buf = {0: ([], [], [], [], []), 1: ([], [], [], [], [])}
        success = False
        for t, action in enumerate(actions):
            raw = inner._get_observations(force_update=True)
            if t % args.frame_skip == 0:
                ext = _egoview(raw, sim)
                wrist = {
                    0: _render(sim, args.left_wrist_cam) if args.left_wrist_cam else ext,
                    1: _render(sim, args.right_wrist_cam) if args.right_wrist_cam else ext,
                }
                for arm, side in [(0, "left"), (1, "right")]:
                    p = raw[f"robot0_{side}_eef_pos"].astype(np.float32)
                    q = raw[f"robot0_{side}_eef_quat"]
                    hand = np.asarray(raw.get(f"robot0_{side}_gripper_qpos", [0.0]))
                    e, w, pp, RR, g = buf[arm]
                    e.append(ext); w.append(wrist[arm])
                    pp.append(p); RR.append(quat_xyzw_to_mat(q))
                    g.append(float(np.mean(np.abs(hand))))
            obs, reward, terminated, truncated, info = env.step(flat_action_to_dict(action))
            success = success or bool(info.get("success", False))
            if terminated or truncated:
                break

        note = f"{args.env_name}; wrist={'camera' if args.left_wrist_cam or args.right_wrist_cam else 'egoview_fallback'}"
        for arm in (0, 1):
            e, w, pp, RR, g = buf[arm]
            if len(e) < 2:
                continue
            write_episode(
                args.dump_root, env="robocasa", dataset=args.task_short_name,
                episode=ep, arm=arm, ext=np.stack(e), wrist=np.stack(w),
                ee_pos=np.stack(pp), ee_rot=np.stack(RR),
                grip=np.asarray(g, np.float32), fps=20.0,
                source=action_fp, note=note,
                ext_K=ext_K, ext_E=ext_E)
            print(f"[robocasa] ep{ep} arm{arm}: {len(e)} frames success={success}")

    env.close()


if __name__ == "__main__":
    main()
