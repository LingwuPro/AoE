"""RoboTwin 2.0 offline dumper -- run in the robotwin conda env.

SCAFFOLD (keyed to your harness map; VERIFY the marked spots against your
RoboTwin checkout). RoboTwin is dual-arm; the canonical model is single-arm, so
we emit ONE dump per arm: arm0=left uses (head_camera, left_camera, left endpose),
arm1=right uses (head_camera, right_camera, right endpose).

Two GT sources are possible; this implements the built-in expert replay, which
needs no external dataset:
    TASK_ENV.play_once()  drives the scripted expert (the same GT the eval uses
    to validate seeds, eval_policy.py:225). We record TASK_ENV.get_obs() each step.

VERIFY:
  * obs key names for the three cameras and the endpose (see model2robotwin_interface.py:369-381
    and _base_task.py:443-455). Defaults below follow that map.
  * endpose orientation convention (quat wxyz vs xyzw). Default: wxyz (sapien).
  * how to step the expert while recording (some RoboTwin versions expose
    TASK_ENV.collect=True or a callback; otherwise replay a collected pkl/hdf5).
"""
from __future__ import annotations

import argparse
import importlib
import os

import numpy as np
import yaml

try:
    from ._common import write_episode, quat_wxyz_to_mat
    from ._calib import maniskill_KE, load_calib_override
except ImportError:  # direct script execution from this directory
    from _common import write_episode, quat_wxyz_to_mat
    from _calib import maniskill_KE, load_calib_override


def _robotwin_head_calib(obs):
    """Best-effort (K, E) for RoboTwin's head_camera from the obs dict.

    RoboTwin 2.0 (SAPIEN) commonly exposes per-camera ``intrinsic_cv`` (3x3) and
    ``extrinsic_cv`` (3x4/4x4, world->cam OpenCV) alongside ``rgb``. If your build
    omits them, pass --cam-calib-json instead. Returns (None, None) on absence.
    VERIFY the key names against your RoboTwin obs schema.
    """
    head = obs["observation"]["head_camera"]
    if "intrinsic_cv" in head and "extrinsic_cv" in head:
        return maniskill_KE(head)
    return None, None


def _obs_to_arm_frames(obs, arm: int):
    """Pull (exterior, wrist, ee_pos, ee_rot) for one arm from a RoboTwin obs dict.

    VERIFY these access paths against your RoboTwin obs schema.
    """
    cams = obs["observation"]
    head_img = cams["head_camera"].get("rgb", cams["head_camera"].get("rgba"))
    head = np.ascontiguousarray(head_img[:, :, :3])
    wrist_key = "left_camera" if arm == 0 else "right_camera"
    wrist_img = cams[wrist_key].get("rgb", cams[wrist_key].get("rgba"))
    wrist = np.ascontiguousarray(wrist_img[:, :, :3])
    side = "left" if arm == 0 else "right"
    ep = np.asarray(obs["endpose"][f"{side}_endpose"], dtype=np.float64).reshape(-1)
    ee_pos = ep[0:3].astype(np.float32)
    ee_rot = quat_wxyz_to_mat(ep[3:7])
    grip = float(obs["endpose"].get(f"{side}_gripper", 0.0))
    return head, wrist, ee_pos, ee_rot, grip


def _load_task_args(task_name: str, task_config: str):
    from envs import CONFIGS_PATH
    from script.eval_policy import get_embodiment_config

    with open(f"./task_config/{task_config}.yml", "r", encoding="utf-8") as f:
        cfg = yaml.load(f.read(), Loader=yaml.FullLoader)
    cfg["task_name"] = task_name
    cfg["task_config"] = task_config
    cfg["ckpt_setting"] = "canonical_dump"
    cfg["policy_ckpt_path"] = ""
    cfg["policy_name"] = "canonical_dump"
    cfg["eval_video_log"] = False
    cfg["render_freq"] = 0
    cfg["collect_data"] = False

    with open(os.path.join(CONFIGS_PATH, "_embodiment_config.yml"), "r", encoding="utf-8") as f:
        embodiment_types = yaml.load(f.read(), Loader=yaml.FullLoader)

    def embodiment_file(name):
        path = embodiment_types[name]["file_path"]
        if path is None:
            raise RuntimeError(f"missing embodiment file for {name}")
        return path

    embodiment_type = cfg["embodiment"]
    if len(embodiment_type) == 1:
        cfg["left_robot_file"] = embodiment_file(embodiment_type[0])
        cfg["right_robot_file"] = embodiment_file(embodiment_type[0])
        cfg["dual_arm_embodied"] = True
    elif len(embodiment_type) == 3:
        cfg["left_robot_file"] = embodiment_file(embodiment_type[0])
        cfg["right_robot_file"] = embodiment_file(embodiment_type[1])
        cfg["embodiment_dis"] = embodiment_type[2]
        cfg["dual_arm_embodied"] = False
    else:
        raise RuntimeError("embodiment items should be 1 or 3")

    cfg["left_embodiment_config"] = get_embodiment_config(cfg["left_robot_file"])
    cfg["right_embodiment_config"] = get_embodiment_config(cfg["right_robot_file"])
    return cfg


def _make_task_env(task_name: str):
    envs_module = importlib.import_module(f"envs.{task_name}")
    return getattr(envs_module, task_name)()


def _capture_expert_episode(task_name: str, task_config: str, seed: int, save_freq: int):
    from envs.utils.create_actor import UnStableError

    task_env = _make_task_env(task_name)
    cfg = _load_task_args(task_name, task_config)
    frames = []
    cfg["save_freq"] = save_freq
    cfg["save_data"] = True

    def take_picture_to_memory():
        frames.append(task_env.get_obs())

    try:
        task_env.setup_demo(now_ep_num=0, seed=seed, is_test=True, **cfg)
        task_env._take_picture = take_picture_to_memory
        task_env._take_picture()
        task_env.play_once()
    except UnStableError:
        frames = []
    finally:
        task_env.close_env()
    return frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump-root", required=True)
    ap.add_argument("--tasks", nargs="+", default=["adjust_bottle"])
    ap.add_argument("--episodes-per-task", type=int, default=5)
    ap.add_argument("--config", default="demo_clean", help="RoboTwin task config name")
    ap.add_argument("--save-freq", type=int, default=15,
                    help="RoboTwin native control-step interval for camera/proprio sampling")
    ap.add_argument("--min-path-motion", type=float, default=0.02,
                    help="skip an arm if summed EE path length is below this many meters")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--with-calib", action="store_true",
                    help="extract+store head_camera K/E (world->cam OpenCV) for the aligned-data path")
    ap.add_argument("--cam-calib-json", default=None,
                    help="explicit exterior/wrist K/E override (see _calib.load_calib_override)")
    args = ap.parse_args()

    for task in args.tasks:
        for ep in range(args.episodes_per_task):
            frames = _capture_expert_episode(task, args.config, args.seed + ep, args.save_freq)

            ext_K = ext_E = None
            if args.cam_calib_json:
                (ext_K, ext_E), _ = load_calib_override(args.cam_calib_json)
            elif args.with_calib and frames:
                try:
                    ext_K, ext_E = _robotwin_head_calib(frames[0])
                    if ext_E is None:
                        print("[robotwin] WARN no head_camera calib in obs; pass --cam-calib-json")
                except Exception as exc:  # noqa: BLE001
                    print(f"[robotwin] WARN calib extraction failed ({exc}); dumping eval-only")

            for arm in (0, 1):
                ext, wrist, ee_pos, ee_rot, grip = [], [], [], [], []
                for fr in frames:
                    h, w, p, R, g = _obs_to_arm_frames(fr, arm)
                    ext.append(h); wrist.append(w)
                    ee_pos.append(p); ee_rot.append(R); grip.append(g)
                if len(ext) < 2:
                    continue
                path_motion = float(np.linalg.norm(np.diff(np.stack(ee_pos), axis=0), axis=1).sum())
                if path_motion < args.min_path_motion:
                    print(f"[robotwin] {task} ep{ep} arm{arm}: skip inactive arm "
                          f"(path={path_motion:.4f}m)")
                    continue
                write_episode(
                    args.dump_root, env="robotwin", dataset=task, episode=ep, arm=arm,
                    ext=np.stack(ext), wrist=np.stack(wrist),
                    ee_pos=np.stack(ee_pos), ee_rot=np.stack(ee_rot),
                    grip=np.asarray(grip, np.float32), fps=25.0,
                    source="expert_play_once", note=f"{task}/{'left' if arm==0 else 'right'}",
                    ext_K=ext_K, ext_E=ext_E)
                print(f"[robotwin] {task} ep{ep} arm{arm}: {len(ext)} frames")


if __name__ == "__main__":
    main()
