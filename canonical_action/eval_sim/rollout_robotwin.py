"""RoboTwin sim ROLLOUT eval -- run in the robotwin conda env (SAPIEN 3.x).
Self-contained: imports the RoboTwin repo (envs/script) + numpy/imageio (NOT the
canonical_action torch package). Mirrors the validated LIBERO closed-loop approach.

RoboTwin natively drives by ABSOLUTE EE-pose targets via
``task_env.take_action(action, action_type='ee')`` with the 16-d layout
``[Lxyz(3) Lquat_wxyz(4) Lgrip(1) Rxyz(3) Rquat_wxyz(4) Rgrip(1)]`` and internal IK +
TOPP planning -- i.e. it is already a closed-loop absolute-target servo, no controller
gain to tune and no open-loop drift (unlike LIBERO's OSC delta).

Modes:
  dump        setup_demo(seed) + scripted expert play_once, capturing head_camera RGB +
              both arms' endpose + grippers each control step -> bundle npz; success =
              the expert's check_success() (GT, ~always solves).
  closedloop  setup_demo(seed) + replay model-predicted per-frame absolute EE-pose
              targets via take_action('ee'); success = check_success().

Env:
  export ROBOTWIN_PATH=/path/to ; cd $ROBOTWIN_PATH
  export PYTHONPATH=$ROBOTWIN_PATH ; ROBOTWIN_PYTHON .../rollout_robotwin.py ...
"""
from __future__ import annotations

import argparse
import glob
import importlib
import os

import imageio
import numpy as np
import yaml


def _quat_wxyz_to_mat(q):
    w, x, y, z = q
    n = np.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def _load_cfg(task_name, task_config):
    from envs import CONFIGS_PATH
    from script.eval_policy import get_embodiment_config
    with open(f"./task_config/{task_config}.yml", "r", encoding="utf-8") as f:
        cfg = yaml.load(f.read(), Loader=yaml.FullLoader)
    cfg["task_name"] = task_name; cfg["task_config"] = task_config
    cfg["ckpt_setting"] = "canonical"; cfg["policy_ckpt_path"] = ""; cfg["policy_name"] = "canonical"
    cfg["eval_video_log"] = False; cfg["render_freq"] = 0; cfg["collect_data"] = False
    with open(os.path.join(CONFIGS_PATH, "_embodiment_config.yml"), "r", encoding="utf-8") as f:
        emb = yaml.load(f.read(), Loader=yaml.FullLoader)
    ef = lambda n: emb[n]["file_path"]
    et = cfg["embodiment"]
    if len(et) == 1:
        cfg["left_robot_file"] = ef(et[0]); cfg["right_robot_file"] = ef(et[0]); cfg["dual_arm_embodied"] = True
    else:
        cfg["left_robot_file"] = ef(et[0]); cfg["right_robot_file"] = ef(et[1])
        cfg["embodiment_dis"] = et[2]; cfg["dual_arm_embodied"] = False
    cfg["left_embodiment_config"] = get_embodiment_config(cfg["left_robot_file"])
    cfg["right_embodiment_config"] = get_embodiment_config(cfg["right_robot_file"])
    return cfg


def _make_env(task_name):
    m = importlib.import_module(f"envs.{task_name}")
    return getattr(m, task_name)()


def _ensure_task_state(env):
    """Initialize state that selected tasks normally create inside play_once()."""
    from envs.utils import ArmTag, get_face_prod

    task_name = type(env).__name__
    if task_name == "open_laptop":
        face_prod = get_face_prod(env.laptop.get_pose().q, [1, 0, 0], [1, 0, 0])
        env.arm_tag = ArmTag("left" if face_prod > 0 else "right")
    elif task_name in {"place_object_scale", "put_object_cabinet"}:
        env.arm_tag = ArmTag("right" if env.object.get_pose().p[0] > 0 else "left")
    elif getattr(env, "arm_tag", None) is None:
        env.arm_tag = ArmTag("right" if getattr(env, "qpose_tag", None) == 1 else "left")

    if task_name == "put_object_cabinet":
        env.origin_z = env.object.get_pose().p[2]


def _obs_head_and_arms(obs):
    cams = obs["observation"]
    head = cams["head_camera"].get("rgb", cams["head_camera"].get("rgba"))
    head = np.ascontiguousarray(head[:, :, :3])
    ep = obs["endpose"]
    out = {}
    for arm in (0, 1):
        side = "left" if arm == 0 else "right"
        e = np.asarray(ep[f"{side}_endpose"], dtype=np.float64).reshape(-1)
        out[arm] = (e[0:3].astype(np.float64), _quat_wxyz_to_mat(e[3:7]),
                    float(ep.get(f"{side}_gripper", 0.0)))
    return head, out


def _arm_visible_in_head(obs, position):
    """Observation and world xyz (3,) -> whether the EE projects inside head RGB."""
    camera = obs["observation"]["head_camera"]
    image = camera.get("rgb", camera.get("rgba"))
    height, width = image.shape[:2]
    intrinsic = np.asarray(camera["intrinsic_cv"], dtype=np.float64).reshape(3, 3)
    extrinsic = np.eye(4, dtype=np.float64)
    extrinsic[:3, :4] = np.asarray(camera["extrinsic_cv"], dtype=np.float64).reshape(3, 4)
    camera_point = extrinsic @ np.append(np.asarray(position, dtype=np.float64), 1.0)
    if camera_point[2] <= 1e-6:
        return False
    pixel = intrinsic @ camera_point[:3]
    u, v = pixel[:2] / pixel[2]
    return bool(0 <= u < width and 0 <= v < height)


def run_episode(task_name, task_config, seed, mode, targets_dir, video_out, save_freq=15):
    from envs.utils.create_actor import UnStableError
    env = _make_env(task_name); cfg = _load_cfg(task_name, task_config)
    cfg["save_freq"] = save_freq; cfg["save_data"] = True
    tag = f"{task_config}__{task_name}_seed{seed}"

    if mode == "dump":
        frames = []
        def cap(): frames.append(env.get_obs())
        try:
            env.setup_demo(now_ep_num=0, seed=seed, is_test=True, **cfg)
            env._take_picture = cap
            env._take_picture(); env.play_once()
            succ = bool(env.check_success())
        except UnStableError:
            env.close_env(); print(f"[skip] {tag}: UnStableError"); return None
        heads, L, Rp, grL = [], [], [], []
        Lpos, Lrot, Rpos, Rrot, Lg, Rg = [], [], [], [], [], []
        for fr in frames:
            h, arms = _obs_head_and_arms(fr)
            heads.append(h)
            Lpos.append(arms[0][0]); Lrot.append(arms[0][1]); Lg.append(arms[0][2])
            Rpos.append(arms[1][0]); Rrot.append(arms[1][1]); Rg.append(arms[1][2])
        env.close_env()
        if len(heads) < 3:
            print(f"[skip] {tag}: too few frames"); return None
        # static head_camera OpenCV K/E (maniskill convention: intrinsic_cv / extrinsic_cv)
        hc = frames[0]["observation"]["head_camera"]
        K = np.asarray(hc["intrinsic_cv"], dtype=np.float64).reshape(3, 3)
        E = np.eye(4); E[:3, :4] = np.asarray(hc["extrinsic_cv"], dtype=np.float64).reshape(3, 4)
        H, W = heads[0].shape[:2]
        os.makedirs(video_out, exist_ok=True)
        np.savez(os.path.join(video_out, tag + ".npz"),
                 ext=np.stack(heads), L_pos=np.stack(Lpos), L_rot=np.stack(Lrot), L_grip=np.asarray(Lg),
                 R_pos=np.stack(Rpos), R_rot=np.stack(Rrot), R_grip=np.asarray(Rg),
                 K=K, E=E, resolution_hw=np.asarray([H, W]),
                 seed=seed, task=task_name, config=task_config)
        imageio.mimwrite(os.path.join(video_out, f"{tag}_{'success' if succ else 'failure'}.mp4"),
                         [h for h in heads], fps=15)
        print(f"[dump] {tag}: expert success={succ} frames={len(heads)}")
        return succ

    if mode == "qpos":
        td = np.load(os.path.join(targets_dir, tag + ".npz"))
        actions = np.asarray(td["env_actions"], dtype=np.float64)
        frames = []
        try:
            env.setup_demo(now_ep_num=0, seed=seed, is_test=True, **cfg)
            _ensure_task_state(env)
            for action in actions:
                env.take_action(action, action_type="qpos")
                head = env.get_obs()["observation"]["head_camera"]
                image = head.get("rgb", head.get("rgba"))
                frames.append(np.ascontiguousarray(image[:, :, :3]))
                if bool(env.check_success()):
                    break
            succ = bool(env.check_success())
        except UnStableError:
            env.close_env(); print(f"[skip] {tag}: UnStableError"); return None
        env.close_env()
        os.makedirs(video_out, exist_ok=True)
        if frames:
            imageio.mimwrite(
                os.path.join(video_out, f"{tag}_{'success' if succ else 'failure'}.mp4"),
                frames,
                fps=15,
            )
        print(f"[qpos] {tag}: model success={succ}")
        return succ

    # closedloop: feed model targets via take_action('ee')
    td = np.load(os.path.join(targets_dir, tag + ".npz"))
    L_pos, L_quat, L_g = td["L_pos"], td["L_quat"], td["L_g"]
    R_pos, R_quat, R_g = td["R_pos"], td["R_quat"], td["R_g"]
    hold_grip_out_of_view = (
        bool(td["hold_grip_out_of_view"]) if "hold_grip_out_of_view" in td else False
    )
    frames = []
    try:
        env.setup_demo(now_ep_num=0, seed=seed, is_test=True, **cfg)
        _ensure_task_state(env)
        # hard cap on control steps: RoboTwin's step_lim can be None, and a bad EE target
        # makes take_action's IK/planning spin -> bound it so one episode can't hang.
        try:
            if getattr(env, "step_lim", None) in (None, 0):
                env.step_lim = max(2 * len(L_pos), 400)
        except Exception:
            pass
        for k in range(len(L_pos)):
            left_grip, right_grip = float(L_g[k]), float(R_g[k])
            if hold_grip_out_of_view:
                current_obs = env.get_obs()
                _, current_arms = _obs_head_and_arms(current_obs)
                if not _arm_visible_in_head(current_obs, current_arms[0][0]):
                    left_grip = current_arms[0][2]
                if not _arm_visible_in_head(current_obs, current_arms[1][0]):
                    right_grip = current_arms[1][2]
            act = np.concatenate([
                L_pos[k], L_quat[k], [left_grip],
                R_pos[k], R_quat[k], [right_grip],
            ])
            env.take_action(act, action_type="ee")
            try:
                hc = env.get_obs()["observation"]["head_camera"]
                img = hc.get("rgb", hc.get("rgba"))
                if img is not None:
                    frames.append(np.ascontiguousarray(img[:, :, :3]))
            except Exception:
                pass
            if bool(env.check_success()):
                break
        succ = bool(env.check_success())
    except UnStableError:
        env.close_env(); print(f"[skip] {tag}: UnStableError"); return None
    env.close_env()
    os.makedirs(video_out, exist_ok=True)
    if frames:
        try:
            imageio.mimwrite(os.path.join(video_out, f"{tag}_{'success' if succ else 'failure'}.mp4"),
                             frames, fps=15)
        except Exception as e:
            print(f"  [warn] video write failed: {repr(e)[:80]}")
    print(f"[closedloop] {tag}: model success={succ}")
    return succ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["dump", "closedloop", "qpos"])
    ap.add_argument("--tasks", nargs="+", default=["adjust_bottle"])
    ap.add_argument("--config", default="demo_clean")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--max-seed-tries", type=int, default=40,
                    help="dump: keep drawing fresh seeds (on UnStableError/too-few-frames) "
                         "until --seeds valid episodes are collected, up to this many tries")
    ap.add_argument("--save-freq", type=int, default=15)
    ap.add_argument("--targets", default="")
    ap.add_argument("--video-out", required=True)
    args = ap.parse_args()
    res = []
    for task in args.tasks:
        if args.mode in {"closedloop", "qpos"}:
            # iterate exactly the seeds that produced a target npz (== seeds whose dump
            # succeeded), so a skipped/unstable dump seed doesn't crash the eval.
            seeds = sorted(int(f.split("_seed")[-1].split(".")[0])
                           for f in glob.glob(os.path.join(
                               args.targets, f"{args.config}__{task}_seed*.npz")))
            for s in seeds:
                try:
                    r = run_episode(task, args.config, s, args.mode, args.targets, args.video_out, args.save_freq)
                    if r is not None:
                        res.append((task, s, r))
                except Exception as e:
                    import traceback; traceback.print_exc(); print(f"[err] {task} seed{s}: {e}")
            continue
        # dump: retry fresh seeds until we have args.seeds valid episodes
        got, s, tries = 0, args.seed0, 0
        while got < args.seeds and tries < args.max_seed_tries:
            try:
                r = run_episode(task, args.config, s, args.mode, args.targets, args.video_out, args.save_freq)
                if r is not None:
                    res.append((task, s, r)); got += 1
            except Exception as e:
                import traceback; traceback.print_exc(); print(f"[err] {task} seed{s}: {e}")
            s += 1; tries += 1
        if got < args.seeds:
            print(f"[warn] {task}: only {got}/{args.seeds} valid demos after {tries} seed tries")
    n = len(res); ns = sum(r[2] for r in res)
    print(f"\n[summary] {args.mode}: success {ns}/{n} = {100*ns/max(n,1):.1f}%")


if __name__ == "__main__":
    main()
