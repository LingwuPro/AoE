"""LIBERO sim ROLLOUT eval -- run in the libero/openvla-oft conda env (python3.10,
robosuite, MUJOCO_GL=egl). Self-contained: imports only libero/robosuite/numpy/
h5py/imageio/cv2 (NOT the canonical_action package, which needs a different torch).

Two stages keyed entirely on the raw LIBERO demo hdf5 (states + actions), so no
cross-dataset (LeRobot / sim2aligned) episode mapping is needed:

  --mode dump   For each (task, demo): (1) render the demo's agentview trajectory
                by set_init_state per frame -> a model-input BUNDLE npz
                (ext frames + EE pose + agentview K/E + GT actions + init state);
                (2) Rollout A = replay the demo's GT actions from states[0] and
                record task success (env `done`) + an mp4.
  --mode model  Rollout B = replay a model-derived 7-D action sequence (produced
                by canonical_action.eval_sim.gen_model_actions --from-bundle in the
                canonical_vla env) from the SAME init state; success + mp4.

Env:
  export LIBERO_HOME=.../LIBERO   LIBERO_CONFIG_PATH=$LIBERO_HOME/libero
  export PYTHONPATH=$LIBERO_HOME  MUJOCO_GL=egl
  LIBERO_DATASETS=<dir with <suite>/*_demo.hdf5>

Usage:
  $LIBERO_PY rollout_libero.py --mode dump --suite libero_10 --max-tasks 2 \
      --num-demos 5 --datasets $LIBERO_DATASETS \
      --bundle-out .../sim_rollout/libero/bundles --video-out .../sim_rollout/libero/gt
  $LIBERO_PY rollout_libero.py --mode model --suite libero_10 ... \
      --model-actions .../sim_rollout/libero/model_actions --video-out .../model
"""
from __future__ import annotations

import argparse
import glob
import itertools
import json
import os

import cv2
import h5py
import imageio
import numpy as np

from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

DUMMY = [0.0] * 6 + [-1.0]
# libero2aligned convention: world->cam = diag(-1,1,1,1) @ inv(cam_to_world), the
# x-flip matching the mirrored agentview the model trained on (NOT the generic
# yz-flip diag(1,-1,-1,1)). Verified identical to datasets_libero's stored E.
FLIP4 = np.diag([-1.0, 1.0, 1.0, 1.0])


def mujoco_KE(sim, cam, H, W):
    """agentview OpenCV K + world->cam E (same convention as eval_sim/_calib.mujoco_KE)."""
    from robosuite.utils.camera_utils import (get_camera_intrinsic_matrix,
                                              get_camera_extrinsic_matrix)
    K = np.asarray(get_camera_intrinsic_matrix(sim, cam, H, W), dtype=np.float64)
    c2w = np.asarray(get_camera_extrinsic_matrix(sim, cam), dtype=np.float64)
    E = FLIP4 @ np.linalg.inv(c2w)
    return K, E


def quat_xyzw_to_mat(q):
    x, y, z, w = q
    n = np.sqrt(x * x + y * y + z * z + w * w) or 1.0
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


# Input box half-extents (3,); output the eight local corners (8, 3).
def box_corners(size):
    return np.asarray(list(itertools.product(*[(-x, x) for x in size])), dtype=np.float64)


# Input LIBERO environment; output rigid-object root-frame envelopes and finger pad ids.
def build_object_envelopes(env):
    inner = env.env
    sim = inner.sim
    envelopes = []
    for name, obj in inner.objects_dict.items():
        body_id = inner.obj_body_id[name]
        body_pos = sim.data.body_xpos[body_id].copy()
        body_rot = sim.data.body_xmat[body_id].reshape(3, 3).copy()
        local_corners = []
        for geom_name in obj.contact_geoms:
            geom_id = sim.model.geom_name2id(geom_name)
            geom_type = int(sim.model.geom_type[geom_id])
            geom_size = sim.model.geom_size[geom_id]
            if geom_type == 2:  # sphere
                extent = np.repeat(geom_size[0], 3)
            elif geom_type == 3:  # capsule
                extent = np.array([geom_size[0], geom_size[0], geom_size[0] + geom_size[1]])
            elif geom_type == 4:  # ellipsoid
                extent = geom_size[:3]
            elif geom_type == 5:  # cylinder
                extent = np.array([geom_size[0], geom_size[0], geom_size[1]])
            elif geom_type == 6:  # box
                extent = geom_size[:3]
            else:
                extent = np.repeat(sim.model.geom_rbound[geom_id], 3)
            geom_pos = sim.data.geom_xpos[geom_id]
            geom_rot = sim.data.geom_xmat[geom_id].reshape(3, 3)
            corners_world = geom_pos[None] + box_corners(extent) @ geom_rot.T
            local_corners.append((corners_world - body_pos[None]) @ body_rot)
        points = np.concatenate(local_corners, axis=0)
        envelopes.append((name, body_id, points.min(axis=0), points.max(axis=0)))
    pad_ids = np.asarray([
        sim.model.geom_name2id("gripper0_finger1_pad_collision"),
        sim.model.geom_name2id("gripper0_finger2_pad_collision"),
    ], dtype=np.int64)
    return envelopes, pad_ids


# Input current simulator state; output names whose root-frame envelope contains pad midpoint.
def midpoint_object_hits(env, object_envelopes, pad_ids, margin=0.0):
    sim = env.env.sim
    midpoint = np.mean(sim.data.geom_xpos[pad_ids], axis=0)
    hits = []
    for name, body_id, lower, upper in object_envelopes:
        body_pos = sim.data.body_xpos[body_id]
        body_rot = sim.data.body_xmat[body_id].reshape(3, 3)
        point_body = body_rot.T @ (midpoint - body_pos)
        if np.all(point_body >= lower - margin) and np.all(point_body <= upper + margin):
            hits.append(name)
    return hits


# Input current simulator state; output objects intersecting the finger closing sweep segment.
def gripper_sweep_object_hits(env, object_envelopes, pad_ids, margin=0.005):
    sim = env.env.sim
    pad_points = sim.data.geom_xpos[pad_ids]
    hits = []
    for name, body_id, lower, upper in object_envelopes:
        body_pos = sim.data.body_xpos[body_id]
        body_rot = sim.data.body_xmat[body_id].reshape(3, 3)
        segment = (pad_points - body_pos[None]) @ body_rot
        start, delta = segment[0], segment[1] - segment[0]
        box_lower, box_upper = lower - margin, upper + margin
        t_min, t_max = 0.0, 1.0
        intersects = True
        for axis in range(3):
            if abs(delta[axis]) < 1e-10:
                if start[axis] < box_lower[axis] or start[axis] > box_upper[axis]:
                    intersects = False
                    break
                continue
            t0 = (box_lower[axis] - start[axis]) / delta[axis]
            t1 = (box_upper[axis] - start[axis]) / delta[axis]
            t_enter, t_exit = min(t0, t1), max(t0, t1)
            t_min, t_max = max(t_min, t_enter), min(t_max, t_exit)
            if t_min > t_max:
                intersects = False
                break
        if intersects:
            hits.append(name)
    return hits


# Input policy and current simulator state; output objects covered by its grasp trigger region.
def grasp_trigger_hits(env, object_envelopes, pad_ids, policy, margin):
    if policy == "sweep_gt_release":
        return gripper_sweep_object_hits(env, object_envelopes, pad_ids, margin=margin)
    return midpoint_object_hits(env, object_envelopes, pad_ids, margin=margin)


def get_env(task, res, seed):
    bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=res, camera_widths=res)
    env.seed(seed)
    return env


def _demo_file(datasets, suite, task):
    cands = [os.path.join(datasets, suite, f"{task.name}_demo.hdf5"),
             os.path.join(datasets, suite, f"{task.name}.hdf5")]
    for c in cands:
        if os.path.exists(c):
            return c
    hits = glob.glob(os.path.join(datasets, suite, f"*{task.name}*demo*.hdf5"))
    return hits[0] if hits else None


def rollout_actions(env, init_state, actions, num_wait, max_extra=60):
    """Reset, set init, settle, replay an action sequence; return (success, frames).

    Replays straight from the demo's stored `states[0]` (already settled), so the
    default num_wait is 0 -- inserting dummy settle steps here desyncs the recorded
    actions and makes an expert replay fail. Success via env.check_success() (a step's
    `done` can lag), latched across the rollout."""
    env.reset()
    obs = env.set_init_state(init_state)
    for _ in range(num_wait):
        obs, _, _, _ = env.step(DUMMY)
    frames, success = [], False
    for a in actions:
        obs, reward, done, info = env.step(np.asarray(a, dtype=np.float64).tolist())
        frames.append(np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]))
        success = success or bool(env.check_success())
        if success:
            break
    return success, frames


def rollout_closedloop(env, init_state, tgt_pos, tgt_rot, grip, num_wait,
                       gain=2.0, sub=1, pos_lim=0.05, rot_lim=0.5,
                       gripper_policy="target", gt_grip=None, target_frames=None,
                       object_envelopes=None, pad_ids=None, envelope_margin=0.0,
                       gripper_settle_steps=5):
    """CLOSED-LOOP position servo: at each env step read the CURRENT eef pose and
    command OSC delta = (target - current)*gain, so drift self-corrects (unlike the
    open-loop precomputed-action replay). target poses are absolute per-frame goals
    (oracle = GT poses; model = predicted absolute poses). `sub` env steps per target.
    """
    env.reset(); obs = env.set_init_state(init_state)
    for _ in range(num_wait):
        obs, _, _, _ = env.step(DUMMY)
    frames, success = [], False
    grip_events = []
    grasp_latched = False
    grasp_armed = True
    source_frames = (np.arange(len(tgt_pos), dtype=np.int64) if target_frames is None
                     else np.asarray(target_frames, dtype=np.int64))
    release_steps = set()
    if gt_grip is not None:
        gt_sign = np.sign(np.asarray(gt_grip, dtype=np.float64))
        gt_sign[gt_sign == 0] = -1.0
        release_steps = set((np.flatnonzero((gt_sign[1:] < 0) &
                                            (gt_sign[:-1] >= 0)) + 1).tolist())
    previous_source_frame = -1
    for k in range(len(tgt_pos)):
        source_frame = int(source_frames[min(k, len(source_frames) - 1)])
        released = any(previous_source_frame < step <= source_frame for step in release_steps)
        if gripper_policy != "target" and released:
            grasp_latched = False
            grasp_armed = False
            grip_events.append((k, source_frame, "release", []))
            for _ in range(gripper_settle_steps):
                obs, reward, done, info = env.step(DUMMY)
                frames.append(np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]))
                success = success or bool(env.check_success())
                if success or done:
                    return success, frames, grip_events
        if gripper_policy != "target":
            hits = grasp_trigger_hits(env, object_envelopes, pad_ids,
                                      gripper_policy, envelope_margin)
            if not hits:
                grasp_armed = True
            elif grasp_armed and not grasp_latched:
                grasp_latched = True
                grip_events.append((k, source_frame, "close_pre_move", hits))
                close_action = [0.0] * 6 + [1.0]
                for _ in range(gripper_settle_steps):
                    obs, reward, done, info = env.step(close_action)
                    frames.append(np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]))
                    success = success or bool(env.check_success())
                    if success or done:
                        return success, frames, grip_events
        for _ in range(sub):
            cur_p = np.asarray(obs["robot0_eef_pos"], dtype=np.float64)
            cur_R = quat_xyzw_to_mat(obs["robot0_eef_quat"])
            dpos = np.clip((tgt_pos[k] - cur_p) / pos_lim * gain, -1, 1)
            dR = tgt_rot[k] @ cur_R.T
            rvec = cv2.Rodrigues(dR)[0].reshape(3)
            drot = np.clip(rvec / rot_lim * gain, -1, 1)
            grip_cmd = float(grip[k])
            if gripper_policy != "target":
                hits = grasp_trigger_hits(env, object_envelopes, pad_ids,
                                          gripper_policy, envelope_margin)
                if not hits:
                    grasp_armed = True
                elif grasp_armed and not grasp_latched:
                    grasp_latched = True
                    grip_events.append((k, source_frame, "close", hits))
                grip_cmd = 1.0 if grasp_latched else -1.0
            a = np.concatenate([dpos, drot, [grip_cmd]])
            obs, reward, done, info = env.step(a.tolist())
            frames.append(np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]))
            success = success or bool(env.check_success())
            if success or done:
                return success, frames, grip_events
            if gripper_policy == "midpoint_gt_release":
                hits = midpoint_object_hits(env, object_envelopes, pad_ids,
                                            margin=envelope_margin)
                if not hits:
                    grasp_armed = True
                elif grasp_armed and not grasp_latched:
                    grasp_latched = True
                    grip_events.append((k, source_frame, "close_post_move", hits))
                    close_action = [0.0] * 6 + [1.0]
                    for _ in range(gripper_settle_steps):
                        obs, reward, done, info = env.step(close_action)
                        frames.append(np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]))
                        success = success or bool(env.check_success())
                        if success or done:
                            return success, frames, grip_events
        previous_source_frame = source_frame
    return success, frames, grip_events


def render_bundle(env, states, res):
    """set_init_state per frame -> (ext frames, ee_pos, ee_rot, grip), the faithful
    demo trajectory the model was trained on."""
    ext, ee_pos, ee_rot, grip = [], [], [], []
    env.reset()
    for t in range(len(states)):
        obs = env.set_init_state(states[t])
        ext.append(np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]))
        ee_pos.append(np.asarray(obs["robot0_eef_pos"], dtype=np.float32))
        ee_rot.append(quat_xyzw_to_mat(obs["robot0_eef_quat"]))
        grip.append(float(np.asarray(obs["robot0_gripper_qpos"]).reshape(-1)[0]))
    return np.stack(ext), np.stack(ee_pos), np.stack(ee_rot), np.asarray(grip, np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["dump", "model", "closedloop"])
    ap.add_argument("--suite", default="libero_10")
    ap.add_argument("--datasets", default=os.environ.get("LIBERO_DATASETS", ""))
    ap.add_argument("--max-tasks", type=int, default=2)
    ap.add_argument("--task-ids", type=int, nargs="*", default=None,
                    help="explicit task indices (for per-task parallelism); else 0..max-1")
    ap.add_argument("--num-demos", type=int, default=5)
    ap.add_argument("--demo-start", type=int, default=0,
                    help="first demo index to process")
    ap.add_argument("--resolution", type=int, default=256)
    ap.add_argument("--num-wait", type=int, default=0,
                    help="dummy settle steps before replay; 0 for faithful demo "
                         "replay from states[0] (settle steps desync GT actions)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--bundle-out", default="")
    ap.add_argument("--model-actions", default="")
    ap.add_argument("--video-out", required=True)
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--gain", type=float, default=2.0, help="closed-loop servo gain")
    ap.add_argument("--sub", type=int, default=3, help="env steps per target frame (closedloop)")
    ap.add_argument("--targets", default="",
                    help="closedloop: dir of npz with tgt_pos/tgt_rot/grip (model abs poses); "
                         "empty = oracle (use GT bundle poses)")
    ap.add_argument("--all-targets", action="store_true",
                    help="evaluate every <demo>__s*.npz target for each demo init state")
    ap.add_argument("--gripper-policy", default="target",
                    choices=["target", "midpoint_gt_release", "sweep_gt_release"],
                    help="target = target-file gripper; midpoint_gt_release = close when "
                         "the finger-pad midpoint enters any movable-object envelope, then "
                         "release at the source demo's matching release step; "
                         "sweep_gt_release = trigger when the segment swept by the two "
                         "closing finger pads intersects an object envelope")
    ap.add_argument("--object-envelope-margin", type=float, default=0.0,
                    help="meters added to each movable-object envelope")
    ap.add_argument("--gripper-settle-steps", type=int, default=5,
                    help="zero-motion control steps used to finish an immediate close/open")
    ap.add_argument("--no-video", action="store_true", help="do not save rollout videos")
    ap.add_argument("--dump-only", action="store_true",
                    help="dump bundles without replaying GT actions (mode=dump only)")
    ap.add_argument("--bundles", default="", help="closedloop oracle: bundle dir for GT poses")
    args = ap.parse_args()

    if args.all_targets and (not args.targets or args.mode != "closedloop"):
        ap.error("--all-targets requires --mode closedloop and --targets")
    if args.sub <= 0 or args.num_demos <= 0 or args.demo_start < 0:
        ap.error("Expected positive --sub and --num-demos and nonnegative --demo-start")
    suite = benchmark.get_benchmark_dict()[args.suite]()
    task_ids = args.task_ids if args.task_ids is not None else list(range(min(args.max_tasks, suite.n_tasks)))
    os.makedirs(args.video_out, exist_ok=True)
    if args.bundle_out:
        os.makedirs(args.bundle_out, exist_ok=True)

    results = []
    for task_id in task_ids:
        task = suite.get_task(task_id)
        demo_file = _demo_file(args.datasets, args.suite, task)
        if demo_file is None:
            print(f"[skip] task{task_id} {task.name}: no demo hdf5 under {args.datasets}/{args.suite}")
            continue
        env = get_env(task, args.resolution, args.seed)
        K, E = mujoco_KE(env.sim, "agentview", args.resolution, args.resolution)
        object_envelopes = pad_ids = None
        if args.gripper_policy != "target":
            object_envelopes, pad_ids = build_object_envelopes(env)
        with h5py.File(demo_file, "r") as f:
            dkeys = sorted(f["data"].keys(), key=lambda k: int(k.split("_")[-1]))
            demo_end = args.demo_start + args.num_demos
            for di, dk in list(enumerate(dkeys))[args.demo_start:demo_end]:
                states = f["data"][dk]["states"][()]
                actions = f["data"][dk]["actions"][()]
                tag = f"{args.suite}_task{task_id}_demo{di}"

                if args.mode == "dump":
                    ext, ee_pos, ee_rot, grip = render_bundle(env, states, args.resolution)
                    if args.bundle_out:
                        np.savez(os.path.join(args.bundle_out, tag + ".npz"),
                                 ext=ext, ee_pos=ee_pos, ee_rot=ee_rot, grip=grip,
                                 K=K, E=E, gt_actions=actions, init_state=states[0],
                                 task_id=task_id, demo=di, suite=args.suite,
                                 lang=task.language, resolution=args.resolution)
                    if args.dump_only:
                        print(f"[dump] {tag}: frames={len(ext)}")
                        continue
                    succ, frames = rollout_actions(env, states[0], actions, args.num_wait)
                elif args.mode == "closedloop":
                    # CLOSED-LOOP absolute-pose servo. oracle: targets = GT bundle
                    # poses; model: targets = predicted absolute poses (from --targets).
                    if args.targets:
                        if args.all_targets:
                            target_paths = sorted(glob.glob(os.path.join(args.targets,
                                                                         tag + "__s*.npz")))
                        else:
                            target_paths = [os.path.join(args.targets, tag + ".npz")]
                        target_paths = [tp for tp in target_paths if os.path.exists(tp)]
                        if not target_paths:
                            print(f"[skip] {tag}: no targets under {args.targets}"); continue
                        for tp in target_paths:
                            target_tag = os.path.splitext(os.path.basename(tp))[0]
                            td = np.load(tp)
                            tgt_pos, tgt_rot, gcmd = td["tgt_pos"], td["tgt_rot"], td["grip"]
                            target_frames = (td["frames"] if "frames" in td
                                             else np.arange(len(tgt_pos)))
                            succ, frames, grip_events = rollout_closedloop(
                                env, states[0], tgt_pos, tgt_rot, gcmd, args.num_wait,
                                gain=args.gain, sub=args.sub,
                                gripper_policy=args.gripper_policy,
                                gt_grip=actions[:, 6], target_frames=target_frames,
                                object_envelopes=object_envelopes, pad_ids=pad_ids,
                                envelope_margin=args.object_envelope_margin,
                                gripper_settle_steps=args.gripper_settle_steps)
                            sfx = "success" if succ else "failure"
                            if not args.no_video:
                                imageio.mimwrite(
                                    os.path.join(args.video_out,
                                                 f"{target_tag}_{args.mode}_{sfx}.mp4"),
                                    frames, fps=args.fps)
                            results.append((target_tag, args.mode, succ))
                            print(f"[{args.mode}] {target_tag}: success={succ} "
                                  f"steps={len(frames)} grip_events={grip_events}")
                        continue
                    else:  # oracle: render GT poses from this demo's states
                        _, ee_pos, ee_rot, _ = render_bundle(env, states, args.resolution)
                        tgt_pos, tgt_rot = ee_pos.astype(np.float64), ee_rot
                        gcmd = np.sign(actions[:len(tgt_pos), 6])
                        gcmd[gcmd == 0] = -1.0
                    succ, frames, _ = rollout_closedloop(
                        env, states[0], tgt_pos, tgt_rot, gcmd, args.num_wait,
                        gain=args.gain, sub=args.sub)
                else:  # model
                    mpath = os.path.join(args.model_actions, tag + ".npz")
                    if not os.path.exists(mpath):
                        print(f"[skip] {tag}: no model actions at {mpath}"); continue
                    md = np.load(mpath)
                    succ, frames = rollout_actions(env, states[0], md["env_actions"], args.num_wait)

                sfx = "success" if succ else "failure"
                if not args.no_video:
                    imageio.mimwrite(os.path.join(args.video_out,
                                                  f"{tag}_{args.mode}_{sfx}.mp4"),
                                     frames, fps=args.fps)
                results.append((tag, args.mode, succ))
                print(f"[{args.mode}] {tag}: success={succ} steps={len(frames)}")
        env.close()

    n = len(results); ns = sum(r[2] for r in results)
    print(f"\n[summary] {args.mode} {args.suite}: success {ns}/{n} = "
          f"{100*ns/max(n,1):.1f}%")
    Path = __import__("pathlib").Path
    Path(args.video_out, f"summary_{args.mode}.json").write_text(json.dumps(
        {"mode": args.mode, "suite": args.suite, "n": n, "success": ns,
         "rate": ns / max(n, 1), "rows": results}, indent=2))


if __name__ == "__main__":
    main()
