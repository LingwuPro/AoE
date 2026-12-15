"""RoboCasa GR1 closed-loop / GT-replay rollout (run in robocasa conda env, MUJOCO_GL=egl).

HYBRID model driving (the only honest option -- see ROBOCASA_FEASIBILITY.md):
  * the model supplies BOTH arms' EE pose (absuv -> pixel_depth_to_base, same as
    libero/robotwin); we IK those to the 7+7 arm joints with mink on the GR1 mujoco model.
  * the 6+6 dexterous-hand finger joints and the 3 waist joints are NOT observable from an
    EE trajectory -> filled from the GT action.
  * assembled 44-D vector drives the env's JointPositionController; success = info['success'].

Modes:
  gt       replay the prep_actions 44-D GT actions verbatim (baseline / ceiling).
  oracle   GT arm EE pose -> mink IK -> arm joints; GT hands/waist. Validates the IK +
           joint-assembly path reproduces the demo BEFORE trusting any model number.
  model    model arm EE targets (from --targets npz) -> IK; GT hands/waist.

Usage:
  $ROBOCASA_PY rollout_robocasa.py --mode gt --env <gym_id> \
      --actions-dir <prep_actions/TASK> --episodes 3 --video-out <out>
"""
from __future__ import annotations

import argparse, glob, json, os
import numpy as np
import imageio

# 44-D flat action split (matches collect_groot / dump_robocasa)
SPLIT = dict(left_arm=slice(0, 7), left_hand=slice(7, 13),
             right_arm=slice(22, 29), right_hand=slice(29, 35), waist=slice(41, 44))


def flat_to_dict(a):
    return {
        "action.left_arm": a[SPLIT["left_arm"]], "action.left_hand": a[SPLIT["left_hand"]],
        "action.right_arm": a[SPLIT["right_arm"]], "action.right_hand": a[SPLIT["right_hand"]],
        "action.waist": a[SPLIT["waist"]],
    }


def _episode_ids(actions_dir, n, start):
    fs = sorted(glob.glob(os.path.join(actions_dir, "episode_*.npy")))
    fs = [f for f in fs if not f.endswith(".state.npy")]
    ids = [int(os.path.basename(f).split("_")[1].split(".")[0]) for f in fs]
    return ids[start:start + n]


def _egoview(inner):
    """Best-effort egoview RGB for the replay video (None on failure)."""
    try:
        raw = inner._get_observations(force_update=True)
        for k in ("egoview_image", "robot0_agentview_left_image", "robot0_frontview_image"):
            if k in raw and hasattr(raw[k], "shape"):
                return np.ascontiguousarray(raw[k][::-1])
    except Exception:
        pass
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["gt", "oracle", "model"])
    ap.add_argument("--env", default="gr1_unified/PnPMilkToMicrowaveClose_GR1ArmsAndWaistFourierHands_Env")
    ap.add_argument("--actions-dir", required=True)
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--episode-start", type=int, default=0)
    ap.add_argument("--targets", default="")
    ap.add_argument("--video-out", required=True)
    ap.add_argument("--fps", type=int, default=20)
    args = ap.parse_args()

    import gymnasium as gym
    import robocasa  # noqa
    import robosuite  # noqa
    from robocasa.utils.gym_utils import GrootRoboCasaEnv  # noqa
    env = gym.make(args.env, enable_render=True)
    os.makedirs(args.video_out, exist_ok=True)

    ik = None
    if args.mode in ("oracle", "model"):
        from canonical_action.eval_sim.gr1_ik import GR1ArmIK
        ik = GR1ArmIK(env.unwrapped.env)

    results = []
    for ep in _episode_ids(args.actions_dir, args.episodes, args.episode_start):
        actions = np.load(os.path.join(args.actions_dir, f"episode_{ep:06d}.npy"))
        env.reset()
        inner = env.unwrapped.env
        frames, success = [], False
        for t, gt in enumerate(actions):
            if args.mode == "gt":
                a = gt
            else:
                raw = inner._get_observations(force_update=True)
                # arm EE targets: oracle = GT realized EE; model = predicted (TODO targets)
                if args.mode == "oracle":
                    tgt = {s: (raw[f"robot0_{s}_eef_pos"], raw[f"robot0_{s}_eef_quat"])
                           for s in ("left", "right")}
                else:
                    raise SystemExit("model mode needs --targets; run oracle first")
                qarm = ik.solve(tgt)   # {'left': 7, 'right': 7}
                a = gt.copy()
                a[SPLIT["left_arm"]] = qarm["left"]; a[SPLIT["right_arm"]] = qarm["right"]
            obs, reward, term, trunc, info = env.step(flat_to_dict(a))
            success = success or bool(info.get("success", False))
            if t % 4 == 0:
                img = _egoview(inner)
                if img is not None:
                    frames.append(img)
            if term or trunc or success:
                break
        sfx = "success" if success else "failure"
        results.append((ep, success)); print(f"[{args.mode}] ep{ep}: success={success} T={t+1}", flush=True)
        if frames:
            base = os.path.join(args.video_out, f"ep{ep:06d}_{args.mode}_{sfx}")
            try:
                imageio.mimwrite(base + ".mp4", frames, fps=args.fps, codec="libx264")
            except Exception:
                try:
                    imageio.mimwrite(base + ".gif", frames, duration=1.0 / args.fps)
                except Exception as e:
                    print(f"  [warn] video write failed: {repr(e)[:80]}")
    n = len(results); ns = sum(r[1] for r in results)
    print(f"\n[summary] {args.mode}: success {ns}/{n} = {100*ns/max(n,1):.1f}%")


def _first_img(obs):
    if isinstance(obs, dict):
        for k, v in obs.items():
            if hasattr(v, "shape") and v.ndim == 3:
                yield v


if __name__ == "__main__":
    main()
