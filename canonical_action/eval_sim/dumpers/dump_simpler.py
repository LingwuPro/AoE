"""SimplerEnv (bridge / google_robot) offline dumper -- run in the simpler conda env.

SCAFFOLD (higher risk). SimplerEnv (ManiSkill2) has a single 3rd-person camera and
no eye-in-hand view, so this dumper:
  (1) mounts a hand camera in-sim  -> see sim_patches/simpler_wrist_cam.py
  (2) reads the realized TCP pose from the obs dict (no FK needed)
  (3) gets motion by replaying a recorded action sequence (OXE bridge / RT-1),
      since SimplerEnv ships no scripted expert.

VERIFY:
  * env id per setup (bridge vs google_robot) and camera registration -- maniskill2_evaluator.py.
  * obs path to TCP pose: default obs["extra"]["tcp_pose"] = [x,y,z, qw,qx,qy,qz].
  * action file format to replay (delta-EE 7d) and control_mode.
"""
from __future__ import annotations

import argparse

import numpy as np

try:
    from ._common import write_episode, quat_wxyz_to_mat
    from ._calib import maniskill_KE, load_calib_override
except ImportError:  # direct script execution from this directory
    from _common import write_episode, quat_wxyz_to_mat
    from _calib import maniskill_KE, load_calib_override


def _exterior_calib(args, obs, ext_cam):
    """(ext_K, ext_E) from ManiSkill2 camera_param, or override, or (None,None)."""
    if getattr(args, "cam_calib_json", None):
        (k, e), _ = load_calib_override(args.cam_calib_json)
        if e is not None:
            return k, e
    if getattr(args, "with_calib", False):
        try:
            return maniskill_KE(obs["camera_param"][ext_cam])  # VERIFY obs key on your build
        except Exception as exc:  # noqa: BLE001
            print(f"[simpler] WARN calib extraction failed ({exc}); dumping eval-only")
    return None, None

SETUP = {
    "bridge":       dict(env_id="WidowX-BridgeV2", wrist_cam="hand_camera", ext_cam="3rd_view_camera"),
    "google_robot": dict(env_id="GoogleRobot-Pick", wrist_cam="hand_camera", ext_cam="overhead_camera"),
}  # VERIFY env ids + camera names against your SimplerEnv build


def _tcp_pose(obs):
    tcp = np.asarray(obs["extra"]["tcp_pose"], dtype=np.float64).reshape(-1)  # VERIFY path
    return tcp[0:3].astype(np.float32), quat_wxyz_to_mat(tcp[3:7])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setup", choices=list(SETUP), required=True)
    ap.add_argument("--dump-root", required=True)
    ap.add_argument("--actions", required=True, help="npz/np file: (E,T,7) delta-EE actions to replay")
    ap.add_argument("--num-episodes", type=int, default=20)
    ap.add_argument("--frame-skip", type=int, default=1)
    ap.add_argument("--with-calib", action="store_true",
                    help="extract+store exterior K/E (world->cam OpenCV) for the aligned-data path")
    ap.add_argument("--cam-calib-json", default=None,
                    help="explicit exterior/wrist K/E override (see _calib.load_calib_override)")
    args = ap.parse_args()

    cfg = SETUP[args.setup]
    acts = np.load(args.actions, allow_pickle=True)
    acts = acts["actions"] if hasattr(acts, "files") else acts   # (E,T,7)

    # VERIFY: SimplerEnv env construction with the extra hand camera enabled.
    import simpler_env
    env = simpler_env.make(cfg["env_id"], camera_names=[cfg["ext_cam"], cfg["wrist_cam"]])  # VERIFY kwargs

    for ep in range(min(args.num_episodes, len(acts))):
        obs, _ = env.reset()
        ext_K, ext_E = _exterior_calib(args, obs, cfg["ext_cam"])
        ext, wrist, ee_pos, ee_rot, grip = [], [], [], [], []
        for t in range(0, len(acts[ep]), args.frame_skip):
            imgs = obs["image"]
            ext.append(np.ascontiguousarray(imgs[cfg["ext_cam"]]["rgb"]))
            wrist.append(np.ascontiguousarray(imgs[cfg["wrist_cam"]]["rgb"]))
            p, R = _tcp_pose(obs)
            ee_pos.append(p); ee_rot.append(R); grip.append(float(acts[ep][t][-1]))
            obs, _, term, trunc, _ = env.step(acts[ep][t])
            if term or trunc:
                break
        if len(ext) < 2:
            continue
        write_episode(
            args.dump_root, env="simpler", dataset=args.setup, episode=ep,
            ext=np.stack(ext), wrist=np.stack(wrist),
            ee_pos=np.stack(ee_pos), ee_rot=np.stack(ee_rot),
            grip=np.asarray(grip, np.float32), fps=5.0,
            source=args.actions, note=cfg["env_id"],
            ext_K=ext_K, ext_E=ext_E)
        print(f"[simpler/{args.setup}] episode {ep}: {len(ext)} frames")
    env.close()


if __name__ == "__main__":
    main()
