"""SimplerEnv (ManiSkill2/SAPIEN) LIVE-inference collector -> aligned LeRobot.

Single-arm (widowx BridgeV2 / google_robot). Drives the env with the websocket policy
server (ModelClient) and dumps, per env step: the exterior RGB, the EE world pose
(obs.extra.tcp_pose), the camera OpenCV K/E (obs.camera_param[cam].intrinsic_cv /
extrinsic_cv -- SAPIEN is already OpenCV, NO GL flip), and the gripper (agent.qpos).
Writes a single-arm aligned LeRobot task dir (cartesian 6-d [x,y,z,euler] +
camera_intrinsics/extrinsics cols + cam_high_rgb mp4), success-tagged.

Because SimplerEnv's exterior cam is world-static and SAPIEN exposes intrinsic_cv/
extrinsic_cv directly, there is NO FK and NO axis conversion -- the cleanest of all
the sim collectors.

NOTE: needs a Vulkan-capable node (SAPIEN renders via Vulkan, not MuJoCo/EGL). On a
node where `vulkaninfo --summary` shows the GPU, set
VK_ICD_FILENAMES=<conda>/share/vulkan/icd.d/nvidia_icd.json.

Run (simpler_env env; policy server listening on --port):
  SE=.../conda_env/simpler_env/bin/python
  VK_ICD_FILENAMES=.../simpler_env/share/vulkan/icd.d/nvidia_icd.json \
  PYTHONPATH=$MR_DS:$MAE $SE -m canonical_action.data.collect_simpler \
    --env-name PutEggplantInBasketScene-v0 --scene bridge_table_1_v2 --robot widowx_sink_camera_setup \
    --policy-setup widowx_bridge --port 6678 --ckpt <bridge_ckpt> \
    --n-episodes 24 --out <aligned_out> --task-name PutEggplantInBasket
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

CART_KEY = "observation.state.cartesian_position"
GRIP_KEY = "observation.state.gripper_position"
EXT_NAME = "cam_high_rgb"
IMG_PREFIX = "observation.images."

# default exterior camera per robot
ROBOT_EXT_CAM = {
    "widowx": "3rd_view_camera",
    "widowx_sink_camera_setup": "3rd_view_camera",
    "google_robot_static": "overhead_camera",
}


def quat_wxyz_to_euler(q):
    from scipy.spatial.transform import Rotation as Rot
    w, x, y, z = q
    return Rot.from_quat([x, y, z, w]).as_euler("xyz")


def encode_mp4(frames_rgb, path, fps, H, W):
    """simpler_env has cv2 but no av -> encode with cv2.VideoWriter (mp4v)."""
    import cv2
    os.makedirs(os.path.dirname(path), exist_ok=True)
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (W, H))
    for fr in frames_rgb:
        vw.write(np.ascontiguousarray(fr[:, :, ::-1]))   # rgb->bgr
    vw.release()


def write_info(outdir, n_eps, n_frames, fps, H, W):
    feats = {
        CART_KEY: {"dtype": "float32", "shape": [6], "names": None},
        GRIP_KEY: {"dtype": "float32", "shape": [1], "names": None},
        f"{IMG_PREFIX}{EXT_NAME}": {"dtype": "video", "shape": [H, W, 3],
            "names": ["height", "width", "rgb"],
            "info": {"video.fps": float(fps), "video.codec": "h264", "video.height": H,
                     "video.width": W, "video.channels": 3, "video.pix_fmt": "yuv420p",
                     "video.is_depth_map": False, "has_audio": False}},
        f"camera_intrinsics.{EXT_NAME}": {"dtype": "float32", "shape": [9], "names": None},
        f"camera_extrinsics.{EXT_NAME}": {"dtype": "float32", "shape": [16], "names": None},
    }
    info = {"codebase_version": "v2.1", "robot_type": "widowx",
            "total_episodes": n_eps, "total_frames": n_frames, "total_tasks": 1,
            "total_videos": n_eps, "total_chunks": 1, "chunks_size": 1000,
            "fps": int(round(fps)), "splits": {"train": f"0:{n_eps}"},
            "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
            "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
            "features": feats, "camera_mapping": {"exterior": f"{IMG_PREFIX}{EXT_NAME}"}}
    (Path(outdir) / "meta").mkdir(parents=True, exist_ok=True)
    (Path(outdir) / "meta" / "info.json").write_text(json.dumps(info, indent=1, ensure_ascii=False))


def maniskill_KE(cam_param):
    """obs.camera_param[cam] -> (K 3x3, E 4x4 world->cam OpenCV). SAPIEN already OpenCV."""
    K = np.asarray(cam_param["intrinsic_cv"], np.float64).reshape(3, 3)
    E34 = np.asarray(cam_param["extrinsic_cv"], np.float64).reshape(3, 4)
    E = np.eye(4); E[:3, :4] = E34
    return K, E


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env-name", required=True)
    ap.add_argument("--scene", default="bridge_table_1_v2")
    ap.add_argument("--robot", default="widowx_sink_camera_setup")
    ap.add_argument("--policy-setup", default="widowx_bridge")
    ap.add_argument("--control-mode",
                    default="arm_pd_ee_target_delta_pose_align2_gripper_pd_joint_pos")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=6678)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n-episodes", type=int, default=24)
    ap.add_argument("--max-steps", type=int, default=120)
    ap.add_argument("--control-freq", type=int, default=5)
    ap.add_argument("--sim-freq", type=int, default=500)
    ap.add_argument("--robot-init-x", type=float, default=0.147)
    ap.add_argument("--robot-init-y", type=float, default=0.028)
    ap.add_argument("--init-quat", type=float, nargs=4, default=[0, 0, 0, 1])
    ap.add_argument("--ext-cam", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--task-name", required=True)
    ap.add_argument("--fps", type=float, default=5.0)
    args = ap.parse_args()

    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    from simpler_env.utils.env.env_builder import build_maniskill2_env
    from simpler_env.utils.env.observation_utils import get_image_from_maniskill2_obs_dict
    from examples.SimplerEnv.eval_files.model2simpler_interface import ModelClient

    ext_cam = args.ext_cam or ROBOT_EXT_CAM.get(args.robot, "3rd_view_camera")
    model = ModelClient(policy_ckpt_path=args.ckpt, policy_setup=args.policy_setup,
                        host=args.host, port=args.port)

    outdir = Path(args.out) / args.task_name
    fps = args.fps
    n_eps = n_frames = 0
    ep_records = []
    H = W = None

    for epi in range(args.n_episodes):
        env = build_maniskill2_env(
            args.env_name, obs_mode="rgbd", robot=args.robot, sim_freq=args.sim_freq,
            control_mode=args.control_mode, control_freq=args.control_freq,
            max_episode_steps=args.max_steps, scene_name=args.scene,
            camera_cfgs={"add_segmentation": True}, rgb_overlay_path=None)
        obs, _ = env.reset(options={
            "obj_init_options": {"episode_id": epi},
            "robot_init_options": {"init_xy": np.array([args.robot_init_x, args.robot_init_y]),
                                   "init_rot_quat": args.init_quat}})
        task_desc = env.get_language_instruction()
        model.reset(task_desc)

        frames = []; carts = []; grips = []; Ks = []; Es = []
        done = truncated = False; success = False; steps = 0
        image = get_image_from_maniskill2_obs_dict(env, obs, camera_name=ext_cam)
        while not (done or truncated) and steps < args.max_steps:
            raw_action, action = model.step(image, task_desc)
            # record BEFORE stepping (obs corresponds to current image/state)
            ext = np.asarray(obs["image"][ext_cam]["rgb"])[..., :3]
            if H is None:
                H, W = ext.shape[:2]
            K, E = maniskill_KE(obs["camera_param"][ext_cam])
            tcp = np.asarray(obs["extra"]["tcp_pose"], float)  # [x,y,z,qw,qx,qy,qz]
            eul = quat_wxyz_to_euler(tcp[3:7])
            qpos = np.asarray(obs["agent"]["qpos"], float)
            grip = float(qpos[-1]) if qpos.size else 0.0
            frames.append(ext.astype(np.uint8))
            carts.append(np.concatenate([tcp[:3], eul]).astype(np.float32))
            grips.append(np.asarray([grip], np.float32))
            Ks.append(K.astype(np.float32).reshape(9)); Es.append(E.astype(np.float32).reshape(16))

            obs, reward, done, truncated, info = env.step(action)
            success = success or bool(info.get("success", False))
            steps += 1
            image = get_image_from_maniskill2_obs_dict(env, obs, camera_name=ext_cam)
        env.close()

        T = len(frames)
        if T < 2:
            print(f"[simpler] {args.task_name} ep{epi}: too short, skip"); continue
        # simpler_env has no pandas/pyarrow -> stage npz + cv2-encoded mp4; the parquet
        # is written by collect_simpler_finalize (canonical_vla). cart is 6-d single-arm.
        staged = outdir / "_staged"; staged.mkdir(parents=True, exist_ok=True)
        np.savez(staged / f"episode_{epi:06d}.npz",
                 cart=np.stack(carts), grip=np.stack(grips),
                 K=np.stack(Ks), E=np.stack(Es), success=np.asarray([success]))
        vpath = outdir / "videos" / "chunk-000" / f"{IMG_PREFIX}{EXT_NAME}" / f"episode_{epi:06d}.mp4"
        encode_mp4(frames, vpath, fps, H, W)
        ep_records.append({"episode_index": epi, "length": T, "success": bool(success)})
        n_eps += 1; n_frames += T
        print(f"[simpler] {args.task_name} ep{epi}: T={T} success={success}", flush=True)

    if n_eps == 0:
        print(f"[simpler] {args.task_name}: no episodes"); return
    staged = outdir / "_staged"; staged.mkdir(parents=True, exist_ok=True)
    (staged / "run_meta.json").write_text(json.dumps(
        {"task": args.task_name, "lang": task_desc, "fps": fps, "H": H, "W": W,
         "robot_type": "widowx", "n_arms": 1, "records": ep_records}, ensure_ascii=False))
    n_succ = sum(r["success"] for r in ep_records)
    print(f"[simpler] {args.task_name}: staged {n_eps} eps ({n_succ} success), {n_frames} frames "
          f"-> {outdir} (run collect_simpler_finalize in canonical_vla)", flush=True)


if __name__ == "__main__":
    main()
