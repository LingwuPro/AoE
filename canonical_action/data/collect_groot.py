"""GR00T (robocasa GR1) LIVE-inference data collector -> aligned LeRobot.

Drives the GR1 env with the policy SERVER (server_policy.py on a port; this process
is the env-side client, same as eval's PolicyWarper) and, every env step, records the
native ego frame + realized EE world pose (robot0_{left,right}_eef_pos/quat) + gripper
+ the egoview OpenCV K/E read straight from the sim via robosuite (proven correct on
self-render -- see groot_label_verify). On episode end it writes ONE aligned LeRobot
episode directly (cartesian 12-d [Lpos,Leuler,Rpos,Reuler] + camera_intrinsics/extrinsics
cols + an ENCODED cam_high_rgb mp4 of the 256-mapped ego frames), tagged with success.

This is the new-data path (NOT trajectory replay): actions come from the model. Because
the K/E + eef are read live from the same sim state we render, the projection is
self-consistent (unlike the pre-recorded dataset whose frames were misaligned with state).

Output layout: <out>/<task>/{data/chunk-000/episode_XXXXXX.parquet,
                              videos/chunk-000/observation.images.cam_high_rgb/episode_XXXXXX.mp4,
                              meta/{info.json,tasks.jsonl,episodes.jsonl}}

Run (robocasa env; server must already be listening on --port):
  PYTHONPATH=$MR_DS MUJOCO_GL=egl <robocasa_py> -m ... collect_groot \
    --task PnPCanToDrawerClose --port 6480 --n-episodes 20 --max-steps 480 \
    --n-action-steps 12 --out <aligned_out>
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

NATIVE_W, NATIVE_H = 1280, 800
RES = 256
EGO = "egoview"
ENV_SUFFIX = "_GR1ArmsAndWaistFourierHands_Env"
CART_KEY = "observation.state.cartesian_position"
GRIP_KEY = "observation.state.gripper_position"
EXT_NAME = "cam_high_rgb"
IMG_PREFIX = "observation.images."


def native_to_256(u, v):
    sc = RES / float(NATIVE_W); yoff = (NATIVE_W - NATIVE_H) / 2.0
    return u * sc, (v + yoff) * sc


def process_img_256(img):
    """Same as GrootRoboCasaEnv.process_img: pad H->W square then resize to 256."""
    import cv2
    h, w = img.shape[:2]
    if h != w:
        dim = max(h, w); yo = (dim - h) // 2; xo = (dim - w) // 2
        img = np.pad(img, ((yo, yo), (xo, xo), (0, 0)))
    return cv2.resize(img, (RES, RES), interpolation=cv2.INTER_AREA)


def quat_xyzw_to_mat(q):
    x, y, z, w = q
    n = x * x + y * y + z * z + w * w
    if n < 1e-12:
        return np.eye(3)
    s = 2.0 / n
    return np.array([
        [1 - s * (y * y + z * z), s * (x * y - z * w), s * (x * z + y * w)],
        [s * (x * y + z * w), 1 - s * (x * x + z * z), s * (y * z - x * w)],
        [s * (x * z - y * w), s * (y * z + x * w), 1 - s * (x * x + y * y)],
    ])


def encode_mp4(frames_rgb, path, fps):
    import av
    path = str(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    container = av.open(path, mode="w")
    stream = container.add_stream("libx264", rate=int(round(fps)))
    stream.width = RES; stream.height = RES; stream.pix_fmt = "yuv420p"
    stream.options = {"crf": "20"}
    for fr in frames_rgb:
        frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(fr), format="rgb24")
        for pkt in stream.encode(frame):
            container.mux(pkt)
    for pkt in stream.encode():
        container.mux(pkt)
    container.close()


def write_info(outdir, n_eps, n_frames, fps):
    feats = {
        CART_KEY: {"dtype": "float32", "shape": [12], "names": None},
        GRIP_KEY: {"dtype": "float32", "shape": [2], "names": None},
        f"{IMG_PREFIX}{EXT_NAME}": {"dtype": "video", "shape": [RES, RES, 3],
            "names": ["height", "width", "rgb"],
            "info": {"video.fps": float(fps), "video.codec": "h264", "video.height": RES,
                     "video.width": RES, "video.channels": 3, "video.pix_fmt": "yuv420p",
                     "video.is_depth_map": False, "has_audio": False}},
        f"camera_intrinsics.{EXT_NAME}": {"dtype": "float32", "shape": [9], "names": None},
        f"camera_extrinsics.{EXT_NAME}": {"dtype": "float32", "shape": [16], "names": None},
    }
    info = {"codebase_version": "v2.1", "robot_type": "gr1",
            "total_episodes": n_eps, "total_frames": n_frames, "total_tasks": 1,
            "total_videos": n_eps, "total_chunks": 1, "chunks_size": 1000,
            "fps": int(round(fps)), "splits": {"train": f"0:{n_eps}"},
            "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
            "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
            "features": feats, "camera_mapping": {"exterior": f"{IMG_PREFIX}{EXT_NAME}"}}
    (Path(outdir) / "meta").mkdir(parents=True, exist_ok=True)
    (Path(outdir) / "meta" / "info.json").write_text(json.dumps(info, indent=1, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=6480)
    ap.add_argument("--ckpt", required=True, help="for unnorm stats (PolicyWarper)")
    ap.add_argument("--n-episodes", type=int, default=20)
    ap.add_argument("--max-steps", type=int, default=480)
    ap.add_argument("--n-action-steps", type=int, default=12)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=float, default=20.0)
    ap.add_argument("--start-episode", type=int, default=0)
    args = ap.parse_args()

    from scipy.spatial.transform import Rotation as Rot
    import gymnasium as gym
    import robocasa  # noqa
    import robosuite  # noqa
    from robocasa.utils.gym_utils import GrootRoboCasaEnv  # noqa
    from robosuite.utils.camera_utils import get_camera_transform_matrix, get_camera_intrinsic_matrix
    from examples.Robocasa_tabletop.eval_files.model2robocasa_interface import PolicyWarper

    env_name = f"gr1_unified/{args.task}{ENV_SUFFIX}"
    env = gym.make(env_name, enable_render=True)
    inner = env.unwrapped.env

    def head_KE(sim):
        """Native ego K (3x3) + the K mapped to the 256 frame (pad H->W then resize)."""
        Kn = np.asarray(get_camera_intrinsic_matrix(sim, EGO, NATIVE_H, NATIVE_W), float)
        K256 = Kn.copy()
        K256[0, :] *= RES / NATIVE_W
        K256[1, 0] *= RES / NATIVE_W
        K256[1, 1] *= RES / NATIVE_W
        K256[1, 2] = (Kn[1, 2] + (NATIVE_W - NATIVE_H) / 2.0) * RES / NATIVE_W
        return Kn, K256

    policy = PolicyWarper(policy_ckpt_path=args.ckpt, host=args.host, port=args.port,
                          image_size=[256, 256], n_action_steps=args.n_action_steps)

    outdir = Path(args.out) / args.task
    fps = args.fps
    n_eps = n_frames = 0
    ep_records = []

    def get_modality_obs():
        """Build the groot obs dict the PolicyWarper expects (batched N=1)."""
        return env.unwrapped.get_groot_observation(inner._get_observations(force_update=True)) \
            if hasattr(env.unwrapped, "get_groot_observation") else None

    for epi in range(args.start_episode, args.start_episode + args.n_episodes):
        obs, _ = env.reset()
        sim = inner.sim                         # re-fetch: reset rebuilds the MjSim/model
        K_native, K256 = head_KE(sim)
        Kf = K256.astype(np.float32).reshape(9)
        policy.reset(obs.get("annotation.human.coarse_action"))
        frames = []; carts = []; grips = []; Es = []
        success = False
        steps = 0
        done = False
        while not done and steps < args.max_steps:
            # PolicyWarper expects batched (N=1, T_obs=1, ...) + key "video.ego_view".
            # The model was trained/eval'd on the BG-CROP ego view (eval's get_action
            # renames video.ego_view_bg_crop_pad_res256_freq20 -> video.ego_view), so
            # feed THAT to the policy. (We still SAVE the pad/full ego for labeling,
            # which is the projection-consistent frame.)
            ego_for_policy = obs.get("video.ego_view_bg_crop_pad_res256_freq20",
                                     obs["video.ego_view_pad_res256_freq20"])
            batched = {
                "annotation.human.coarse_action": [obs["annotation.human.coarse_action"]],
                "video.ego_view": ego_for_policy[None, None],
                "state.left_arm": obs["state.left_arm"][None, None],
                "state.right_arm": obs["state.right_arm"][None, None],
                "state.left_hand": obs["state.left_hand"][None, None],
                "state.right_hand": obs["state.right_hand"][None, None],
                "state.waist": obs["state.waist"][None, None],
            }
            act = policy.step(batched)["actions"]
            n_sub = act["action.left_arm"].shape[1]
            for j in range(n_sub):
                a = {
                    "action.left_arm": act["action.left_arm"][0, j],
                    "action.left_hand": act["action.left_hand"][0, j],
                    "action.right_arm": act["action.right_arm"][0, j],
                    "action.right_hand": act["action.right_hand"][0, j],
                    "action.waist": act["action.waist"][0, j],
                }
                raw = inner._get_observations(force_update=True)
                # raw egoview_image is MuJoCo bottom-origin; the robosuite projection
                # (get_camera_transform_matrix) is top-origin -> flip the stored frame so
                # cart->pixel lands on the gripper (verified: orient_flip tracks, raw doesn't).
                ego = np.asarray(raw["egoview_image"])[::-1]
                pL = np.asarray(raw["robot0_left_eef_pos"], float)
                pR = np.asarray(raw["robot0_right_eef_pos"], float)
                RL = quat_xyzw_to_mat(np.asarray(raw["robot0_left_eef_quat"], float))
                RR = quat_xyzw_to_mat(np.asarray(raw["robot0_right_eef_quat"], float))
                gL = float(np.mean(np.abs(raw.get("robot0_left_gripper_qpos", [0.0]))))
                gR = float(np.mean(np.abs(raw.get("robot0_right_gripper_qpos", [0.0]))))
                Tm = get_camera_transform_matrix(sim, EGO, NATIVE_H, NATIVE_W)  # world->pixel(native)
                eulL = Rot.from_matrix(RL).as_euler("xyz")
                eulR = Rot.from_matrix(RR).as_euler("xyz")
                frames.append(process_img_256(ego))
                carts.append(np.concatenate([pL, eulL, pR, eulR]).astype(np.float32))
                grips.append(np.asarray([gL, gR], np.float32))
                Es.append(Tm.astype(np.float32))  # store world->pixel(native); E recoverable but we keep K/E sep
                obs, reward, terminated, truncated, info = env.step(a)
                success = success or bool(info.get("success", False))
                steps += 1
                done = bool(terminated or truncated) or steps >= args.max_steps
                if done:
                    break
        T = len(frames)
        if T < 2:
            print(f"[collect] {args.task} ep{epi}: too short ({T}), skip", flush=True)
            continue
        # build E (world->cam OpenCV 4x4) from world->pixel: E = inv(K_native_exp) @ Tm
        Kexp = np.eye(4); Kexp[:3, :3] = K_native
        Kexp_inv = np.linalg.inv(Kexp)
        E_arr = np.stack([(Kexp_inv @ Tm).astype(np.float32).reshape(16) for Tm in Es])

        # robocasa env has NO pandas/pyarrow -> dump npz + encode mp4 here; the parquet
        # is written by the canonical_vla finalize stage (collect_groot_finalize).
        npz_dir = outdir / "_staged"
        npz_dir.mkdir(parents=True, exist_ok=True)
        np.savez(npz_dir / f"episode_{epi:06d}.npz",
                 cart=np.stack(carts), grip=np.stack(grips), K=Kf, E=E_arr,
                 success=np.asarray([success]))
        vpath = outdir / "videos" / "chunk-000" / f"{IMG_PREFIX}{EXT_NAME}" / f"episode_{epi:06d}.mp4"
        encode_mp4(frames, vpath, fps)
        ep_records.append({"episode_index": epi, "length": T, "success": bool(success)})
        n_eps += 1; n_frames += T
        print(f"[collect] {args.task} ep{epi}: T={T} success={success}", flush=True)

    if n_eps == 0:
        print(f"[collect] {args.task}: no episodes written"); env.close(); return
    # stash run-level meta for the finalize stage
    (outdir / "_staged").mkdir(parents=True, exist_ok=True)
    (outdir / "_staged" / "run_meta.json").write_text(json.dumps(
        {"task": args.task, "fps": fps, "records": ep_records}, ensure_ascii=False))
    n_succ = sum(r["success"] for r in ep_records)
    print(f"[collect] {args.task}: staged {n_eps} eps ({n_succ} success), {n_frames} frames "
          f"-> {outdir} (run collect_groot_finalize in canonical_vla to write parquet)", flush=True)
    env.close()


if __name__ == "__main__":
    main()
