"""LIBERO(-plus) offline dumper -- run in the libero / openvla-oft conda env.

Replays the LIBERO demonstration hdf5 (exact stored mujoco states) for each task
and records, per frame, the realized end-effector pose plus the exterior and
wrist RGB the model expects. No policy / no server -- this only produces the
ground-truth "arm change" + observations; scoring happens later in canonical_vla
via canonical_action.eval_sim.score_sim.

Obs mapping (verified against examples/LIBERO-plus/eval_files/eval_libero.py):
    exterior = obs["agentview_image"]              (flipped 180, as in training)
    wrist    = obs["robot0_eye_in_hand_image"]     (flipped 180)
    ee_pos   = obs["robot0_eef_pos"]               (base frame, m)
    ee_quat  = obs["robot0_eef_quat"]              (xyzw)
    grip     = obs["robot0_gripper_qpos"][0]

Usage:
    python dump_libero.py --suite libero_goal --num-demos 5 --max-tasks 10 \
        --dump-root <dir>
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import types

import numpy as np

try:
    from ._common import write_episode, quat_xyzw_to_mat, euler_to_mat
    from ._calib import mujoco_KE, load_calib_override
except ImportError:  # direct script execution from this directory
    from _common import write_episode, quat_xyzw_to_mat, euler_to_mat
    from _calib import mujoco_KE, load_calib_override


def _sim_handle(env):
    """robosuite MjSim behind LIBERO's OffScreenRenderEnv wrappers."""
    return getattr(env, "sim", None) or env.env.sim


def _exterior_calib(args, env=None, resolution=None):
    """Return (ext_K, ext_E) for the agentview camera, or (None, None).

    --cam-calib-json wins; else --with-calib auto-extracts from the live sim. The
    180-deg image flip used at collect time is an isometry, so px_per_m (and thus
    the normalization) is unaffected by feeding the un-flipped camera_utils K/E.
    """
    if getattr(args, "cam_calib_json", None):
        (k, e), _ = load_calib_override(args.cam_calib_json)
        if e is not None:
            return k, e
    if getattr(args, "with_calib", False) and env is not None:
        try:
            return mujoco_KE(_sim_handle(env), "agentview", resolution, resolution)
        except Exception as exc:  # noqa: BLE001
            print(f"[libero] WARN calib extraction failed ({exc}); dumping eval-only")
    return None, None


def _ensure_skimage_gaussian():
    """LIBERO imports skimage.filters.gaussian; openvla-oft may only have scipy."""
    try:
        from skimage.filters import gaussian  # noqa: F401
        return
    except ModuleNotFoundError:
        pass

    from scipy.ndimage import gaussian_filter

    def gaussian(image, sigma=1, output=None, mode="nearest", preserve_range=False, **_):
        arr = np.asarray(image)
        if arr.ndim == 3:
            sig = (sigma, sigma, 0)
        else:
            sig = sigma
        out = gaussian_filter(arr, sigma=sig, mode=mode)
        if output is not None:
            output[...] = out
            return output
        return out if preserve_range else out.astype(arr.dtype, copy=False)

    skimage_mod = sys.modules.setdefault("skimage", types.ModuleType("skimage"))
    filters_mod = types.ModuleType("skimage.filters")
    filters_mod.gaussian = gaussian
    skimage_mod.filters = filters_mod
    sys.modules["skimage.filters"] = filters_mod


def _libero_env(task, resolution, seed):
    from libero.libero import get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    import pathlib
    bddl = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env = OffScreenRenderEnv(bddl_file_name=str(bddl),
                             camera_heights=resolution, camera_widths=resolution)
    env.seed(seed)
    return env


def _find_matching_task_name(raw_data_dir: str, task_name: str) -> str:
    """Match LIBERO-plus data_gen.py: tolerate truncated/sanitized hdf5 names."""
    try:
        files = [
            os.path.splitext(f)[0].replace("_demo", "")
            for f in os.listdir(raw_data_dir)
            if f.endswith("_demo.hdf5")
        ]
    except FileNotFoundError:
        return task_name
    for prefix_len in range(40, 0, -5):
        prefix = task_name[:prefix_len]
        matched = [f for f in files if f[:prefix_len] == prefix]
        if matched:
            return matched[0]
    return task_name


def _demo_path(suite: str, task, demo_root: str | None) -> str:
    if demo_root:
        ds = os.path.join(demo_root, suite) if os.path.isdir(os.path.join(demo_root, suite)) else demo_root
    else:
        from libero.libero import get_libero_path
        ds = os.path.join(get_libero_path("datasets"), suite)
    clean_name = _find_matching_task_name(ds, task.name)
    return os.path.join(ds, f"{clean_name}_demo.hdf5")


def _collect_obs(obs, ext, wrist, ee_pos, ee_rot, grip):
    ext.append(np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]))
    wrist.append(np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1]))
    ee_pos.append(np.asarray(obs["robot0_eef_pos"], dtype=np.float32))
    ee_rot.append(quat_xyzw_to_mat(obs["robot0_eef_quat"]))
    grip.append(float(np.asarray(obs["robot0_gripper_qpos"]).reshape(-1)[0]))


def _read_video(path: str) -> np.ndarray:
    import cv2

    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame[:, :, ::-1])
    cap.release()
    if not frames:
        raise RuntimeError(f"failed to read video frames from {path}")
    return np.ascontiguousarray(np.stack(frames).astype(np.uint8))


def _maybe_dump_lerobot(args) -> bool:
    """Fallback for converted LIBERO LeRobot datasets when raw hdf5 is absent."""
    root = args.demo_root
    if not root:
        return False
    data_glob = os.path.join(root, "data", "chunk-*", "episode_*.parquet")
    parquet_files = sorted(glob.glob(data_glob))
    if not parquet_files:
        return False

    import pandas as pd

    max_eps = args.num_demos * args.max_tasks
    ext_K, ext_E = _exterior_calib(args)  # lerobot fallback has no live sim -> override only
    for fp in parquet_files[:max_eps]:
        ep = int(os.path.basename(fp).split("_")[1].split(".")[0])
        chunk = ep // 1000
        ext_fp = os.path.join(root, "videos", f"chunk-{chunk:03d}",
                              "observation.images.image", f"episode_{ep:06d}.mp4")
        wrist_fp = os.path.join(root, "videos", f"chunk-{chunk:03d}",
                                "observation.images.wrist_image", f"episode_{ep:06d}.mp4")
        if not (os.path.exists(ext_fp) and os.path.exists(wrist_fp)):
            print(f"[libero] SKIP lerobot ep{ep}: missing video(s)")
            continue
        df = pd.read_parquet(fp)
        state = np.stack(df["observation.state"].to_numpy()).astype(np.float64)
        ext = _read_video(ext_fp)
        wrist = _read_video(wrist_fp)
        T = min(len(df), ext.shape[0], wrist.shape[0])
        idx = np.arange(0, T, args.frame_skip)
        if len(idx) < 2:
            continue
        ee_pos = state[idx, 0:3].astype(np.float32)
        ee_rot = np.stack([euler_to_mat(r, order="xyz") for r in state[idx, 3:6]])
        grip = state[idx, 6] if state.shape[1] > 6 else np.zeros(len(idx), dtype=np.float32)
        write_episode(
            args.dump_root, env="libero", dataset=args.suite, episode=ep,
            ext=ext[idx], wrist=wrist[idx], ee_pos=ee_pos, ee_rot=ee_rot,
            grip=np.asarray(grip, np.float32), fps=20.0,
            source=os.path.relpath(fp, root), note="lerobot parquet+mp4",
            ext_K=ext_K, ext_E=ext_E)
        print(f"[libero] lerobot {args.suite} ep{ep}: {len(idx)} frames")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="libero_goal")
    ap.add_argument("--dump-root", required=True)
    ap.add_argument("--num-demos", type=int, default=5)
    ap.add_argument("--max-tasks", type=int, default=10)
    ap.add_argument("--frame-skip", type=int, default=1)
    ap.add_argument("--resolution", type=int, default=256)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--demo-root", default=os.environ.get("LIBERO_DEMO_ROOT"),
                    help="override LIBERO dataset root containing <suite>/*_demo.hdf5")
    ap.add_argument("--state-replay", action="store_true",
                    help="render each stored mujoco state directly instead of replaying stored actions")
    ap.add_argument("--with-calib", action="store_true",
                    help="also extract+store agentview K/E (world->cam OpenCV) for the aligned-data path")
    ap.add_argument("--cam-calib-json", default=None,
                    help="explicit exterior/wrist K/E override (see _calib.load_calib_override)")
    args = ap.parse_args()

    if _maybe_dump_lerobot(args):
        return

    _ensure_skimage_gaussian()
    from libero.libero import benchmark
    suite = benchmark.get_benchmark_dict()[args.suite]()
    n_tasks = min(args.max_tasks, suite.n_tasks)

    for task_id in range(n_tasks):
        task = suite.get_task(task_id)
        demo_file = _demo_path(args.suite, task, args.demo_root)
        if not os.path.exists(demo_file):
            print(f"[libero] MISSING demo hdf5 for task {task_id} ({task.name}): {demo_file}")
            continue
        env = _libero_env(task, args.resolution, args.seed)
        ext_K, ext_E = _exterior_calib(args, env=env, resolution=args.resolution)
        import h5py
        with h5py.File(demo_file, "r") as f:
            demo_keys = sorted(f["data"].keys(), key=lambda k: int(k.split("_")[-1]))
            for di, dk in enumerate(demo_keys[:args.num_demos]):
                actions = f["data"][dk]["actions"][()]
                states = f["data"][dk]["states"][()]
                ext, wrist, ee_pos, ee_rot, grip = [], [], [], [], []
                if args.state_replay:
                    for t in range(0, len(states), args.frame_skip):
                        obs = env.set_init_state(states[t])
                        _collect_obs(obs, ext, wrist, ee_pos, ee_rot, grip)
                else:
                    env.reset()
                    obs = env.set_init_state(states[0])
                    dummy_action = [0, 0, 0, 0, 0, 0, -1]
                    for _ in range(10):
                        obs, _, _, _ = env.step(dummy_action)
                    for t, action in enumerate(actions):
                        if t % args.frame_skip == 0:
                            _collect_obs(obs, ext, wrist, ee_pos, ee_rot, grip)
                        obs, _, _, _ = env.step(action.tolist())
                if len(ext) < 2:
                    continue
                write_episode(
                    args.dump_root, env="libero", dataset=args.suite, episode=task_id * 1000 + di,
                    ext=np.stack(ext), wrist=np.stack(wrist),
                    ee_pos=np.stack(ee_pos), ee_rot=np.stack(ee_rot),
                    grip=np.asarray(grip, np.float32), fps=20.0,
                    source=os.path.basename(demo_file), note=task.name,
                    ext_K=ext_K, ext_E=ext_E)
                print(f"[libero] {args.suite} task{task_id} {dk}: {len(ext)} frames")
        env.close()


if __name__ == "__main__":
    main()
