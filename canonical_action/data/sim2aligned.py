"""Convert replayed-sim episode dumps into *aligned* LeRobot v2.1 datasets.

This is the SIM-FREE half of the sim->training-data path. The per-sim dumpers
(``canonical_action.eval_sim.dumpers.*``) replay demos inside each simulator's own
conda env and write per-episode ``.npz`` files containing, for every frame:

    ext, wrist        (T,H,W,3) uint8   exterior + eye-in-hand RGB
    ee_pos            (T,3)     float32 end-effector position  (world frame, m)
    ee_rot            (T,3,3)   float32 end-effector rotation  (world frame)
    ext_K, ext_E      (3,3)/(4,4)       exterior camera OpenCV intrinsics + world->cam
    wrist_K, wrist_E  (3,3)/(4,4)or(T,4,4)  wrist camera intrinsics + world->cam

This module turns those dumps into datasets that ``lerobot_data.find_tasks`` /
``video_dataset_fast`` / ``build_camera_scale`` consume unchanged:

    <out_root>/<task>/
        meta/info.json
        data/chunk-000/episode_000000.parquet      # cartesian + gripper + calib cols
        videos/chunk-000/observation.images.cam_high_rgb/episode_000000.mp4
        videos/chunk-000/observation.images.cam_left_wrist_rgb/episode_000000.mp4

The exterior camera is named ``cam_high_rgb`` and the wrists
``cam_left_wrist_rgb`` / ``cam_right_wrist_rgb`` so the existing
EXTERIOR_CANDIDATES / WRIST_CANDIDATES resolvers find them with no edits.

The extrinsic is stored as world->cam (OpenCV); ``build_camera_scale`` auto-tries
both E and inv(E), so the orientation convention only needs to be internally
consistent with ``ee_pos``. ``self_check_px_per_m`` projects the EE deltas exactly
as ``build_camera_scale`` will and prints the recovered px_per_m, so a bad
frame/convention surfaces on the sim machine immediately instead of as a silent
``insufficient_projected_pairs`` later.
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation as Rot

EXTERIOR_NAME = "cam_high_rgb"
WRIST_NAMES = ["cam_left_wrist_rgb", "cam_right_wrist_rgb"]
IMG_PREFIX = "observation.images."
CARTESIAN_KEY = "observation.state.cartesian_position"
GRIPPER_KEY = "observation.state.gripper_position"
CHUNK = 0


# ----------------------------------------------------------------------------- #
# encoders
# ----------------------------------------------------------------------------- #
def _encode_mp4(frames: np.ndarray, path: Path, fps: float) -> tuple[int, int]:
    """Encode (T,H,W,3) uint8 RGB to an h264 mp4 PyAV/decord can read.

    Returns the (height, width) actually written (cropped to even dims, which
    yuv420p requires).
    """
    import av

    frames = np.ascontiguousarray(frames, dtype=np.uint8)
    H, W = int(frames.shape[1]), int(frames.shape[2])
    H -= H % 2
    W -= W % 2
    rate = max(1, int(round(fps or 10.0)))
    path.parent.mkdir(parents=True, exist_ok=True)
    container = av.open(str(path), mode="w")
    stream = container.add_stream("libx264", rate=rate)
    stream.width, stream.height = W, H
    stream.pix_fmt = "yuv420p"
    stream.options = {"crf": "18", "g": "1"}  # g=1 -> every frame a keyframe (clean seeks)
    for f in frames:
        vf = av.VideoFrame.from_ndarray(np.ascontiguousarray(f[:H, :W, :]), format="rgb24")
        for pkt in stream.encode(vf):
            container.mux(pkt)
    for pkt in stream.encode():
        container.mux(pkt)
    container.close()
    return H, W


def _ee_to_cartesian6(ee_pos: np.ndarray, ee_rot: np.ndarray) -> np.ndarray:
    """(T,3)+(T,3,3) -> (T,6) = [x,y,z, roll,pitch,yaw]  (euler-'xyz')."""
    pos = np.asarray(ee_pos, dtype=np.float64).reshape(-1, 3)
    rot = np.asarray(ee_rot, dtype=np.float64).reshape(-1, 3, 3)
    rpy = Rot.from_matrix(rot).as_euler("xyz")
    return np.concatenate([pos, rpy], axis=1)


def _flat(M: np.ndarray, n: int) -> np.ndarray:
    return np.asarray(M, dtype=np.float32).reshape(-1)[:n]


# ----------------------------------------------------------------------------- #
# per-task writer
# ----------------------------------------------------------------------------- #
class AlignedTaskWriter:
    """Accumulate episodes for ONE task and emit a valid aligned-LeRobot dataset.

    Cameras are keyed by their canonical image name (without the
    ``observation.images.`` prefix), e.g. ``cam_high_rgb``. The first camera
    passed is treated as exterior for the info.json camera_mapping; all cameras
    get an intrinsics/extrinsics feature + column.
    """

    def __init__(self, task_dir: str | Path, fps: float, robot_type: str = "sim", n_arms: int = 1):
        self.dir = Path(task_dir)
        self.fps = float(fps or 10.0)
        self.robot_type = robot_type
        self.n_arms = int(n_arms)
        self.cams: list[str] = []          # canonical names, insertion order
        self.cam_hw: dict[str, tuple[int, int]] = {}
        self.n_eps = 0
        self.n_frames = 0

    # -- one episode -------------------------------------------------------- #
    def add_episode(
        self,
        cartesian: np.ndarray,                 # (T, 6*n_arms)
        gripper: np.ndarray | None,            # (T, n_arms) or None
        cameras: dict[str, dict],              # name -> {frames,(K),(E)}
    ) -> Path:
        cart = np.asarray(cartesian, dtype=np.float32)
        T = cart.shape[0]
        if cart.shape[1] != 6 * self.n_arms:
            raise ValueError(f"cartesian width {cart.shape[1]} != 6*n_arms ({6*self.n_arms})")

        ep = self.n_eps
        cols: dict[str, list] = {}
        cols[CARTESIAN_KEY] = [cart[t] for t in range(T)]
        if gripper is not None:
            g = np.asarray(gripper, dtype=np.float32).reshape(T, -1)
            cols[GRIPPER_KEY] = [g[t] for t in range(T)]

        for name, cam in cameras.items():
            frames = cam["frames"]
            if frames.shape[0] != T:
                raise ValueError(f"camera {name} has {frames.shape[0]} frames, cartesian has {T}")
            vkey = IMG_PREFIX + name
            vpath = self.dir / "videos" / f"chunk-{CHUNK:03d}" / vkey / f"episode_{ep:06d}.mp4"
            H, W = _encode_mp4(frames, vpath, self.fps)
            self.cam_hw.setdefault(name, (H, W))
            if name not in self.cams:
                self.cams.append(name)

            K = cam.get("K")
            E = cam.get("E")
            if K is not None:
                kflat = _flat(K, 9)
                cols[f"camera_intrinsics.{name}"] = [kflat for _ in range(T)]
            if E is not None:
                E = np.asarray(E, dtype=np.float32)
                if E.ndim == 2:                       # constant extrinsic (static cam)
                    eflat = _flat(E, 16)
                    cols[f"camera_extrinsics.{name}"] = [eflat for _ in range(T)]
                else:                                  # per-frame extrinsic (eye-in-hand)
                    cols[f"camera_extrinsics.{name}"] = [E[t].reshape(-1) for t in range(T)]

        cols["timestamp"] = (np.arange(T, dtype=np.float32) / self.fps).tolist()
        cols["frame_index"] = list(range(T))
        cols["episode_index"] = [ep] * T
        cols["index"] = [self.n_frames + t for t in range(T)]
        cols["task_index"] = [0] * T

        df = pd.DataFrame(cols)
        pq = self.dir / "data" / f"chunk-{CHUNK:03d}" / f"episode_{ep:06d}.parquet"
        pq.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(pq, index=False)

        self.n_eps += 1
        self.n_frames += T
        return pq

    # -- finalize ----------------------------------------------------------- #
    def write_info(self) -> Path:
        feats: dict[str, dict] = {
            CARTESIAN_KEY: {"dtype": "float32", "shape": [6 * self.n_arms], "names": None},
            GRIPPER_KEY: {"dtype": "float32", "shape": [self.n_arms], "names": None},
        }
        for name in self.cams:
            H, W = self.cam_hw[name]
            feats[IMG_PREFIX + name] = {
                "dtype": "video",
                "shape": [H, W, 3],
                "names": ["height", "width", "rgb"],
                "info": {
                    "video.fps": float(self.fps),
                    "video.codec": "h264",
                    "video.height": H,
                    "video.width": W,
                    "video.channels": 3,
                    "video.pix_fmt": "yuv420p",
                    "video.is_depth_map": False,
                    "has_audio": False,
                },
            }
            feats[f"camera_intrinsics.{name}"] = {"dtype": "float32", "shape": [9], "names": None}
            feats[f"camera_extrinsics.{name}"] = {"dtype": "float32", "shape": [16], "names": None}

        info = {
            "codebase_version": "v2.1",
            "robot_type": self.robot_type,
            "total_episodes": self.n_eps,
            "total_frames": self.n_frames,
            "total_tasks": 1,
            "total_videos": self.n_eps * len(self.cams),
            "total_chunks": 1,
            "chunks_size": 1000,
            "fps": int(round(self.fps)),
            "splits": {"train": f"0:{self.n_eps}"},
            "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
            "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
            "features": feats,
            "camera_mapping": {"exterior": (IMG_PREFIX + self.cams[0]) if self.cams else None},
        }
        out = self.dir / "meta" / "info.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(info, indent=1, ensure_ascii=False))
        # episodes.jsonl / tasks.jsonl are not read by our pipeline, but a minimal
        # tasks.jsonl keeps generic LeRobot tooling from choking.
        (self.dir / "meta" / "tasks.jsonl").write_text(
            json.dumps({"task_index": 0, "task": self.dir.name}, ensure_ascii=False) + "\n")
        return out


# ----------------------------------------------------------------------------- #
# projection self-check  (mirrors build_camera_scale exactly)
# ----------------------------------------------------------------------------- #
def self_check_px_per_m(task_dir: str | Path, exterior: str = EXTERIOR_NAME,
                        stride: int = 5) -> dict:
    """Project EE deltas into the exterior camera and report px_per_m.

    Uses the same projection + valid-pair filter as build_camera_scale, trying E
    and inv(E). A healthy result has status 'ok' and a finite px_per_m; anything
    else means the calib frame/convention is wrong for this dump.
    """
    task_dir = Path(task_dir)
    k_col = f"camera_intrinsics.{exterior}"
    e_col = f"camera_extrinsics.{exterior}"
    files = sorted(glob.glob(str(task_dir / "data" / "chunk-*" / "episode_*.parquet")))
    if not files:
        return {"status": "no_parquet"}

    def project(K, Tm, pts):
        ph = np.concatenate([pts, np.ones((len(pts), 1))], axis=1)
        cam = (Tm @ ph.T).T[:, :3]
        z = cam[:, 2]
        uv = (K @ cam.T).T
        return uv[:, :2] / uv[:, 2:3], z

    def ratios(K, Tm, p0, p1):
        uv0, z0 = project(K, Tm, p0)
        uv1, z1 = project(K, Tm, p1)
        dm = np.linalg.norm(p1 - p0, axis=1)
        dp = np.linalg.norm(uv1 - uv0, axis=1)
        m = (np.isfinite(dp) & np.isfinite(dm) & (dm > 1e-5) & (dp > 0.05)
             & (dp < 500.0) & (z0 > 1e-4) & (z1 > 1e-4))
        return dp[m] / dm[m]

    direct, inverse = [], []
    for fp in files:
        df = pd.read_parquet(fp)
        if k_col not in df or e_col not in df:
            return {"status": "missing_calibration", "camera": exterior}
        cart = np.stack(df[CARTESIAN_KEY].values).astype(np.float64)
        if len(cart) <= stride:
            continue
        K = np.asarray(df[k_col].iloc[0]).reshape(3, 3)
        E = np.asarray(df[e_col].iloc[0]).reshape(4, 4)
        idx = np.arange(0, len(cart) - stride, stride)
        p0, p1 = cart[idx, 0:3], cart[idx + stride, 0:3]
        direct.append(ratios(K, E, p0, p1))
        try:
            inverse.append(ratios(K, np.linalg.inv(E), p0, p1))
        except np.linalg.LinAlgError:
            pass
    d = np.concatenate(direct) if direct else np.zeros(0)
    iv = np.concatenate(inverse) if inverse else np.zeros(0)
    r, transform = (d, "extrinsics") if len(d) >= len(iv) else (iv, "inverse_extrinsics")
    if len(r) < 10:
        return {"status": "insufficient_projected_pairs", "n_valid": int(len(r))}
    return {"status": "ok", "px_per_m": float(np.median(r)), "transform": transform,
            "n_valid": int(len(r)), "p10": float(np.quantile(r, 0.1)),
            "p90": float(np.quantile(r, 0.9))}


# ----------------------------------------------------------------------------- #
# npz -> aligned converter
# ----------------------------------------------------------------------------- #
def _load_npz_episode(z) -> dict:
    out = {k: z[k] for k in z.files if k != "meta"}
    if "meta" in z.files:
        out["meta"] = json.loads(bytes(z["meta"].tolist()).decode("utf-8"))
    return out


def convert_from_npz(dump_root: str | Path, out_root: str | Path,
                     fps: float | None = None, run_self_check: bool = True) -> list[Path]:
    """Convert every ``ep_*.npz`` under dump_root into aligned-LeRobot tasks.

    Episodes are grouped into one task dir per (env, dataset). The npz must carry
    ext_K/ext_E (and optionally wrist_K/wrist_E) or the resulting task will be
    skipped by build_camera_scale (no calibration). Returns the info.json paths.
    """
    dump_root, out_root = Path(dump_root), Path(out_root)
    groups: dict[tuple[str, str], list[Path]] = {}
    for p in sorted(dump_root.rglob("ep_*.npz")):
        with np.load(p, allow_pickle=False) as z:
            meta = json.loads(bytes(z["meta"].tolist()).decode("utf-8")) if "meta" in z.files else {}
        key = (meta.get("env", "sim"), meta.get("dataset", p.parent.name))
        groups.setdefault(key, []).append(p)

    infos: list[Path] = []
    for (env, dataset), paths in groups.items():
        task_name = f"{env}__{dataset}".replace("/", "_")
        with np.load(paths[0], allow_pickle=False) as z0:
            m0 = json.loads(bytes(z0["meta"].tolist()).decode("utf-8")) if "meta" in z0.files else {}
        ep_fps = fps if fps is not None else float(m0.get("fps") or 10.0)
        writer = AlignedTaskWriter(out_root / task_name, fps=ep_fps, robot_type=env, n_arms=1)

        for p in paths:
            with np.load(p, allow_pickle=False) as z:
                d = _load_npz_episode(z)
            cart = _ee_to_cartesian6(d["ee_pos"], d["ee_rot"]).astype(np.float32)
            grip = d.get("grip")
            grip = None if grip is None else np.asarray(grip, np.float32).reshape(-1, 1)
            cams: dict[str, dict] = {}
            if "ext" in d:
                cams[EXTERIOR_NAME] = {"frames": d["ext"]}
                if "ext_K" in d:
                    cams[EXTERIOR_NAME]["K"] = d["ext_K"]
                if "ext_E" in d:
                    cams[EXTERIOR_NAME]["E"] = d["ext_E"]
            if "wrist" in d:
                cams[WRIST_NAMES[0]] = {"frames": d["wrist"]}
                if "wrist_K" in d:
                    cams[WRIST_NAMES[0]]["K"] = d["wrist_K"]
                if "wrist_E" in d:
                    cams[WRIST_NAMES[0]]["E"] = d["wrist_E"]
            writer.add_episode(cart, grip, cams)

        info = writer.write_info()
        infos.append(info)
        msg = f"[sim2aligned] {task_name}: {writer.n_eps} eps, {writer.n_frames} frames -> {writer.dir}"
        if run_self_check:
            chk = self_check_px_per_m(writer.dir)
            msg += f"  | px_per_m self-check: {chk}"
        print(msg)
    return infos


def main():
    ap = argparse.ArgumentParser(description="sim npz dumps -> aligned LeRobot v2.1")
    ap.add_argument("--dump-root", required=True, help="root holding ep_*.npz from the sim dumpers")
    ap.add_argument("--out-root", required=True, help="output dataset root to add to training --root")
    ap.add_argument("--fps", type=float, default=None, help="override fps (else taken from npz meta)")
    ap.add_argument("--no-self-check", action="store_true")
    args = ap.parse_args()
    convert_from_npz(args.dump_root, args.out_root, fps=args.fps,
                     run_self_check=not args.no_self_check)


if __name__ == "__main__":
    main()
