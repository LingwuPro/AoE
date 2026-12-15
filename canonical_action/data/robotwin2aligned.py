"""RoboTwin LeRobot -> aligned LeRobot (FK joints->EE + static head_camera K/E).

RoboTwin's training parquet stores only 14-d JOINT state (no cartesian EE, no K/E).
We reconstruct the per-frame dual-arm EE world pose by FK on the aloha-agilex URDF,
and build the fixed head_camera OpenCV K/E from task_config. The head camera is
static in BOTH Clean and Randomized (random_head_camera_dis=0), so one K/E serves
every episode and no re-simulation is needed.

Cross-env constraint: FK needs the `robotwin` conda env (SAPIEN 3.x) which lacks
pyarrow; parquet IO needs `canonical_vla`. So this runs in 3 stages over a cache dir:

  stage A  (canonical_vla):  read every episode's observation.state -> states.npz
  stage B  (robotwin):       FK each frame -> per-episode EE world pose (eeposes.npz)
  stage C  (canonical_vla):  write aligned parquet (cartesian 12-d + K/E cols) +
                             symlink cam_high mp4 as cam_high_rgb; write info.json

cartesian_position layout = [Lx,Ly,Lz, Le0,Le1,Le2 | Rx,Ry,Rz, Re0,Re1,Re2] (euler-xyz,
matching lerobot_data._decode_arm per 6-d arm); gripper_position = [Lg, Rg].

Usage:
  # A
  CV=.../conda_env/canonical_vla/bin/python
  $CV -m canonical_action.data.robotwin2aligned --stage A --split Clean --cache <C>
  # B
  RT=.../conda_env/robotwin/bin/python
  PYTHONPATH=$MAE $RT -m canonical_action.data.robotwin2aligned --stage B --split Clean --cache <C>
  # C
  $CV -m canonical_action.data.robotwin2aligned --stage C --split Clean --cache <C> \
      --out canonical_action/out/sim2aligned/datasets_robotwin
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path

import numpy as np

ROBOTWIN_ROOT = os.environ.get("ROBOTWIN_PATH", "RoboTwin")
DATA_ROOT = os.environ.get("ROBOTWIN_DATA", "data/RoboTwin")

CART_KEY = "observation.state.cartesian_position"
GRIP_KEY = "observation.state.gripper_position"
# executable head (RoboTwin OFT): 14-d absolute joint qpos state + action target.
# source columns: observation.state (14) and action (14), layout [L_j1..6, L_grip, R_j1..6, R_grip].
QPOS_STATE_KEY = "observation.state.qpos"
QPOS_ACTION_KEY = "action.qpos"
EXT_NAME = "cam_high_rgb"
IMG_PREFIX = "observation.images."
SRC_EXT_KEY = "observation.images.cam_high"
# wrist views for the executable head (3-view input, view order [head, left, right]).
WRIST_SRC = {"cam_left_wrist_rgb": "observation.images.cam_left_wrist",
             "cam_right_wrist_rgb": "observation.images.cam_right_wrist"}
LEFT_JOINTS = [f"fl_joint{i}" for i in range(1, 7)]
RIGHT_JOINTS = [f"fr_joint{i}" for i in range(1, 7)]
GLOBAL_TRANS = np.diag([1.0, -1.0, -1.0])
from scipy.spatial.transform import Rotation as _Rot   # only used in stage C


def _tasks(split: str, only=None):
    base = Path(DATA_ROOT) / split
    out = []
    for d in sorted(base.iterdir()):
        if (d / "meta" / "info.json").exists():
            if only and d.name not in only:
                continue
            out.append(d.name)
    return out


def _eps(task_dir: Path):
    return sorted(glob.glob(str(task_dir / "data" / "chunk-*" / "episode_*.parquet")))


def _ep_id(p): return int(os.path.basename(p).split("_")[-1].split(".")[0])


# --------------------------------------------------------------------------- #
def stage_A(split, cache, only, max_eps):
    """canonical_vla: dump each episode's 14-d state to cache/<task>/ep_XXXXXX.npy."""
    import pandas as pd
    for task in _tasks(split, only):
        td = Path(DATA_ROOT) / split / task
        outdir = Path(cache) / split / task
        outdir.mkdir(parents=True, exist_ok=True)
        pqs = _eps(td)
        if max_eps:
            pqs = pqs[:max_eps]
        for pq in pqs:
            ep = _ep_id(pq)
            st = np.stack(pd.read_parquet(pq, columns=["observation.state"])
                          ["observation.state"].values).astype(np.float64)
            np.save(outdir / f"ep_{ep:06d}_state.npy", st)
        print(f"[A] {split}/{task}: {len(pqs)} episodes", flush=True)


# --------------------------------------------------------------------------- #
def _make_fk():
    import sapien
    import yaml
    cfg = yaml.safe_load((Path(ROBOTWIN_ROOT) /
                          "assets/embodiments/aloha-agilex/config.yml").read_text())
    urdf = str(Path(ROBOTWIN_ROOT) /
               "assets/embodiments/aloha-agilex/urdf/arx5_description_isaac.urdf")
    rp = cfg["robot_pose"][0]
    scene = sapien.Scene()
    loader = scene.create_urdf_loader(); loader.fix_root_link = True
    art = loader.load(urdf)
    art.set_root_pose(sapien.Pose(rp[:3], rp[3:]))
    jidx = {j.get_name(): i for i, j in enumerate(art.get_active_joints())}
    links = {l.get_name(): l for l in art.get_links()}
    ee = {"left": links["fl_link6"], "right": links["fr_link6"]}

    def fk(state14):
        q = art.get_qpos().copy()
        for jn, v in zip(LEFT_JOINTS, state14[0:6]):
            q[jidx[jn]] = v
        for jn, v in zip(RIGHT_JOINTS, state14[7:13]):
            q[jidx[jn]] = v
        art.set_qpos(q)
        res = {}
        for side in ("left", "right"):
            p = ee[side].get_pose()
            R = p.to_transformation_matrix()[:3, :3] @ GLOBAL_TRANS
            res[side] = (np.asarray(p.p, dtype=np.float64), R)
        return res
    # keep the scene/articulation alive for the closure's lifetime (SAPIEN frees
    # articulation properties once the scene is GC'd -> get_qpos would raise).
    fk._scene = scene
    fk._art = art
    return fk


def stage_B(split, cache, only, max_eps):
    """robotwin: FK every frame -> cache/<task>/ep_XXXXXX_ee.npz (posL,RL,posR,RR)."""
    fk = _make_fk()
    for task in _tasks(split, only):
        outdir = Path(cache) / split / task
        states = sorted(glob.glob(str(outdir / "ep_*_state.npy")))
        if max_eps:
            states = states[:max_eps]
        for sp in states:
            ep = int(os.path.basename(sp).split("_")[1])
            st = np.load(sp)
            T = len(st)
            posL = np.empty((T, 3)); RL = np.empty((T, 3, 3))
            posR = np.empty((T, 3)); RR = np.empty((T, 3, 3))
            for t in range(T):
                r = fk(st[t])
                posL[t], RL[t] = r["left"]
                posR[t], RR[t] = r["right"]
            np.savez(outdir / f"ep_{ep:06d}_ee.npz", posL=posL, RL=RL, posR=posR, RR=RR,
                     gripL=st[:, 6], gripR=st[:, 13])
        print(f"[B] {split}/{task}: FK {len(states)} episodes", flush=True)


# --------------------------------------------------------------------------- #
def _head_KE(video_hw):
    import yaml
    cfg = yaml.safe_load((Path(ROBOTWIN_ROOT) /
                          "assets/embodiments/aloha-agilex/config.yml").read_text())
    cam = next(c for c in cfg["static_camera_list"] if c["name"] == "head_camera")
    types = yaml.safe_load((Path(ROBOTWIN_ROOT) / "task_config/_camera_config.yml").read_text())
    cam = {**cam, **types[cam["type"]]}
    fovy = np.deg2rad(cam["fovy"]); nH, nW = cam["h"], cam["w"]
    f = 0.5 * nH / np.tan(0.5 * fovy)
    K = np.array([[f, 0, nW / 2.0], [0, f, nH / 2.0], [0, 0, 1.0]], dtype=np.float64)
    vH, vW = video_hw
    K[0, :] *= vW / nW; K[1, :] *= vH / nH
    pos = np.asarray(cam["position"], float)
    fwd = np.asarray(cam["forward"], float); fwd /= np.linalg.norm(fwd)
    left = np.asarray(cam["left"], float); left /= np.linalg.norm(left)
    up = np.cross(fwd, left)
    c2w = np.eye(4); c2w[:3, :3] = np.stack([-left, -up, fwd], axis=1); c2w[:3, 3] = pos
    E = np.linalg.inv(c2w)
    return K.astype(np.float32), E.astype(np.float32)


def stage_C(split, cache, only, max_eps, out, fps=15):
    """canonical_vla: write aligned dataset (12-d cartesian + K/E) + symlink videos."""
    import pandas as pd
    import av
    for task in _tasks(split, only):
        td = Path(DATA_ROOT) / split / task
        cdir = Path(cache) / split / task
        ee_files = sorted(glob.glob(str(cdir / "ep_*_ee.npz")))
        if max_eps:
            ee_files = ee_files[:max_eps]
        if not ee_files:
            print(f"[C] {split}/{task}: no FK cache, skip"); continue
        outdir = Path(out) / f"{split}__{task}"
        # real per-episode instructions for THIS task dir: {task_index -> phrasing}.
        src_tasks: dict[int, str] = {}
        stp = td / "meta" / "tasks.jsonl"
        if stp.exists():
            for line in stp.read_text().splitlines():
                line = line.strip()
                if line:
                    rec = json.loads(line)
                    src_tasks[int(rec["task_index"])] = rec["task"]
        if not src_tasks:
            print(f"[C] {split}/{task}: WARN no source tasks.jsonl -> fallback name")
            src_tasks = {0: f"{split}/{task}"}
        # probe video resolution from the first available episode
        vH = vW = None
        n_eps = n_frames = 0
        K = E = None
        for ef in ee_files:
            ep = int(os.path.basename(ef).split("_")[1])
            src_vids = glob.glob(str(td / "videos" / "chunk-*" / SRC_EXT_KEY / f"episode_{ep:06d}.mp4"))
            if not src_vids:
                continue
            if vH is None:
                c = av.open(src_vids[0]); vs = c.streams.video[0]; vH, vW = vs.height, vs.width; c.close()
                K, E = _head_KE((vH, vW))
                Kf, Ef = K.reshape(9), E.reshape(16)
            d = np.load(ef)
            posL, RL, posR, RR = d["posL"], d["RL"], d["posR"], d["RR"]
            gripL, gripR = d["gripL"], d["gripR"]
            T = len(posL)
            # per-episode task_index + raw 14-d qpos state/action for the executable head,
            # read from the SAME source parquet (constant task_index within an episode).
            src_pqs = glob.glob(str(td / "data" / "chunk-*" / f"episode_{ep:06d}.parquet"))
            ti = 0
            qpos_state = qpos_action = None
            if src_pqs:
                sdf = pd.read_parquet(src_pqs[0], columns=["task_index", "observation.state", "action"])
                tcol = sdf["task_index"].to_numpy()
                if len(tcol):
                    ti = int(tcol[0])
                qpos_state = np.stack(sdf["observation.state"].values).astype(np.float32)   # (Ts,14)
                qpos_action = np.stack(sdf["action"].values).astype(np.float32)              # (Ts,14)
                # guard length mismatch vs FK cart (align to T on the shorter of the two)
                Tq = min(T, len(qpos_state), len(qpos_action))
                if Tq != T:
                    print(f"[C] {split}/{task} ep{ep}: qpos len {len(qpos_state)} vs cart {T} -> clip {Tq}")
            eulL = _Rot.from_matrix(RL).as_euler("xyz")
            eulR = _Rot.from_matrix(RR).as_euler("xyz")
            cart = np.concatenate([posL, eulL, posR, eulR], axis=1).astype(np.float32)  # (T,12)
            grip = np.stack([gripL, gripR], axis=1).astype(np.float32)                   # (T,2)
            cols = {
                CART_KEY: [cart[t] for t in range(T)],
                GRIP_KEY: [grip[t] for t in range(T)],
                f"camera_intrinsics.{EXT_NAME}": [Kf for _ in range(T)],
                f"camera_extrinsics.{EXT_NAME}": [Ef for _ in range(T)],
                "timestamp": (np.arange(T, dtype=np.float32) / fps).tolist(),
                "frame_index": list(range(T)), "episode_index": [ep] * T,
                "index": [n_frames + t for t in range(T)], "task_index": [ti] * T,
            }
            # executable-head columns (14-d abs qpos). If the source lacked them, fall back to
            # zeros so the parquet stays rectangular (those episodes just won't train the qpos head).
            if qpos_state is not None:
                cols[QPOS_STATE_KEY] = [qpos_state[min(t, len(qpos_state) - 1)] for t in range(T)]
                cols[QPOS_ACTION_KEY] = [qpos_action[min(t, len(qpos_action) - 1)] for t in range(T)]
            else:
                z14 = np.zeros(14, np.float32)
                cols[QPOS_STATE_KEY] = [z14 for _ in range(T)]
                cols[QPOS_ACTION_KEY] = [z14 for _ in range(T)]
            opq = outdir / "data" / "chunk-000" / f"episode_{ep:06d}.parquet"
            opq.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(cols).to_parquet(opq, index=False)
            # symlink the head video + the two wrist videos (3-view executable head input).
            link = outdir / "videos" / "chunk-000" / f"{IMG_PREFIX}{EXT_NAME}" / f"episode_{ep:06d}.mp4"
            link.parent.mkdir(parents=True, exist_ok=True)
            if link.exists() or link.is_symlink():
                link.unlink()
            os.symlink(os.path.abspath(src_vids[0]), link)
            for dst_key, src_key in WRIST_SRC.items():
                wsrc = glob.glob(str(td / "videos" / "chunk-*" / src_key / f"episode_{ep:06d}.mp4"))
                if not wsrc:
                    continue
                wlink = outdir / "videos" / "chunk-000" / f"{IMG_PREFIX}{dst_key}" / f"episode_{ep:06d}.mp4"
                wlink.parent.mkdir(parents=True, exist_ok=True)
                if wlink.exists() or wlink.is_symlink():
                    wlink.unlink()
                os.symlink(os.path.abspath(wsrc[0]), wlink)
            n_eps += 1; n_frames += T
        if n_eps == 0:
            print(f"[C] {split}/{task}: no videos, skip"); continue
        feats = {
            CART_KEY: {"dtype": "float32", "shape": [12], "names": None},
            GRIP_KEY: {"dtype": "float32", "shape": [2], "names": None},
            QPOS_STATE_KEY: {"dtype": "float32", "shape": [14], "names": None},
            QPOS_ACTION_KEY: {"dtype": "float32", "shape": [14], "names": None},
            f"{IMG_PREFIX}{EXT_NAME}": {"dtype": "video", "shape": [vH, vW, 3],
                "names": ["height", "width", "rgb"],
                "info": {"video.fps": float(fps), "video.codec": "h264", "video.height": vH,
                         "video.width": vW, "video.channels": 3, "video.pix_fmt": "yuv420p",
                         "video.is_depth_map": False, "has_audio": False}},
            f"camera_intrinsics.{EXT_NAME}": {"dtype": "float32", "shape": [9], "names": None},
            f"camera_extrinsics.{EXT_NAME}": {"dtype": "float32", "shape": [16], "names": None},
        }
        # wrist views (executable head): declared as video features (no calib needed).
        for dst_key in WRIST_SRC:
            feats[f"{IMG_PREFIX}{dst_key}"] = {"dtype": "video", "shape": [vH, vW, 3],
                "names": ["height", "width", "rgb"],
                "info": {"video.fps": float(fps), "video.codec": "h264", "video.height": vH,
                         "video.width": vW, "video.channels": 3, "video.pix_fmt": "yuv420p",
                         "video.is_depth_map": False, "has_audio": False}}
        info = {"codebase_version": "v2.1", "robot_type": "aloha",
                "total_episodes": n_eps, "total_frames": n_frames, "total_tasks": len(src_tasks),
                "total_videos": n_eps, "total_chunks": 1, "chunks_size": 1000,
                "fps": int(round(fps)), "splits": {"train": f"0:{n_eps}"},
                "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
                "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
                "features": feats, "camera_mapping": {"exterior": f"{IMG_PREFIX}{EXT_NAME}"}}
        (outdir / "meta").mkdir(parents=True, exist_ok=True)
        (outdir / "meta" / "info.json").write_text(json.dumps(info, indent=1, ensure_ascii=False))
        with (outdir / "meta" / "tasks.jsonl").open("w") as f:
            for ti_ in sorted(src_tasks):
                f.write(json.dumps({"task_index": ti_, "task": src_tasks[ti_]}, ensure_ascii=False) + "\n")
        print(f"[C] {split}/{task}: {n_eps} eps, {n_frames} frames -> {outdir}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["A", "B", "C"])
    ap.add_argument("--split", default="Clean")
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", default="canonical_action/out/sim2aligned/datasets_robotwin")
    ap.add_argument("--tasks", nargs="*", default=None)
    ap.add_argument("--max-episodes", type=int, default=None)
    args = ap.parse_args()
    only = set(args.tasks) if args.tasks else None
    if args.stage == "A":
        stage_A(args.split, args.cache, only, args.max_episodes)
    elif args.stage == "B":
        stage_B(args.split, args.cache, only, args.max_episodes)
    else:
        stage_C(args.split, args.cache, only, args.max_episodes, args.out)


if __name__ == "__main__":
    main()
