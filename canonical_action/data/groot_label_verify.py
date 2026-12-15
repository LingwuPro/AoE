"""GR00T (robocasa GR1) ego_view labeling verifier -- 2 stages, two conda envs.

The GR00T LeRobot dataset stores ONLY a 256x256 ego_view video + a 44-d joint
state (modality.json: left_arm[0:7], right_arm[22:29], waist[41:44]; neck/legs=0).
No camera params, no cartesian EE. The ego camera is HEAD-mounted (head not actuated
for GR1ArmsAndWaist), so its pose relative to the torso is fixed and the EE-in-camera
geometry depends ONLY on the arm joints. Therefore we can recover a correct per-frame
projection -- independent of the (unreproducible) scene/base placement -- by:

  1. driving the sim robot to the dataset frame's arm(+waist) joints,
  2. reading robosuite's egoview K/E (world->cam) and the realized eef world pos,
  3. projecting eef -> native 1280x800 px, then applying the dataset's process_img
     map (pad H 800->1280 then resize to 256): u256=u*256/1280, v256=(v+240)*256/1280.

Because E@p cancels the shared torso/base transform, the projected pixel only
depends on the arm joints, so the dot lands on the gripper in the dataset frame
even though our scene differs.

Stage A (canonical_vla, has pyarrow+av): dump state.npy + a few decoded ego frames.
Stage B (robocasa env):                  drive joints, project, overlay, save strip.

Run:
  CV=.../conda_env/canonical_vla/bin/python
  RC=.../conda_env/robocasa/bin/python
  $CV -m canonical_action.data.groot_label_verify --stage A --task PnPCanToDrawerClose \
      --episode 0 --cache canonical_action/out/_tmp_groot_verify
  PYTHONPATH=$MAE:<robocasa src> $RC -m canonical_action.data.groot_label_verify --stage B \
      --task PnPCanToDrawerClose --episode 0 --cache canonical_action/out/_tmp_groot_verify \
      --out canonical_action/out/viz_groot_check/label_verify.png
"""
from __future__ import annotations

import argparse
import glob
import os
from pathlib import Path

import numpy as np

DATA_ROOT = os.environ.get("GROOT_DATA", "data/GR00T")
TASK_SUFFIX = "_GR1ArmsAndWaistFourierHands_1000"
ENV_SUFFIX = "_GR1ArmsAndWaistFourierHands_Env"
NATIVE_W, NATIVE_H = 1280, 800
RES = 256
EGO = "egoview"

# modality.json layout
L_ARM = slice(0, 7)
R_ARM = slice(22, 29)
WAIST = slice(41, 44)


def native_to_256(uv):
    """process_img: pad H 800->1280 (dim=max=W) then resize to 256x256."""
    u, v = uv[..., 0], uv[..., 1]
    s = RES / float(NATIVE_W)              # 256/1280
    yoff = (NATIVE_W - NATIVE_H) / 2.0     # 240
    return np.stack([u * s, (v + yoff) * s], axis=-1)


def _task_dir(task):
    return Path(DATA_ROOT) / f"gr1_unified.{task}{TASK_SUFFIX}"


# --------------------------------------------------------------------------- #
def stage_A(task, episode, cache, n_frames):
    import pandas as pd
    import av
    td = _task_dir(task)
    pq = sorted(glob.glob(str(td / "data" / "chunk-*" / f"episode_{episode:06d}.parquet")))[0]
    df = pd.read_parquet(pq, columns=["observation.state"])
    st = np.stack(df["observation.state"].values).astype(np.float64)
    T = len(st)
    idxs = list(range(0, T, max(1, T // n_frames)))[:n_frames]
    vid = sorted(glob.glob(str(td / "videos" / "chunk-*" /
                 "observation.images.ego_view" / f"episode_{episode:06d}.mp4")))[0]
    frames = {}
    c = av.open(vid)
    want = set(idxs)
    for i, f in enumerate(c.decode(video=0)):
        if i in want:
            frames[i] = f.to_ndarray(format="rgb24")
        if i > max(idxs):
            break
    c.close()
    od = Path(cache); od.mkdir(parents=True, exist_ok=True)
    np.save(od / f"{task}_ep{episode}_state.npy", st)
    np.save(od / f"{task}_ep{episode}_idxs.npy", np.asarray(idxs))
    np.savez(od / f"{task}_ep{episode}_frames.npz",
             **{str(i): frames[i] for i in idxs if i in frames})
    print(f"[A] {task} ep{episode}: T={T} dumped {len(frames)} frames idxs={idxs}", flush=True)


# --------------------------------------------------------------------------- #
def stage_B(task, episode, cache, out, self_render, vflip):
    import cv2
    import gymnasium as gym
    import robocasa  # noqa
    import robosuite  # noqa
    from robocasa.utils.gym_utils import GrootRoboCasaEnv as G  # noqa
    from robosuite.utils.camera_utils import (
        get_camera_transform_matrix, project_points_from_world_to_camera)

    od = Path(cache)
    st = np.load(od / f"{task}_ep{episode}_state.npy")
    idxs = list(np.load(od / f"{task}_ep{episode}_idxs.npy"))
    fz = np.load(od / f"{task}_ep{episode}_frames.npz")

    env_name = f"gr1_unified/{task}{ENV_SUFFIX}"
    env = gym.make(env_name, enable_render=True)
    inner = env.unwrapped.env
    env.reset()
    sim = inner.sim
    robot = inner.robots[0]
    jmap = robot._ref_joints_indexes_dict
    print("[B] joint parts:", {k: len(v) for k, v in jmap.items()}, flush=True)

    def set_part(part, vals):
        for k, jid in enumerate(jmap[part][:len(vals)]):
            sim.data.qpos[sim.model.jnt_qposadr[jid]] = vals[k]

    def draw(img, u, v, color, n):
        h, w = img.shape[:2]
        if 0 <= u < w and 0 <= v < h:
            cv2.drawMarker(img, (int(u), int(v)), color, cv2.MARKER_CROSS, n, max(2, n // 7))
        else:
            cv2.circle(img, (int(min(max(u, 0), w - 1)), int(min(max(v, 0), h - 1))), 4, color, 1)

    strip = []
    for fi in idxs:
        s = st[fi]
        set_part("left", s[L_ARM]); set_part("right", s[R_ARM])
        if "torso" in jmap:
            set_part("torso", s[WAIST])
        sim.forward()
        raw = inner._get_observations(force_update=True)
        pL = np.asarray(raw["robot0_left_eef_pos"], float)
        pR = np.asarray(raw["robot0_right_eef_pos"], float)
        ego = np.asarray(raw["egoview_image"])           # native, same source as dataset
        nH, nW = ego.shape[:2]
        Tm = get_camera_transform_matrix(sim, EGO, nH, nW)
        pix = project_points_from_world_to_camera(np.stack([pL, pR]), Tm, nH, nW)  # [[v,u],...]
        (vL, uL), (vR, uR) = pix
        if vflip:
            vL, vR = nH - 1 - vL, nH - 1 - vR

        # native self-overlay (big, to verify the projection lands on the gripper)
        self_nat = np.ascontiguousarray(ego[:, :, ::-1]).copy()
        draw(self_nat, uL, vL, (0, 220, 0), 40); draw(self_nat, uR, vR, (0, 0, 230), 40)

        # map native px -> dataset 256 (process_img: pad H->W then resize)
        def to256(u, v):
            sc = RES / float(nW); yoff = (nW - nH) / 2.0
            return u * sc, (v + yoff) * sc
        uL2, vL2 = to256(uL, vL); uR2, vR2 = to256(uR, vR)
        ds = fz[str(fi)][:, :, ::-1].copy()
        draw(ds, uL2, vL2, (0, 220, 0), 14); draw(ds, uR2, vR2, (0, 0, 230), 14)

        ds_big = cv2.resize(ds, (nH, nH), interpolation=cv2.INTER_NEAREST)
        panel = np.concatenate([self_nat, ds_big], axis=1) if self_render else ds_big
        strip.append(panel)
        print(f"[B] f{fi}: nat=({nW}x{nH}) L=({uL},{vL}) R=({uR},{vR}) 256 L=({uL2:.0f},{vL2:.0f}) "
              f"R=({uR2:.0f},{vR2:.0f})", flush=True)

    os.makedirs(os.path.dirname(out), exist_ok=True)
    cv2.imwrite(out, np.concatenate(strip, axis=0))
    print(f"[B] wrote {out}  (left=native self-render | right=dataset256; L=green R=red, vflip={vflip})",
          flush=True)
    env.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["A", "B"])
    ap.add_argument("--task", default="PnPCanToDrawerClose")
    ap.add_argument("--episode", type=int, default=0)
    ap.add_argument("--cache", default="canonical_action/out/_tmp_groot_verify")
    ap.add_argument("--out", default="canonical_action/out/viz_groot_check/label_verify.png")
    ap.add_argument("--n-frames", type=int, default=6)
    ap.add_argument("--self-render", action="store_true")
    ap.add_argument("--vflip", action="store_true", help="flip projected v (top<->bottom origin)")
    args = ap.parse_args()
    if args.stage == "A":
        stage_A(args.task, args.episode, args.cache, args.n_frames)
    else:
        stage_B(args.task, args.episode, args.cache, args.out, args.self_render, args.vflip)


if __name__ == "__main__":
    main()
