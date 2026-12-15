"""Stage 2 of DreamGen cross-task eval: label a *dream* video with per-frame
absolute EE-pose targets using the canonical-action model as an inverse-dynamics
model (run in the canonical_vla env).

Unlike eval_sim/gen_model_actions.gen_targets_from_bundle, a dream video has NO
ground-truth poses -- only the video world model's imagined frames. All we know
for real is the scene's fixed camera (K, world->cam E) and the robot's true EE
pose at frame 0 (from the LIBERO reset). So targets are reconstructed GT-pose-free:

    proprio  : zeros (the model's images-only path; trained with state_dropout)
    uv       : model's ABSOLUTE normalized gripper pixel per frame (absuv design),
               cross-calibrated by averaging the two predictions of each shared frame
    depth    : z0 = project(anchor_pos); integrate model dz along the stride grid
    rotation : chain model dR from the anchor R0 (R_{k+1} = dR_k @ R_k)
    xyz      : pixel_depth_to_base(u, v, z, K, E)   (exact pinhole back-projection)

Emitted npz per dream (consumed by rollout_libero.py --mode closedloop --targets):
    tgt_pos (N,3)  tgt_rot (N,3,3)  grip (N,)  frames (N,)

The N targets are waypoints on the stride grid; run closed-loop with --sub ~= stride.

Neural-trajectory input npz schema (see neural_traj.py / make_neural_traj.py):
    frames (T,H,W,3) u8 | K (3,3) | E (4,4) world->cam | anchor_pos (3,)
    anchor_rot (3,3) | resolution int | [instruction str] [tag str]

Usage:
    python -m canonical_action.dreamgen.gen_dream_targets \
        --ckpt <run>/dino_groot_vla.pt \
        --traj-dir <dir of neural-traj npz> --arm left \
        --out <dir> --stride 5 --depth-src model
"""
from __future__ import annotations

import argparse
import glob
import os
from pathlib import Path

import numpy as np
import torch

from ..core import geometry as geo
from ..data.viz_pred_vs_gt_gif import load_model, _predict_deltas, _longest_run
from .make_neural_traj import _read_mp4, calibration_hw
from ..eval_sim.gen_model_actions import _resize_u8


def _model_uv_in_frame(u: float, v: float, W: float, H: float, margin: float = 0.0) -> bool:
    return (-margin) <= u < (W + margin) and (-margin) <= v < (H + margin)


def label_one(model, meta, device, traj_path, out_dir, stride, arm_slice,
              depth_src="model", rot_src="model", grip_src="model",
              grip_thresh=0.02, grip_close=1.0, grid_step=None, name=None):
    # Input is a trajectory path or mapping; output is one target trajectory file.
    if name is None:
        name = os.path.splitext(os.path.basename(traj_path))[0]
        z = np.load(traj_path, allow_pickle=True)
    else:
        z = traj_path
    frames = z["frames"]                                   # (T,H,W,3) u8
    K = z["K"].astype(np.float64); E = z["E"].astype(np.float64)
    anchor_pos = z["anchor_pos"].astype(np.float64).reshape(3)
    anchor_rot = z["anchor_rot"].astype(np.float64).reshape(3, 3)
    T = len(frames)
    # Normalized UV is independent of a full-frame resize. Denormalize on
    # the resolution for which K was calibrated, even for a resized MP4.
    H, W = map(int, z.get("calibration_hw", frames.shape[1:3]))
    up = float(meta["unit_px"]); zsc = float(meta.get("z_scale_coef", 1.0))
    imsz = int(meta["img_size"])

    anchor_grip = float(z["anchor_grip"]) if "anchor_grip" in z else -1.0
    # per-frame GT gripper (validation only; a real dream has none -> grip_src=model)
    gt_grip = z["gt_grip"].astype(np.float64) if "gt_grip" in z else None
    if grip_src == "gt" and gt_grip is None:
        print(f"[warn] {name}: grip-src=gt but no gt_grip in traj -> falling back to model")
        grip_src = "model"

    # Sliding anchors preserve the trained temporal stride while producing dense targets.
    step = stride if grid_step is None else grid_step
    anchors = list(range(0, T - stride, step))
    if len(anchors) < 2:
        print(f"[skip] {name}: dream too short (T={T}, stride={stride})"); return None
    run = anchors                                          # every grid anchor is used
    pairs = [(a, a + stride) for a in run]
    fids = sorted(set(run) | {a + stride for a in run})
    fr = {f: _resize_u8(np.ascontiguousarray(frames[f]), imsz) for f in fids}

    # proprio = zeros: the model's images-only path (deploy / cross-embodiment case).
    state_np = np.zeros((len(pairs), 9), np.float32)
    raw = _predict_deltas(model, device, fr, fr, pairs, state_np,
                          ncol=geo.ACTION_DIM_ABSUV, dual=True, arm_slot=arm_slice)  # (M,12)

    # per-frame absolute uv = mean of the two predictions naming that frame; model dz
    # and dR keyed by pair; model grip keyed by the frame each pair ENDS on (=g_end).
    uv_preds = {f: [] for f in fids}
    dz_pred = {}; dr6_pred = {}; grip_end = {}
    for k, (a, b) in enumerate(pairs):
        a10 = geo.absuv_to_camera_delta(raw[k], H, W, up)  # [du,dv,dz,rot6d(6),grip]
        uv_preds[a].append(geo._denorm_uv(raw[k, 0], raw[k, 1], W, H))
        uv_preds[b].append(geo._denorm_uv(raw[k, 2], raw[k, 3], W, H))
        dz_pred[(a, b)] = float(a10[2])
        dr6_pred[(a, b)] = a10[3:9]
        grip_end[b] = float(a10[9])

    # depth: anchor z0 = project(true frame-0 EE), then integrate model dz per stride.
    z0 = float(geo.project_point(K, E, anchor_pos)[1])
    zmod = {f: z0 for f in fids[:stride]}
    for a, b in pairs:
        za = zmod.get(a, z0)
        if depth_src == "model":
            zmod[b] = geo.recover_depth(za, dz_pred[(a, b)], K, up, zsc)
        else:
            zmod[b] = za                                   # 'flat' depth ablation

    # rotation: chain model dR from the true anchor R0 along the grid.
    Rchain = {f: anchor_rot for f in fids[:stride]}
    for a, b in pairs:
        if rot_src == "model":
            dR = geo.rot6d_decode(dr6_pred[(a, b)])
            Rchain[b] = dR @ Rchain.get(a, anchor_rot)
        else:
            Rchain[b] = anchor_rot

    grid = fids
    tgt_pos = np.zeros((len(grid), 3)); tgt_rot = np.zeros((len(grid), 3, 3))
    grip = np.zeros(len(grid))
    grip_width = np.full(len(grid), np.nan)
    n_oof = 0
    for i, f in enumerate(grid):
        if uv_preds.get(f):
            u, v = np.mean(uv_preds[f], axis=0)
        else:
            u, v = geo._denorm_uv(0.0, 0.0, W, H)          # center fallback (shouldn't hit)
        if not _model_uv_in_frame(u, v, W, H, margin=8):
            n_oof += 1
        tgt_pos[i] = geo.pixel_depth_to_base(u, v, zmod[f], K, E)
        tgt_rot[i] = Rchain[f]
        if grip_src == "gt":
            g = float(gt_grip[min(f, len(gt_grip) - 1)])   # already +1/-1
            grip[i] = grip_close if g > 0 else -grip_close
        elif grip_src == "open":
            grip[i] = -grip_close
        else:
            g = grip_end.get(f, anchor_grip)
            grip_width[i] = g
            grip[i] = grip_close if g < grip_thresh else -grip_close

    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / f"{name}.npz", tgt_pos=tgt_pos, tgt_rot=tgt_rot, grip=grip,
             grip_width=grip_width, frames=np.asarray(grid), depth_src=depth_src,
             rot_src=rot_src)
    dpos_mm = np.median(np.linalg.norm(np.diff(tgt_pos, axis=0), axis=1)) * 1000
    print(f"[ok] {name}: waypoints={len(grid)} T={T} stride={stride} grid_step={step} arm{arm_slice} "
          f"z0={z0:.3f}m step||dp||med={dpos_mm:.1f}mm oof={n_oof} -> {name}.npz")
    return len(grid)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--traj-dir", help="dir of neural-trajectory npz")
    src.add_argument("--mp4-dir", help="dir of Cosmos dream mp4 files")
    ap.add_argument("--init-dir", default="",
                    help="base init sidecars for --mp4-dir; seed suffixes are removed")
    ap.add_argument("--arm", default="left", choices=["left", "right"])
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--grid-step", type=int, default=0,
                    help="anchor spacing; 0 uses --stride, 1 predicts every frame with "
                         "the trained temporal stride")
    ap.add_argument("--depth-src", default="model", choices=["model", "flat"])
    ap.add_argument("--rot-src", default="model", choices=["model", "gt"])
    ap.add_argument("--grip-src", default="model", choices=["model", "gt", "open"],
                    help="gt = per-frame GT gripper from the traj (validation only; a "
                         "real dream has no GT grip -> use model)")
    ap.add_argument("--grip-thresh", type=float, default=0.02,
                    help="physical gripper-width threshold; width below it means closed")
    ap.add_argument("--grip-close", type=float, default=1.0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", action="store_true", help="skip existing target files")
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--shard-index", type=int, default=0)
    args = ap.parse_args()

    if args.mp4_dir and not args.init_dir:
        ap.error("--init-dir is required with --mp4-dir")
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        ap.error("--shard-index must be in [0, --num-shards)")
    if args.stride <= 0:
        ap.error("--stride must be positive")
    if args.grid_step < 0:
        ap.error("--grid-step must be non-negative")
    grid_step = None if args.grid_step == 0 else args.grid_step

    device = torch.device(args.device)
    model, meta = load_model(args.ckpt, device)
    print(f"[model] step={meta['step']} action_space={meta['action_space']} "
          f"unit_px={meta['unit_px']} img_size={meta['img_size']}")
    arm_slice = 1 if args.arm == "right" else 0

    if args.traj_dir:
        inputs = [(os.path.splitext(os.path.basename(tp))[0], tp)
                  for tp in sorted(glob.glob(os.path.join(args.traj_dir, "*.npz")))]
    else:
        inputs = [(os.path.splitext(os.path.basename(mp4))[0], mp4)
                  for mp4 in sorted(glob.glob(os.path.join(args.mp4_dir, "*.mp4")))]
    inputs = inputs[args.shard_index::args.num_shards]
    print(f"[input] shard={args.shard_index}/{args.num_shards} count={len(inputs)}")

    n_ok = 0
    n_skip = 0
    for name, source in inputs:
        if args.resume and os.path.exists(os.path.join(args.out, f"{name}.npz")):
            n_skip += 1
            continue
        try:
            if args.mp4_dir:
                base_name = name.rsplit("__s", 1)[0]
                init_path = os.path.join(args.init_dir, f"{base_name}.npz")
                init = np.load(init_path, allow_pickle=True)
                frames = _read_mp4(source)
                traj = {
                    "frames": frames,
                    "K": init["K"],
                    "calibration_hw": calibration_hw(init, frames),
                    "E": init["E"],
                    "anchor_pos": init["anchor_pos"],
                    "anchor_rot": init["anchor_rot"],
                    "anchor_grip": init["anchor_grip"] if "anchor_grip" in init else -1.0,
                }
                r = label_one(model, meta, device, traj, args.out, args.stride, arm_slice,
                              depth_src=args.depth_src, rot_src=args.rot_src,
                              grip_src=args.grip_src, grip_thresh=args.grip_thresh,
                              grip_close=args.grip_close, grid_step=grid_step, name=name)
            else:
                r = label_one(model, meta, device, source, args.out, args.stride, arm_slice,
                          depth_src=args.depth_src, rot_src=args.rot_src,
                          grip_src=args.grip_src, grip_thresh=args.grip_thresh,
                          grip_close=args.grip_close, grid_step=grid_step)
            n_ok += int(r is not None)
        except Exception as ex:
            import traceback; traceback.print_exc()
            print(f"[err] {os.path.basename(source)}: {ex}")
    if not inputs or n_ok + n_skip < len(inputs):
        raise SystemExit(f"Labelled {n_ok}, resumed {n_skip} of {len(inputs)} inputs")
    print(f"[done] labelled {n_ok} dream(s), skipped {n_skip} existing -> {args.out}")


if __name__ == "__main__":
    main()
