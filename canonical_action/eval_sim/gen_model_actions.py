"""Stage 1 of the sim ROLLOUT eval: turn a demo's images into a base-frame action
sequence using the trained absuv_dual model (run in the canonical_vla env).

For one aligned-dataset episode we mirror viz_pred_vs_gt_gif's exact setup (same
per-episode K/E, in-frame run, dual predict), then invert each predicted absuv
pair into a physical base-frame EE delta the simulator can replay:

    raw12 (us,vs,ue,ve,dz, rot6d(6), grip)               # model, per arm slot
      -> absuv_to_camera_delta            -> (du,dv,dz, rot6d, grip)
      -> camera_delta_to_base_exact(p_a)  -> dp_base (m)  # anchored on GT EE xyz
      -> rot6d_decode                     -> dR
    gripper passes through.

We ALSO record the GT per-pair delta (dp = p_b-p_a, dR = R_b R_a^T, grip_b) so the
conversion can be sanity-checked (||dp|| ratio + direction cosine) BEFORE any sim.

Output npz per episode (consumed by the per-sim Stage 2 replay):
    anchors, model_dp, model_dr6, model_grip, gt_dp, gt_dr6, gt_grip,
    p_anchor, K, E, stride, unit_px, z_scale, ep

Usage:
    python -m canonical_action.eval_sim.gen_model_actions \
        --ckpt <run>/dino_groot_vla.pt \
        --dataset canonical_action/out/sim2aligned/datasets_libero/libero_10 \
        --episodes 0 1 --arm auto --out canonical_action/out/sim_rollout/<tag>
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path

import numpy as np
import torch

from scipy.spatial.transform import Rotation as Rot, Slerp

from ..core import geometry as geo
from ..data import calib_utils as cu
from ..data import lerobot_data as lr
from ..data.lerobot_eval import _state_xyz_idx
from ..data.video_dataset_fast import _pyav_decode_needed
from ..data.viz_pred_vs_gt_gif import (
    load_model, _pick_wrist, _episode_KE, _predict_deltas, _longest_run,
)


def _resize_u8(frame, size):
    import cv2
    return cv2.resize(frame, (size, size), interpolation=cv2.INTER_AREA)


def _decompose_to_env_actions(model_dp, model_dr6, model_grip, stride,
                              pos_lim=0.05, rot_lim=0.5, dp_scale=1.0,
                              grip_thresh=0.5, grip_close=+1.0, grip_cmd=None):
    """Per-stride base-frame (dp, dR, grip) -> per-env-step 7-D LIBERO OSC actions.

    LIBERO OSC_POSE maps action[-1,1] -> +-pos_lim m / +-rot_lim rad (control_delta).
    A stride covers `stride` sim frames, but one env step moves <= pos_lim, so each
    stride's displacement is split into n_sub >= stride sub-steps (more if the model
    asks for a larger move). dp_scale corrects the model's systematic |dp| under-shoot.

    grip_cmd: optional per-pair binary gripper command (+1 close / -1 open) to use
    instead of thresholding the model's (ambiguous, width-valued) gripper output."""
    out = []
    for k in range(len(model_dp)):
        dp = np.asarray(model_dp[k], float) * dp_scale
        rotvec = Rot.from_matrix(geo.rot6d_decode(model_dr6[k])).as_rotvec()
        n_sub = max(int(stride), int(np.ceil(np.max(np.abs(dp)) / pos_lim)),
                    int(np.ceil(np.max(np.abs(rotvec)) / rot_lim)), 1)
        wv = np.clip((dp / n_sub) / pos_lim, -1, 1)
        rd = np.clip((rotvec / n_sub) / rot_lim, -1, 1)
        if grip_cmd is not None:
            g = float(grip_cmd[k])
        else:
            g = grip_close if float(model_grip[k]) > grip_thresh else -grip_close
        for _ in range(n_sub):
            out.append(np.concatenate([wv, rd, [g]]).astype(np.float32))
    return np.stack(out) if out else np.zeros((0, 7), np.float32)


def gen_from_bundle(model, meta, device, bundle_path, out_dir, stride,
                    arm_slice=0, pos_lim=0.05, rot_lim=0.5, dp_scale=1.0,
                    grip_thresh=0.5, grip_close=1.0, gripper_mode="model",
                    depth_mode="model", source="model"):
    """Bundle (rendered demo frames + EE + K/E from the libero env) -> model env actions.

    depth_mode='gt' substitutes the GT camera-axis depth of each pair's end frame for
    the model's (near-signal-less, corr~0.1) monocular dz -- isolates the in-image-plane
    trajectory (which the model predicts well, ~10px) from the unobservable depth axis."""
    name = os.path.splitext(os.path.basename(bundle_path))[0]
    bz = np.load(bundle_path, allow_pickle=True)
    ext = bz["ext"]                                    # (T,res,res,3) u8
    ee_pos = bz["ee_pos"].astype(np.float64)           # (T,3) base xyz
    ee_rot = bz["ee_rot"].astype(np.float64)           # (T,3,3)
    K = bz["K"].astype(np.float64); E = bz["E"].astype(np.float64)
    gt_actions = bz["gt_actions"].astype(np.float64) if "gt_actions" in bz else None
    T = len(ext); H = W = int(bz["resolution"])
    up = float(meta["unit_px"]); zsc = float(meta.get("z_scale_coef", 1.0))
    imsz = int(meta["img_size"])

    uv, z = cu._project_all(K, E, ee_pos)
    in_frame = {t for t in range(T) if z[t] > 1e-6 and 0 <= uv[t, 0] < W and 0 <= uv[t, 1] < H}
    proprio = np.zeros((T, 9), np.float32)
    for t in range(T):
        proprio[t] = np.concatenate([geo.rot6d_encode(ee_rot[t]), ee_pos[t]]).astype(np.float32)

    anchors = list(range(0, T - stride, stride))
    run = _longest_run(in_frame, anchors, stride)
    if len(run) < 3:
        print(f"[skip] {name}: in-frame run too short ({len(run)})"); return None
    frame_ids = sorted(set(run) | {a + stride for a in run})
    frames224 = {fid: _resize_u8(np.ascontiguousarray(ext[fid]), imsz) for fid in frame_ids}
    pairs = [(a, a + stride) for a in run]
    state_np = np.stack([proprio[a] for a, _ in pairs])

    raw = _predict_deltas(model, device, frames224, frames224, pairs, state_np,
                          ncol=geo.ACTION_DIM_ABSUV, dual=True, arm_slot=arm_slice)
    M = len(pairs)
    model_dp = np.zeros((M, 3)); model_dr6 = np.zeros((M, 6)); model_grip = np.zeros(M)
    for k, (a, b) in enumerate(pairs):
        if source == "oracle":
            # upper bound: GT EE displacement through the IDENTICAL solve pipeline,
            # so model-vs-oracle differ ONLY in the 2D-traj+depth source.
            model_dp[k] = ee_pos[b] - ee_pos[a]
            model_dr6[k] = geo.rot6d_encode(ee_rot[b] @ ee_rot[a].T)
            model_grip[k] = 0.0
            continue
        a10 = geo.absuv_to_camera_delta(raw[k], H, W, up)
        if depth_mode == "gt":
            # model lateral pixel (u_e,v_e) + GT end-frame depth -> exact back-projection
            u_s, v_s = geo._denorm_uv(raw[k, 0], raw[k, 1], W, H)   # model start uv (~GT)
            u_e = u_s + a10[0] * up; v_e = v_s + a10[1] * up        # model end uv
            z_e = float(geo.project_point(K, E, ee_pos[b])[1])      # GT end depth
            p_e = geo.pixel_depth_to_base(u_e, v_e, z_e, K, E)
            model_dp[k] = p_e - ee_pos[a]
        else:
            model_dp[k] = geo.camera_delta_to_base_exact(a10[0], a10[1], a10[2], ee_pos[a], K, E, up, zsc)
        model_dr6[k] = a10[3:9]; model_grip[k] = a10[9]

    # gripper command: model (threshold its width output) or gt (the demo's binary
    # command at each pair's start frame -- isolates trajectory quality from the
    # model's ambiguous width-valued gripper signal).
    grip_cmd = None
    if gripper_mode == "gt" and gt_actions is not None:
        grip_cmd = np.array([np.sign(gt_actions[min(a, len(gt_actions) - 1), 6]) or -1.0
                             for a, _ in pairs])

    env_actions = _decompose_to_env_actions(model_dp, model_dr6, model_grip, stride,
                                            pos_lim, rot_lim, dp_scale, grip_thresh,
                                            grip_close, grip_cmd=grip_cmd)
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    out_npz = out_dir / f"{name}.npz"
    np.savez(out_npz, env_actions=env_actions, model_dp=model_dp, model_dr6=model_dr6,
             model_grip=model_grip, run_start=run[0], stride=stride, dp_scale=dp_scale)
    print(f"[ok] {name}: pairs={M} env_steps={len(env_actions)} run[{run[0]}:{run[-1]+stride}] "
          f"grip={gripper_mode} ||dp||med={np.median(np.linalg.norm(model_dp,axis=1))*1000:.1f}mm "
          f"-> {out_npz.name}")
    return len(env_actions)


def gen_targets_from_bundle(model, meta, device, bundle_path, out_dir, stride,
                            arm_slice=0, depth_src="gt", rot_src="gt"):
    """Per-FRAME ABSOLUTE pose targets for closed-loop servo, from the model's absolute
    uv (the absuv design: re-anchored each frame, drift-free). Each frame's uv is the
    AVERAGE of its two predictions (end of pair k-1, start of pair k -- the user's
    cross-calibration). depth_src/rot_src = 'gt' isolates the lateral pixel trajectory;
    'model' uses the model's dz / chained dR."""
    name = os.path.splitext(os.path.basename(bundle_path))[0]
    bz = np.load(bundle_path, allow_pickle=True)
    ext = bz["ext"]; ee_pos = bz["ee_pos"].astype(np.float64); ee_rot = bz["ee_rot"].astype(np.float64)
    K = bz["K"].astype(np.float64); E = bz["E"].astype(np.float64)
    gt_actions = bz["gt_actions"].astype(np.float64) if "gt_actions" in bz else None
    T = len(ext); H = W = int(bz["resolution"]); imsz = int(meta["img_size"])
    up = float(meta["unit_px"]); zsc = float(meta.get("z_scale_coef", 1.0))

    uv, z = cu._project_all(K, E, ee_pos)
    in_frame = {t for t in range(T) if z[t] > 1e-6 and 0 <= uv[t, 0] < W and 0 <= uv[t, 1] < H}
    proprio = np.zeros((T, 9), np.float32)
    for t in range(T):
        proprio[t] = np.concatenate([geo.rot6d_encode(ee_rot[t]), ee_pos[t]]).astype(np.float32)
    run = _longest_run(in_frame, list(range(0, T - stride, stride)), stride)
    if len(run) < 3:
        print(f"[skip] {name}: in-frame run too short ({len(run)})"); return None
    pairs = [(a, a + stride) for a in run]
    fids = sorted(set(run) | {a + stride for a in run})
    fr = {fid: _resize_u8(np.ascontiguousarray(ext[fid]), imsz) for fid in fids}
    state_np = np.stack([proprio[a] for a, _ in pairs])
    raw = _predict_deltas(model, device, fr, fr, pairs, state_np,
                          ncol=geo.ACTION_DIM_ABSUV, dual=True, arm_slot=arm_slice)

    # per-frame absolute uv = average of predictions for that frame (cross-calibration)
    uv_preds = {f: [] for f in fids}; dz_pred = {}; dR_pred = {}
    for k, (a, b) in enumerate(pairs):
        a10 = geo.absuv_to_camera_delta(raw[k], H, W, up)
        uv_preds[a].append(geo._denorm_uv(raw[k, 0], raw[k, 1], W, H))   # start
        uv_preds[b].append(geo._denorm_uv(raw[k, 2], raw[k, 3], W, H))   # end
        dz_pred[(a, b)] = float(a10[2])
        dR_pred[(a, b)] = geo.rot6d_decode(a10[3:9])
    frames = list(range(run[0], run[-1] + stride + 1))
    tgt_pos = np.zeros((len(frames), 3)); tgt_rot = np.zeros((len(frames), 3, 3))
    # model depth: integrate dz anchored on the true start depth, per stride
    z_model = z.copy()
    if depth_src == "model":
        for k, (a, b) in enumerate(pairs):
            f_eff = float(np.sqrt(K[0, 0] * K[1, 1])); z_ref = 0.5 * (z[a] + z[b])
            z_model[b] = z[a] + dz_pred[(a, b)] * up * z_ref / f_eff / zsc

    model_rot = {}
    if rot_src == "model":
        rot_anchors = {run[0]: ee_rot[run[0]]}
        for a, b in pairs:
            rot_anchors[b] = dR_pred[(a, b)] @ ee_rot[a]
        anchor_frames = np.asarray(sorted(rot_anchors), dtype=np.float64)
        anchor_rot = np.stack([rot_anchors[int(f)] for f in anchor_frames])
        slerp = Slerp(anchor_frames, Rot.from_matrix(anchor_rot))
        interp_frames = np.asarray(frames, dtype=np.float64)
        interp_rot = slerp(interp_frames).as_matrix()
        model_rot = {f: interp_rot[i] for i, f in enumerate(frames)}
    for i, f in enumerate(frames):
        u, v = np.mean(uv_preds.get(f, [uv[f]]), axis=0) if uv_preds.get(f) else uv[f]
        zf = z_model[f] if depth_src == "model" else z[f]
        tgt_pos[i] = geo.pixel_depth_to_base(u, v, zf, K, E)
        tgt_rot[i] = model_rot[f] if rot_src == "model" else ee_rot[f]
    grip = (np.sign(gt_actions[np.clip(frames, 0, len(gt_actions) - 1), 6]) if gt_actions is not None
            else -np.ones(len(frames)))
    grip[grip == 0] = -1.0
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / f"{name}.npz", tgt_pos=tgt_pos, tgt_rot=tgt_rot, grip=grip,
             frames=np.asarray(frames), depth_src=depth_src, rot_src=rot_src)
    # report lateral pixel accuracy of the per-frame targets
    perr = np.median([np.hypot(*(np.mean(uv_preds[f], axis=0) - uv[f]))
                      for f in frames if uv_preds.get(f)])
    print(f"[ok] {name}: frames={len(frames)} depth={depth_src} rot={rot_src} "
          f"per-frame-uv-err~{perr:.1f}px "
          f"-> {name}.npz")
    return len(frames)


def gen_episode(model, meta, device, ds_dir, pq, stride, out_dir, arm="auto"):
    name = os.path.basename(ds_dir.rstrip("/"))
    ep = int(os.path.basename(pq).split("_")[-1].split(".")[0])
    feats = json.load(open(os.path.join(ds_dir, "meta", "info.json")))["features"]
    xyz0 = _state_xyz_idx(ds_dir)
    if xyz0 is None:
        print(f"[skip] {name} ep{ep}: no eef xyz"); return None
    force = {"left": [0, 1, 2], "right": [10, 11, 12]}.get(arm)
    state_col = "observation.state" if "observation.state" in feats else lr.CARTESIAN_KEY
    cc = cu.choose_ext_calib_dir(ds_dir, xyz0, stride, force_arm_xyz=force, state_col=state_col)
    if cc is None:
        print(f"[skip] {name} ep{ep}: no exterior K/E"); return None
    ext_full, _K_task, _E_task, H, W, in_frac, xyz, pos_off = cc
    suf = ext_full.split("observation.images.")[-1]
    wr_cam = _pick_wrist(feats, xyz) or ext_full
    arm_slice = 1 if list(xyz) == [10, 11, 12] else 0
    kuavo = cu.robot_is_kuavo(ds_dir)

    if meta.get("action_space") != "camera_pixel_absuv_dz_dual":
        print(f"[warn] {name} ep{ep}: action_space={meta.get('action_space')} "
              f"(expected camera_pixel_absuv_dz_dual)")

    # GT poses from cartesian (per-arm 6-d -> SE3); also gripper per frame
    import pandas as pd
    df = pd.read_parquet(pq, columns=[c for c in [lr.CARTESIAN_KEY, lr.GRIPPER_KEY]
                                      if c in feats])
    cart = np.stack(df[lr.CARTESIAN_KEY].values).astype(np.float64)        # (T, W)
    grip_col = (np.stack(df[lr.GRIPPER_KEY].values).astype(np.float64)
                if lr.GRIPPER_KEY in df.columns else None)
    T = len(cart)
    sl = slice(arm_slice * 6, arm_slice * 6 + 6)
    poses = [lr._decode_arm(cart[t, sl]) for t in range(T)]               # list of 4x4
    P = np.stack([Tf[:3, 3] for Tf in poses]) + pos_off                   # (T,3) world xyz

    eke = _episode_KE(ds_dir, pq, suf, H, W, P, kuavo)
    if eke is None:
        print(f"[skip] {name} ep{ep}: no per-episode K/E"); return None
    K, E = eke
    uv, z = cu._project_all(K, E, P)
    in_frame = {t for t in range(T) if z[t] > 1e-6 and 0 <= uv[t, 0] < W and 0 <= uv[t, 1] < H}

    # real proprio (matches training)
    proprio = np.zeros((T, 9), np.float32)
    for t in range(T):
        proprio[t] = np.concatenate(
            [geo.rot6d_encode(poses[t][:3, :3]), P[t]]).astype(np.float32)

    anchors = list(range(0, T - stride, stride))
    run = _longest_run(in_frame, anchors, stride)
    if len(run) < 3:
        print(f"[skip] {name} ep{ep}: in-frame run too short ({len(run)})"); return None
    frame_ids = run + [run[-1] + stride]

    from ..data.lerobot_eval import _video as _vid
    ext_path = _vid(ds_dir, ext_full, ep)
    if ext_path is None:
        print(f"[skip] {name} ep{ep}: no exterior video"); return None
    sz = (meta["img_size"], meta["img_size"])
    ext_m = _pyav_decode_needed(ext_path, set(frame_ids), sz)
    have = set(ext_m)
    run = [a for a in run if a in have and (a + stride) in have]
    if len(run) < 3:
        print(f"[skip] {name} ep{ep}: too few decoded frames ({len(run)})"); return None
    pairs = [(a, a + stride) for a in run]
    state_np = np.stack([proprio[a] for a, _ in pairs])

    up = float(meta["unit_px"]); zsc = float(meta.get("z_scale_coef", 1.0))
    raw = _predict_deltas(model, device, ext_m, ext_m, pairs, state_np,
                          ncol=geo.ACTION_DIM_ABSUV, dual=True, arm_slot=arm_slice)  # (M,12)

    M = len(pairs)
    model_dp = np.zeros((M, 3)); model_dr6 = np.zeros((M, 6)); model_grip = np.zeros(M)
    gt_dp = np.zeros((M, 3)); gt_dr6 = np.zeros((M, 6)); gt_grip = np.zeros(M)
    p_anchor = np.zeros((M, 3))
    for k, (a, b) in enumerate(pairs):
        a10 = geo.absuv_to_camera_delta(raw[k], H, W, up)          # (du,dv,dz,rot6d,grip)
        dp = geo.camera_delta_to_base_exact(a10[0], a10[1], a10[2], P[a], K, E, up, zsc)
        model_dp[k] = dp
        model_dr6[k] = a10[3:9]
        model_grip[k] = a10[9]
        gt_dp[k] = P[b] - P[a]
        dR_gt = poses[b][:3, :3] @ poses[a][:3, :3].T
        gt_dr6[k] = geo.rot6d_encode(dR_gt)
        gt_grip[k] = grip_col[b, arm_slice] if (grip_col is not None and grip_col.shape[1] > arm_slice) else 0.0
        p_anchor[k] = P[a]

    # sanity: per-pair translation magnitude + direction agreement
    mn = np.linalg.norm(model_dp, axis=1); gn = np.linalg.norm(gt_dp, axis=1)
    cos = np.sum(model_dp * gt_dp, axis=1) / np.clip(mn * gn, 1e-9, None)
    ratio = float(np.median(mn) / max(np.median(gn), 1e-9))

    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    out_npz = out_dir / f"{name}_ep{ep:06d}_arm{arm_slice}.npz"
    np.savez(out_npz, anchors=np.asarray(run), pairs=np.asarray(pairs),
             model_dp=model_dp, model_dr6=model_dr6, model_grip=model_grip,
             gt_dp=gt_dp, gt_dr6=gt_dr6, gt_grip=gt_grip, p_anchor=p_anchor,
             K=K, E=E, stride=stride, unit_px=up, z_scale=zsc, ep=ep,
             arm_slice=arm_slice, cam=suf)
    print(f"[ok] {name} ep{ep}: pairs={M} arm{arm_slice} cam={suf} "
          f"||dp||_model/GT(med)={np.median(mn)*1000:.1f}/{np.median(gn)*1000:.1f}mm "
          f"ratio={ratio:.2f} dir-cos(med)={np.median(cos):.2f} -> {out_npz.name}")
    return dict(pairs=M, ratio=ratio, cos=float(np.median(cos)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--dataset")
    g.add_argument("--root")
    g.add_argument("--bundle-dir", help="dir of libero-env bundle npz -> emit env_actions")
    ap.add_argument("--leaves", type=int, default=1)
    ap.add_argument("--episodes", type=int, nargs="*", default=None)
    ap.add_argument("--n-train", type=int, default=2)
    ap.add_argument("--n-test", type=int, default=2)
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--arm", default="auto", choices=["auto", "left", "right"])
    ap.add_argument("--dp-scale", type=float, default=1.0,
                    help="scale model dp to correct the systematic under-shoot (~0.6x)")
    ap.add_argument("--grip-thresh", type=float, default=0.5)
    ap.add_argument("--grip-close", type=float, default=1.0,
                    help="env gripper value for 'close' (libero: +1 close / -1 open)")
    ap.add_argument("--gripper-mode", default="model", choices=["model", "gt"],
                    help="gt = use the demo's binary gripper command (isolates the "
                         "model's trajectory from its ambiguous width-valued grip)")
    ap.add_argument("--depth-mode", default="model", choices=["model", "gt"],
                    help="gt = use GT camera-axis depth instead of the model's dz "
                         "(isolates the in-plane trajectory from the unobservable depth)")
    ap.add_argument("--source", default="model", choices=["model", "oracle"],
                    help="oracle = GT EE displacement through the IDENTICAL solve "
                         "pipeline (fair upper bound; model differs only in traj source)")
    ap.add_argument("--targets", action="store_true",
                    help="emit per-frame ABSOLUTE pose targets for closed-loop servo "
                         "(absuv drift-free) instead of open-loop delta env_actions")
    ap.add_argument("--depth-src", default="gt", choices=["gt", "model"])
    ap.add_argument("--rot-src", default="gt", choices=["gt", "model"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default="canonical_action/out/sim_rollout/actions")
    args = ap.parse_args()

    device = torch.device(args.device)
    model, meta = load_model(args.ckpt, device)
    print(f"[model] step={meta['step']} action_space={meta['action_space']} "
          f"unit_px={meta['unit_px']} img_size={meta['img_size']}")

    if args.bundle_dir:
        arm_slice = 1 if args.arm == "right" else 0
        for bp in sorted(glob.glob(os.path.join(args.bundle_dir, "*.npz"))):
            try:
                if args.targets:
                    gen_targets_from_bundle(model, meta, device, bp, args.out, args.stride,
                                            arm_slice=arm_slice, depth_src=args.depth_src,
                                            rot_src=args.rot_src)
                else:
                    gen_from_bundle(model, meta, device, bp, args.out, args.stride,
                                    arm_slice=arm_slice, dp_scale=args.dp_scale,
                                    grip_thresh=args.grip_thresh, grip_close=args.grip_close,
                                    gripper_mode=args.gripper_mode, depth_mode=args.depth_mode,
                                    source=args.source)
            except Exception as ex:
                import traceback; traceback.print_exc()
                print(f"[err] {os.path.basename(bp)}: {ex}")
        return

    if args.dataset:
        leaves = [args.dataset]
    else:
        hits = glob.glob(os.path.join(args.root, "**", "meta", "info.json"), recursive=True)
        leaves = sorted(os.path.dirname(os.path.dirname(p)) for p in hits)[: args.leaves]

    for leaf in leaves:
        parquets = sorted(glob.glob(os.path.join(leaf, "data", "chunk-*", "episode_*.parquet")))
        if not parquets:
            print(f"[skip] {leaf}: no parquet"); continue
        by_ep = {int(os.path.basename(p).split("_")[-1].split(".")[0]): p for p in parquets}
        eps_sorted = sorted(by_ep)
        if args.episodes is not None:
            chosen = [e for e in args.episodes if e in by_ep]
        else:
            chosen = ([e for e in eps_sorted if e < 200][: args.n_train] +
                      [e for e in eps_sorted if e >= 200][: args.n_test])
        for e in chosen:
            try:
                gen_episode(model, meta, device, leaf, by_ep[e], args.stride,
                            os.path.join(args.out, os.path.basename(leaf.rstrip("/"))),
                            arm=args.arm)
            except Exception as ex:
                import traceback; traceback.print_exc()
                print(f"[err] {os.path.basename(leaf)} ep{e}: {ex}")


if __name__ == "__main__":
    main()
