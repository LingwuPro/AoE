"""RoboTwin per-frame ABSOLUTE dual-arm EE-pose targets for closed-loop rollout
(run in canonical_vla). Reads a robotwin bundle (rollout_robotwin.py --mode dump:
head frames + both arms' EE pose + K/E) and emits the take_action('ee') target npz:
  L_pos(3) L_quat_wxyz(4) L_g   R_pos(3) R_quat_wxyz(4) R_g   per frame.

--source oracle : targets = GT bundle poses (validates the closed-loop driver).
--source model  : the model's absolute uv per arm slot -> pixel_depth_to_base; the
                  rendered/active arm uses the model, a静止/out-of-frame arm keeps GT.
                  --depth-src / --rot-src = gt|model isolate translation/rotation.

Usage:
  python -m canonical_action.eval_sim.gen_robotwin_targets --ckpt <ckpt> \
    --bundle-dir .../robotwin/bundles --source model --depth-src gt --rot-src gt \
    --out .../robotwin/tgt_model
"""
from __future__ import annotations

import argparse, glob, os
from pathlib import Path
import numpy as np
import torch
from scipy.spatial.transform import Rotation as Rot, Slerp

from ..core import geometry as geo
from ..data import calib_utils as cu
from ..data.viz_pred_vs_gt_gif import load_model, _predict_deltas, _longest_run
from .gen_model_actions import _resize_u8


def _mat_to_wxyz(R):
    x, y, z, w = Rot.from_matrix(R).as_quat()
    return np.array([w, x, y, z])


def _arm_targets(model, meta, dev, ext, pos, rot, K, E, H, W, stride, arm_slice,
                 depth_src, rot_src):
    """Frames/poses -> per-frame absolute (xyz, R) targets and model-anchor mask."""
    up = float(meta["unit_px"]); zsc = float(meta.get("z_scale_coef", 1.0)); imsz = int(meta["img_size"])
    uv, z = cu._project_all(K, E, pos)
    T = len(ext)
    inf = {t for t in range(T) if z[t] > 1e-6 and 0 <= uv[t, 0] < W and 0 <= uv[t, 1] < H}
    run = _longest_run(inf, list(range(0, T - stride, stride)), stride)
    if len(run) < 3:
        return None  # arm not trackable -> caller falls back to GT
    pairs = [(a, a + stride) for a in run]
    fids = sorted(set(run) | {a + stride for a in run})
    fr = {f: _resize_u8(np.ascontiguousarray(ext[f]), imsz) for f in fids}
    prop = np.zeros((T, 9), np.float32)
    for t in range(T):
        prop[t] = np.concatenate([geo.rot6d_encode(rot[t]), pos[t]]).astype(np.float32)
    st = np.stack([prop[a] for a, _ in pairs])
    raw = _predict_deltas(model, dev, fr, fr, pairs, st, ncol=geo.ACTION_DIM_ABSUV,
                          dual=True, arm_slot=arm_slice)
    uv_preds = {f: [] for f in fids}; dz = {}; dR = {}; grip_end = {}
    for k, (a, b) in enumerate(pairs):
        uv_preds[a].append(geo._denorm_uv(raw[k, 0], raw[k, 1], W, H))
        uv_preds[b].append(geo._denorm_uv(raw[k, 2], raw[k, 3], W, H))
        a10 = geo.absuv_to_camera_delta(raw[k], H, W, up)
        dz[(a, b)] = float(a10[2])
        dR[(a, b)] = geo.rot6d_decode(a10[3:9])
        grip_end[b] = float(a10[9])
    zmod = z.copy()
    if depth_src == "model":
        f_eff = float(np.sqrt(K[0, 0] * K[1, 1]))
        for k, (a, b) in enumerate(pairs):
            zr = 0.5 * (z[a] + z[b]); zmod[b] = z[a] + dz[(a, b)] * up * zr / f_eff / zsc
    frames = list(range(run[0], run[-1] + stride + 1))
    model_rot = {}
    if rot_src == "model":
        rot_anchors = {run[0]: rot[run[0]]}
        for a, b in pairs:
            rot_anchors[b] = dR[(a, b)] @ rot[a]
        anchor_frames = np.asarray(sorted(rot_anchors), dtype=np.float64)
        anchor_rot = np.stack([rot_anchors[int(f)] for f in anchor_frames])
        interp_rot = Slerp(anchor_frames, Rot.from_matrix(anchor_rot))(
            np.asarray(frames, dtype=np.float64)
        ).as_matrix()
        model_rot = {f: interp_rot[i] for i, f in enumerate(frames)}
    out = {}
    for f in frames:
        if uv_preds.get(f):
            u, v = np.mean(uv_preds[f], axis=0)
        else:
            u, v = uv[f]
        zf = zmod[f] if depth_src == "model" else z[f]
        xyz = geo.pixel_depth_to_base(u, v, zf, K, E)
        out[f] = (xyz, model_rot[f] if rot_src == "model" else rot[f])
    return out, set(fids), grip_end


def _strict_arm_targets(model, meta, dev, ext, gt_pos, gt_rot, anchor_grip,
                        K, E, H, W, stride, arm_slice, rot_src):
    """Video plus reset anchor -> dense model-only (position, rotation, grip)."""
    T = len(ext)
    anchor_pos = gt_pos[0]
    anchor_rot = gt_rot[0]
    _, anchor_depth = geo.project_point(K, E, anchor_pos)
    gt_uv, gt_depth = cu._project_all(K, E, gt_pos)
    visible = ((gt_depth > 1e-6) & (gt_uv[:, 0] >= 0) & (gt_uv[:, 0] < W) &
               (gt_uv[:, 1] >= 0) & (gt_uv[:, 1] < H))
    pairs = [(a, a + stride) for a in range(0, T - stride, stride)]
    if not pairs:
        raise ValueError(f"trajectory too short for stride={stride}: T={T}")
    fids = sorted(set(a for a, _ in pairs) | set(b for _, b in pairs))
    imsz = int(meta["img_size"])
    frames = {f: _resize_u8(np.ascontiguousarray(ext[f]), imsz) for f in fids}
    state = np.zeros((len(pairs), 9), dtype=np.float32)
    raw = _predict_deltas(model, dev, frames, frames, pairs, state,
                          ncol=geo.ACTION_DIM_ABSUV, dual=True, arm_slot=arm_slice)

    unit_px = float(meta["unit_px"])
    z_scale = float(meta.get("z_scale_coef", 1.0))
    focal = float(np.sqrt(abs(K[0, 0] * K[1, 1])))
    uv_preds = {f: [] for f in fids}
    depths = {fids[0]: float(anchor_depth)}
    rotations = {fids[0]: anchor_rot}
    grip_end = {}
    for k, (a, b) in enumerate(pairs):
        action = geo.absuv_to_camera_delta(raw[k], H, W, unit_px)
        uv_preds[a].append(geo._denorm_uv(raw[k, 0], raw[k, 1], W, H))
        uv_preds[b].append(geo._denorm_uv(raw[k, 2], raw[k, 3], W, H))
        z_start = depths[a]
        depths[b] = z_start + float(action[2]) * unit_px * z_start / focal / z_scale
        rotations[b] = geo.rot6d_decode(action[3:9]) @ rotations[a]
        grip_end[b] = float(np.clip(action[9], 0.0, 1.0))

    anchor_frames = np.asarray(fids, dtype=np.float64)
    uv_anchors = np.asarray([np.mean(uv_preds[f], axis=0) for f in fids])
    depth_anchors = np.asarray([depths[f] for f in fids])
    dense_frames = np.arange(T, dtype=np.float64)
    dense_uv = np.stack([
        np.interp(dense_frames, anchor_frames, uv_anchors[:, axis])
        for axis in range(2)
    ], axis=1)
    dense_depth = np.interp(dense_frames, anchor_frames, depth_anchors)
    dense_pos = np.stack([
        geo.pixel_depth_to_base(dense_uv[f, 0], dense_uv[f, 1], dense_depth[f], K, E)
        for f in range(T)
    ])

    rotation_anchors = np.stack([rotations[f] for f in fids])
    dense_rot = np.repeat(rotation_anchors[-1][None], T, axis=0)
    last_anchor = int(anchor_frames[-1])
    dense_rot[:last_anchor + 1] = Slerp(
        anchor_frames, Rot.from_matrix(rotation_anchors)
    )(dense_frames[:last_anchor + 1]).as_matrix()
    dense_quat_xyzw = Rot.from_matrix(dense_rot).as_quat()
    dense_quat = dense_quat_xyzw[:, [3, 0, 1, 2]]

    grip_frames = np.asarray(sorted(grip_end), dtype=np.int64)
    dense_grip = np.full(T, float(anchor_grip), dtype=np.float64)
    for i, frame in enumerate(grip_frames):
        end = int(grip_frames[i + 1]) if i + 1 < len(grip_frames) else T
        dense_grip[int(frame):end] = grip_end[int(frame)]

    held_pos = np.empty_like(dense_pos)
    held_quat = np.empty_like(dense_quat)
    held_grip = np.empty_like(dense_grip)
    current_pos = anchor_pos.copy()
    anchor_quat_xyzw = Rot.from_matrix(anchor_rot).as_quat()
    current_quat = anchor_quat_xyzw[[3, 0, 1, 2]]
    gt_quat_xyzw = Rot.from_matrix(gt_rot).as_quat()
    gt_quat = gt_quat_xyzw[:, [3, 0, 1, 2]]
    current_grip = float(anchor_grip)
    for frame in range(T):
        if visible[frame]:
            current_pos = dense_pos[frame]
            current_quat = gt_quat[frame] if rot_src == "gt" else dense_quat[frame]
            current_grip = dense_grip[frame]
        held_pos[frame] = current_pos
        held_quat[frame] = current_quat
        held_grip[frame] = current_grip
    return held_pos, held_quat, held_grip


def gen_bundle(model, meta, dev, bp, out_dir, stride, source, depth_src, rot_src,
               grip_src, strict_no_gt):
    """One bundle -> full-length dual-arm absolute targets and model-anchor masks."""
    name = os.path.splitext(os.path.basename(bp))[0]
    b = np.load(bp, allow_pickle=True)
    ext = b["ext"]; K = b["K"].astype(float); E = b["E"].astype(float)
    H, W = [int(x) for x in b["resolution_hw"]]
    T = len(ext)
    arms = {0: (b["L_pos"].astype(float), b["L_rot"].astype(float), b["L_grip"].astype(float)),
            1: (b["R_pos"].astype(float), b["R_rot"].astype(float), b["R_grip"].astype(float))}
    if strict_no_gt:
        strict = {
            slot: _strict_arm_targets(model, meta, dev, ext, pos, rot, grip[0],
                                      K, E, H, W, stride, slot, rot_src)
            for slot, (pos, rot, grip) in arms.items()
        }
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        np.savez(os.path.join(out_dir, name + ".npz"),
                 L_pos=strict[0][0], L_quat=strict[0][1], L_g=strict[0][2],
                 R_pos=strict[1][0], R_quat=strict[1][1], R_g=strict[1][2],
                 stride=stride, source="model", depth_src="model", rot_src=rot_src,
                 grip_src="model", gt_visibility_mask=True,
                 hold_grip_out_of_view=True)
        print(f"[ok] {name}: frames={T} gt_visibility=True rot={rot_src}")
        return
    tgt = {}
    model_masks = {}
    for slot, (pos, rot, grip) in arms.items():
        if source == "model":
            pred = _arm_targets(model, meta, dev, ext, pos, rot, K, E, H, W, stride, slot,
                                depth_src, rot_src)
            mt, model_frames, grip_end = pred if pred is not None else (None, set(), {})
        else:
            mt, model_frames, grip_end = None, set(), {}
        model_masks[slot] = np.asarray([f in model_frames for f in range(T)], dtype=bool)
        model_grip = grip.copy()
        if grip_src == "model" and grip_end:
            first_frame, last_frame = min(model_frames), max(model_frames)
            last_grip = float(grip[first_frame])
            for f in range(first_frame, last_frame + 1):
                if f in grip_end:
                    last_grip = float(np.clip(grip_end[f], 0.0, 1.0))
                model_grip[f] = last_grip
        per = []
        for f in range(T):
            if mt is not None and f in mt:
                xyz, R = mt[f]
            else:
                xyz, R = pos[f], rot[f]            # oracle / out-of-frame arm -> GT
            per.append((xyz, _mat_to_wxyz(R), model_grip[f]))
        tgt[slot] = per
    n = min(len(tgt[0]), len(tgt[1]))
    L = tgt[0]; R = tgt[1]
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    np.savez(os.path.join(out_dir, name + ".npz"),
             L_pos=np.stack([L[i][0] for i in range(n)]),
             L_quat=np.stack([L[i][1] for i in range(n)]),
             L_g=np.asarray([L[i][2] for i in range(n)]),
             R_pos=np.stack([R[i][0] for i in range(n)]),
             R_quat=np.stack([R[i][1] for i in range(n)]),
             R_g=np.asarray([R[i][2] for i in range(n)]),
             L_model_mask=model_masks[0][:n], R_model_mask=model_masks[1][:n],
             stride=stride, source=source, depth_src=depth_src, rot_src=rot_src,
             grip_src=grip_src)
    print(f"[ok] {name}: frames={n} source={source} depth={depth_src} rot={rot_src} "
          f"grip={grip_src}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--bundle-dir", required=True, nargs="+")
    ap.add_argument("--source", default="model", choices=["model", "oracle"])
    ap.add_argument("--depth-src", default="gt", choices=["gt", "model"])
    ap.add_argument("--rot-src", default="gt", choices=["gt", "model"])
    ap.add_argument("--grip-src", default="gt", choices=["gt", "model"])
    ap.add_argument("--strict-no-gt", action="store_true",
                    help="use only video/model predictions after the reset pose anchor")
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.strict_no_gt and args.source != "model":
        ap.error("--strict-no-gt requires --source model")
    dev = torch.device(args.device)
    model, meta = (None, None)
    if args.source == "model":
        model, meta = load_model(args.ckpt, dev)
    else:
        from ..data.viz_pred_vs_gt_gif import load_model as lm
        model, meta = lm(args.ckpt, dev)  # only for meta; cheap enough
    for bundle_dir in args.bundle_dir:
        for bp in sorted(glob.glob(os.path.join(bundle_dir, "*.npz"))):
            try:
                gen_bundle(model, meta, dev, bp, args.out, args.stride, args.source,
                           args.depth_src, args.rot_src, args.grip_src, args.strict_no_gt)
            except Exception as e:
                import traceback; traceback.print_exc(); print(f"[err] {os.path.basename(bp)}: {e}")


if __name__ == "__main__":
    main()
