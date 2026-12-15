"""Overlay measured and predicted gripper trajectories from a LeRobot episode."""
from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from ..core import geometry as geo
from . import calib_utils as cu
from . import lerobot_data as lr
from .lerobot_eval import _state_xyz_idx, _pick_cams, _video
from .video_dataset_fast import _pyav_decode_needed, WRIST_CANDIDATES


from ..predict import load_model, predict_pairs


def _pick_wrist(feats: dict, xyz_best: list[int]) -> str | None:
    """Wrist cam for the chosen arm, using the SAME per-arm candidate list as training
    (WRIST_CANDIDATES). The generic name search misses cam_l/cam_r (LET) and would feed
    the exterior as the wrist -> train/infer mismatch."""
    arm = 1 if list(xyz_best) == [10, 11, 12] else 0
    return next((c for c in WRIST_CANDIDATES[arm] if c in feats), None)


def _episode_KE(ds_dir, pq, suf, H, W, P, kuavo):
    """THIS episode's own (K_scaled, E_world2cam), via the shared per-episode resolver
    (extrinsics vary per episode; a frozen K/E offsets the EE by 100-200px)."""
    return cu.episode_world2cam(pq, f"camera_intrinsics.{suf}", f"camera_extrinsics.{suf}",
                                H, W, P=P, kuavo=kuavo)


@torch.no_grad()
def _predict_deltas(model, device, ext_f, wr_f, pairs, state_np, chunk=16, ncol=3,
                    dual=False, arm_slot=0):
    """Batch the model over (start,end) frame pairs -> (M,ncol) normalized action dims.

    ncol=3 returns (du,dv,dz) for camera_pixel_dz; ncol>=5 returns the leading dims of
    the absuv action (us,vs,ue,ve,dz,...). state_np: (M,9) proprio per pair.

    dual=True: the model is the 2-view dual-arm absuv head -> NO wrist, 18-d proprio
    (the rendered arm's 9-d state copied into both halves), output (M,2,12); we read the
    rendered arm's slot ``arm_slot``. Runs in chunks to bound activation memory.
    """
    if not dual:
        raise ValueError("Published AoE checkpoints use the dual-arm 12D layout")
    state = np.concatenate([state_np, state_np], axis=-1)
    return predict_pairs(model, ext_f, pairs, state, arm_slot, chunk)[:, :ncol]


def _longest_run(idxs_in_frame: set, anchors: list[int], stride: int) -> list[int]:
    """Longest chain of anchors a,a+stride,... that are all in-frame."""
    best, cur = [], []
    for a in anchors:
        if a in idxs_in_frame and (a + stride) in idxs_in_frame:
            cur.append(a)
        else:
            if len(cur) > len(best):
                best = cur
            cur = []
    return cur if len(cur) > len(best) else best


def _depth_panel_frame(W, panel_h, gt_z, pred_z, k, yrange, rmse_cm, drift_cm):
    """One animated depth-panel frame (width W) for combined GIF mode.

    Plots cumulative camera-axis depth (meters): GT (green) vs integrated-pred (red),
    faint full path + bright-so-far, with a vertical cursor and a moving dot at the
    current step k. Dot colors match the on-image markers (GT=cyan, pred=magenta) so
    the depth dot reads as "the same point" as the gripper marker in the video.
    """
    img = Image.new("RGB", (W, panel_h), (250, 250, 250))
    d = ImageDraw.Draw(img)
    padl, padr, padt, padb = 38, 8, 20, 16
    x0, x1 = padl, W - padr
    y0, y1 = padt, panel_h - padb
    d.rectangle([x0, y0, x1, y1], outline=(0, 0, 0), width=1)

    n = len(gt_z)
    ymin, ymax = yrange
    def sx(i): return x0 + (i / max(1, n - 1)) * (x1 - x0)
    def sy(v): return y1 - (v - ymin) / (ymax - ymin) * (y1 - y0)

    # y ticks
    for vv in (ymin, 0.5 * (ymin + ymax), ymax):
        yy = sy(vv)
        d.line([(x0 - 3, yy), (x0, yy)], fill=(0, 0, 0), width=1)
        d.text((2, yy - 6), f"{vv:.2f}", fill=(0, 0, 0))

    gt_pts = [(sx(i), sy(gt_z[i])) for i in range(n)]
    pr_pts = [(sx(i), sy(pred_z[i])) for i in range(n)]
    # faint full paths
    d.line(gt_pts, fill=(150, 200, 150), width=1)
    d.line(pr_pts, fill=(230, 170, 170), width=1)
    # bright so-far
    if k >= 1:
        d.line(gt_pts[:k + 1], fill=(40, 200, 40), width=2)
        d.line(pr_pts[:k + 1], fill=(235, 40, 40), width=2)
    # vertical cursor + moving dots (same colors as the image markers)
    xc = sx(k)
    d.line([(xc, y0), (xc, y1)], fill=(120, 120, 120), width=1)
    gx, gy = gt_pts[k]; px, py = pr_pts[k]
    d.ellipse([gx - 4, gy - 4, gx + 4, gy + 4], fill=(0, 200, 200), outline=(0, 0, 0))
    d.ellipse([px - 4, py - 4, px + 4, py + 4], fill=(220, 0, 220), outline=(0, 0, 0))

    d.text((x0 + 2, 4), f"depth z (m): GT=green  pred(1-step)=red   "
                        f"per-step dz-RMSE={rmse_cm:.1f}cm",
           fill=(0, 0, 0))
    return img


def render_episode(model, meta, device, ds_dir, pq, stride, out_dir, fps, max_frames,
                   state_mode="real", with_depth=False, max_width=0, arm="auto",
                   final_png=False):
    name = os.path.basename(ds_dir.rstrip("/"))
    ep = int(os.path.basename(pq).split("_")[-1].split(".")[0])
    feats = json.load(open(os.path.join(ds_dir, "meta", "info.json")))["features"]
    xyz0 = _state_xyz_idx(ds_dir)
    if xyz0 is None:
        print(f"[skip] {name} ep{ep}: no eef xyz"); return None
    force = {"left": [0, 1, 2], "right": [10, 11, 12]}.get(arm)
    # split-state aligned datasets (libero) have no concatenated observation.state;
    # fall back to the cartesian_position column (world xyz at 0:3).
    state_col = "observation.state" if "observation.state" in feats else lr.CARTESIAN_KEY
    cc = cu.choose_ext_calib_dir(ds_dir, xyz0, stride, force_arm_xyz=force,
                                 state_col=state_col)  # cam + arm
    if cc is None:
        print(f"[skip] {name} ep{ep}: no exterior K/E"); return None
    ext_full, _K_task, _E_task, H, W, in_frac, xyz, pos_off = cc
    suf = ext_full.split("observation.images.")[-1]
    wr_cam = _pick_wrist(feats, xyz) or ext_full
    arm_slice = 1 if list(xyz) == [10, 11, 12] else 0     # cartesian arm slice index
    kuavo = cu.robot_is_kuavo(ds_dir)

    import pandas as pd
    state = np.stack(pd.read_parquet(pq, columns=[state_col])
                     [state_col].values).astype(np.float64)
    T = len(state)
    P = state[:, xyz] + pos_off                                  # (T,3) world EE xyz
    # THIS episode's own K/E (extrinsics vary per episode) -- the train/infer-
    # consistency fix; the frozen task-level K/E offsets GT by 100-200px.
    eke = _episode_KE(ds_dir, pq, suf, H, W, P, kuavo)
    if eke is None:
        print(f"[skip] {name} ep{ep}: no per-episode K/E"); return None
    K, E = eke
    uv, z = cu._project_all(K, E, P)                            # (T,2),(T,)
    in_frame = {t for t in range(T)
                if z[t] > 1e-6 and 0 <= uv[t, 0] < W and 0 <= uv[t, 1] < H}

    # real proprio state (matches training): per-frame [rot6d(R), p] from cartesian
    proprio = None
    if state_mode == "real":
        try:
            cart = np.stack(pd.read_parquet(pq, columns=[lr.CARTESIAN_KEY])
                            [lr.CARTESIAN_KEY].values).astype(np.float64)
            sl = slice(arm_slice * 6, arm_slice * 6 + 6)
            proprio = np.zeros((T, 9), np.float32)
            for t in range(T):
                Tf = lr._decode_arm(cart[t, sl])
                proprio[t] = np.concatenate([geo.rot6d_encode(Tf[:3, :3]),
                                             Tf[:3, 3] + pos_off]).astype(np.float32)
        except Exception as e:
            print(f"[note] {name} ep{ep}: real state unavailable ({e}); using zeros")
            proprio = None

    anchors = list(range(0, T - stride, stride))
    run = _longest_run(in_frame, anchors, stride)
    if len(run) < 3:
        print(f"[skip] {name} ep{ep}: in-frame run too short ({len(run)})"); return None
    frame_ids = run + [run[-1] + stride]                       # +1 for the last endpoint

    ext_path, wr_path = _video(ds_dir, ext_full, ep), _video(ds_dir, wr_cam, ep)
    if ext_path is None:
        print(f"[skip] {name} ep{ep}: no exterior video"); return None
    need = set(frame_ids)
    ext_big = _pyav_decode_needed(ext_path, need, (H, W))       # render background
    sz = (meta["img_size"], meta["img_size"])
    ext_m = _pyav_decode_needed(ext_path, need, sz)
    wr_m = (ext_m if wr_path is None or wr_cam == ext_full
            else _pyav_decode_needed(wr_path, need, sz))
    # keep only frames decodable in ALL streams; trim the run to in-range pairs
    have = set(ext_big) & set(ext_m) & set(wr_m)
    run = [a for a in run if a in have and (a + stride) in have]
    if len(run) < 3:
        print(f"[skip] {name} ep{ep}: too few fully-decoded frames ({len(run)})"); return None
    frame_ids = run + [run[-1] + stride]

    pairs = [(a, a + stride) for a in run]
    if proprio is not None:
        state_np = np.stack([proprio[a] for a, _ in pairs])
    else:
        state_np = np.zeros((len(pairs), 9), np.float32)
    dual = meta.get("action_space") == "camera_pixel_absuv_dz_dual"
    absuv = meta.get("action_space") == "camera_pixel_absuv_dz" or dual
    raw = _predict_deltas(model, device, ext_m, wr_m, pairs, state_np,
                          ncol=(5 if absuv else 3),
                          dual=dual, arm_slot=arm_slice)
    up = meta["unit_px"]

    # frozen task-level projection (what the TRAINING LABELS used): project with the
    # first-episodes K/E instead of this episode's own -> shows the label corruption.
    uv_fr, _zf = cu._project_all(_K_task, _E_task, P)
    label_off = float(np.nanmedian(np.hypot(*(uv[frame_ids] - uv_fr[frame_ids]).T)))

    pred_uv = np.empty((len(run) + 1, 2))
    err_true, err_frozen = [], []
    if absuv:
        # ABSUV: dims [us,vs,ue,ve,dz] are ABSOLUTE normalized uv of each endpoint.
        # Build the predicted path by reading each frame's own absolute uv (no chaining
        # -> no accumulation): pred_uv[k] = denorm(us_k); the final node = denorm(ue_last).
        dz_pred = raw[:, 4]
        for k, (a, b) in enumerate(pairs):
            pred_uv[k] = geo._denorm_uv(raw[k, 0], raw[k, 1], W, H)
            # per-step error uses the DERIVED pixel delta (ue-us, ve-vs), comparable to
            # the relative-space "pred-vs-TRUE px" number.
            ue, ve = geo._denorm_uv(raw[k, 2], raw[k, 3], W, H)
            us, vs = geo._denorm_uv(raw[k, 0], raw[k, 1], W, H)
            dpx = np.array([ue - us, ve - vs])
            err_true.append(float(np.hypot(*(dpx - (uv[b] - uv[a])))))
            err_frozen.append(float(np.hypot(*(dpx - (uv_fr[b] - uv_fr[a])))))
        pred_uv[len(run)] = geo._denorm_uv(raw[-1, 2], raw[-1, 3], W, H)
    else:
        # relative (du,dv,dz): chained predicted path anchored at the GT start pixel.
        dz_pred = raw[:, 2]
        pred_uv[0] = uv[run[0]]
        for k, (a, b) in enumerate(pairs):
            dpx = raw[k, :2] * up
            pred_uv[k + 1] = pred_uv[k] + dpx
            err_true.append(float(np.hypot(*(dpx - (uv[b] - uv[a])))))        # vs TRUE GT
            err_frozen.append(float(np.hypot(*(dpx - (uv_fr[b] - uv_fr[a]))))) # vs frozen label
    step_rmse = float(np.sqrt(np.mean(np.square(err_true))))
    step_rmse_fr = float(np.sqrt(np.mean(np.square(err_frozen))))

    # ---- optional depth track (camera_pixel_dz): GT vs pred depth ----
    # Reuses z (per-frame optical depth) + deltas[:,2] (predicted dz_norm). Same
    # normalization as the training label (core.geometry.abs_pair_to_camera_delta):
    #   dz_norm = (z_e-z_s)*(f_eff/z_ref)/unit_px*z_scale_coef,  f_eff=sqrt(fx*fy)
    # The animated panel shows pred depth ANCHORED on the true current depth each step
    # (pred_z[k+1] = z_true[a] + dz_pred_m): this is the deploy-faithful, non-drifting
    # view -- it hugs GT when each step is accurate. (The open-loop INTEGRATED depth,
    # which accumulates per-step bias, lives in the standalone viz_pred_vs_gt_depth.py.)
    depth = None
    if with_depth:
        zsc = float(meta.get("z_scale_coef", 1.0))
        f_eff = float(np.sqrt(K[0, 0] * K[1, 1]))
        gt_z_path = z[frame_ids].astype(np.float64)               # (N,) meters
        pred_z_path = gt_z_path.copy()                            # anchor[0]=GT
        dz_err = []
        for k, (a, b) in enumerate(pairs):
            z_ref = 0.5 * (z[a] + z[b])
            gt_dz = (z[b] - z[a]) * (f_eff / z_ref) / up * zsc
            pred_dz = float(dz_pred[k])
            pred_dz_m = pred_dz * up * z_ref / f_eff / zsc        # meters this step
            dz_err.append(pred_dz_m - (z[b] - z[a]))              # meters
            pred_z_path[k + 1] = z[a] + pred_dz_m                 # locally anchored
        rmse_cm = float(np.sqrt(np.mean(np.square(dz_err))) * 100)
        # drift = open-loop integrated end error, for reference (not shown on the path)
        drift_cm = float(abs(np.sum(dz_err)) * 100)
        lo = min(gt_z_path.min(), pred_z_path.min())
        hi = max(gt_z_path.max(), pred_z_path.max())
        m = 0.10 * (hi - lo + 1e-6)
        depth = dict(gt=gt_z_path, pred=pred_z_path, yrange=(lo - m, hi + m),
                     rmse_cm=rmse_cm, drift_cm=drift_cm)

    # ---- render ---- #
    gt_path = uv[frame_ids]                                     # (N+1,2) TRUE per-episode GT
    imgs = []
    n = len(frame_ids)
    # subsample displayed frames to <= max_frames (keeps GIF size sane); cumulative
    # paths are still drawn up to the TRUE step k, so subsampling only thins the anim.
    if max_frames and n > max_frames:
        keep = set(np.linspace(0, n - 1, max_frames).round().astype(int))
    else:
        keep = set(range(n))
    for k, fid in enumerate(frame_ids):
        if k not in keep:
            continue
        img = Image.fromarray(ext_big[fid]).convert("RGB")
        d = ImageDraw.Draw(img)
        # TRUE GT (per-episode K/E): faint full, bright-so-far green
        d.line([tuple(p) for p in gt_path], fill=(20, 120, 20), width=1)
        if k >= 1:
            d.line([tuple(p) for p in gt_path[:k + 1]], fill=(40, 220, 40), width=3)
            d.line([tuple(p) for p in pred_uv[:k + 1]], fill=(235, 40, 40), width=3)  # model pred
        gu, gv = gt_path[k]; pu, pv = pred_uv[k]
        d.ellipse([gu - 5, gv - 5, gu + 5, gv + 5], fill=(0, 255, 255), outline=(0, 0, 0), width=2)
        d.ellipse([pu - 5, pv - 5, pu + 5, pv + 5], fill=(255, 0, 255), outline=(0, 0, 0), width=2)
        d.text((6, 6), f"{name} ep{ep} step{k}/{n-1} state={state_mode} arm={arm}", fill=(255, 255, 0))
        d.text((6, 20), "GT(true)=green/cyan  pred=red/magenta", fill=(255, 255, 0))
        d.text((6, 34), f"pred vs TRUE GT={step_rmse:.0f}px | pred vs frozen-label={step_rmse_fr:.0f}px",
               fill=(255, 255, 0))
        d.text((6, 48), f"label corruption (true vs frozen)={label_off:.0f}px", fill=(255, 200, 0))
        if depth is not None:
            panel_h = max(170, int(0.5 * img.height))
            panel = _depth_panel_frame(img.width, panel_h, depth["gt"], depth["pred"],
                                       k, depth["yrange"], depth["rmse_cm"], depth["drift_cm"])
            combo = Image.new("RGB", (img.width, img.height + panel_h), (0, 0, 0))
            combo.paste(img, (0, 0))
            combo.paste(panel, (0, img.height))
            img = combo
        imgs.append(img)

    split = "train" if ep < 200 else "test"
    out_dir.mkdir(parents=True, exist_ok=True)
    dsfx = f"_dz{depth['rmse_cm']:.1f}cm" if depth is not None else ""
    asfx = "" if arm == "auto" else f"_{arm}"
    suffix = "_final.png" if final_png else ".gif"
    out_path = out_dir / f"{split}_{name}_ep{ep:06d}_{state_mode}{asfx}_err{step_rmse:.0f}px{dsfx}{suffix}"
    if max_width and imgs[0].width > max_width:
        h = round(imgs[0].height * max_width / imgs[0].width)
        imgs = [im.resize((max_width, h), Image.BILINEAR) for im in imgs]
    if final_png:
        imgs[-1].save(out_path)
    else:
        imgs[0].save(out_path, save_all=True, append_images=imgs[1:],
                     duration=int(1000 / fps), loop=0)
    dlog = (f" depth-RMSE={depth['rmse_cm']:.1f}cm drift={depth['drift_cm']:.0f}cm"
            if depth is not None else "")
    print(f"[ok] {split:5s} {name} ep{ep}: cam={suf} arm_xyz={xyz} in-frame={in_frac*100:.0f}% "
          f"steps={len(run)} pred-vs-TRUE={step_rmse:.0f}px pred-vs-frozen={step_rmse_fr:.0f}px "
          f"label-corruption={label_off:.0f}px{dlog} -> {out_path.name}")
    return step_rmse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--dataset", help="a single task-leaf dir")
    g.add_argument("--root", help="a parent root; first --leaves leaves are used")
    ap.add_argument("--leaves", type=int, default=1)
    ap.add_argument("--episodes", type=int, nargs="*", default=None,
                    help="explicit episode indices; else --n-train + --n-test auto-pick")
    ap.add_argument("--n-train", type=int, default=2, help="auto: episodes from idx<200")
    ap.add_argument("--n-test", type=int, default=2, help="auto: episodes from idx>=200")
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--state-mode", default="real", choices=["real", "zeros"],
                    help="real = feed the proprio state the model trained with (shows "
                         "train-memorization vs test); zeros = deploy/eval mode")
    ap.add_argument("--fps", type=int, default=8)
    ap.add_argument("--max-frames", type=int, default=200)
    ap.add_argument("--with-depth", action="store_true",
                    help="append a synced depth (z) track below each frame: GT vs "
                         "integrated-pred camera-axis depth, with a dot moving right "
                         "in step with the gripper (camera_pixel_dz only)")
    ap.add_argument("--max-width", type=int, default=0,
                    help="downscale output GIF to this max width in px (0 = native)")
    ap.add_argument("--final-png", action="store_true",
                    help="write only the final frame with the complete GT/pred trajectory")
    ap.add_argument("--arm", default="auto", choices=["auto", "left", "right"],
                    help="which arm to track on dual-arm data: auto = most-in-frame "
                         "(default), left = xyz[0:3], right = xyz[10:13]")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default="canonical_action/out/viz_pred_gif")
    args = ap.parse_args()

    device = torch.device(args.device)
    model, meta = load_model(args.ckpt, device)
    print(f"[model] step={meta['step']} action_space={meta['action_space']} "
          f"unit_px={meta['unit_px']} img_size={meta['img_size']}")
    out_dir = Path(args.out)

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
            train_eps = [e for e in eps_sorted if e < 200][: args.n_train]
            test_eps = [e for e in eps_sorted if e >= 200][: args.n_test]
            chosen = train_eps + test_eps
            if not test_eps:
                print(f"[note] {os.path.basename(leaf)}: no ep>=200 (max ep={eps_sorted[-1]}), "
                      f"only train demos")
        for e in chosen:
            try:
                render_episode(model, meta, device, leaf, by_ep[e],
                               args.stride, out_dir, args.fps, args.max_frames,
                               state_mode=args.state_mode, with_depth=args.with_depth,
                               max_width=args.max_width, arm=args.arm,
                               final_png=args.final_png)
            except Exception as ex:
                print(f"[err] {os.path.basename(leaf)} ep{e}: {ex}")


if __name__ == "__main__":
    main()
