"""Evaluation helpers for LeRobot episodes stored in the raw dataset format.

These have no ``observation.state.cartesian_position`` key; instead the end-effector
xyz lives in ``observation.state`` (indices from meta/modality.json, default 0:3).
Ground-truth translation delta over a stride window is the eef position difference
``state[t1, xyz] - state[t0, xyz]`` (meters) — verified on libero (action[:3] is a
scaled command, not metric, so we use the state diff).

Metric (meters), mirroring the downstream "new task: reposition + align" workflow:
  * RMSE-A (single isotropic scale): ``pred_norm * scale_iso`` vs ``gt_phys``, where
    scale_iso = median(||gt_phys||) per dataset (source self-scale, since a brand-new
    dataset has no trained scale_s).
  * RMSE-B (aligned): per dataset fit ``gt_phys ≈ S·R·pred_norm`` (anisotropic
    Procrustes, core.calibrate) and score the residual.

The model gets zeros for the 9-d proprio state (cross-embodiment: no canonical
proprio), so the prediction is image-driven — exactly the new-env deployment case.
"""

from __future__ import annotations

import glob
import json
import os
from dataclasses import dataclass

import numpy as np
import torch

from ..core.calibrate import calibrate_anisotropic, observability_rank
from .video_dataset_fast import _pyav_decode_needed, _to_hwc_u8, WRIST_CANDIDATES
from . import calib_utils as cu

# exterior / wrist camera name priority for raw LeRobot datasets.
_EXT_CANDS = ["observation.images.image", "observation.images.image_0",
             "observation.images.cam_high", "observation.images.agentview_rgb",
             "observation.images.front", "observation.images.image_1",
             "observation.images.head", "observation.images.exterior_image_1_left"]
_WRIST_CANDS = ["observation.images.wrist_image", "observation.images.cam_left_wrist",
                "observation.images.wrist", "observation.images.hand_image",
                "observation.images.cam_right_wrist", "observation.images.eye_in_hand_rgb"]

_IMG_KEYS = ("ext_start", "ext_end", "wrist_start", "wrist_end")


@dataclass
class LeRobotEvalCache:
    ext_start: torch.Tensor   # (N,H,W,3) uint8
    ext_end: torch.Tensor
    wrist_start: torch.Tensor
    wrist_end: torch.Tensor
    gt_phys: torch.Tensor     # (N,3) float32, physical eef-xyz delta (meters)
    scale_iso: torch.Tensor   # (N,)  float32, per-dataset isotropic scale
    dataset: list             # length N
    gt_uvz: torch.Tensor | None = None   # (N,3) camera-frame (du,dv,dz_norm) GT, or None
    has_uvz: torch.Tensor | None = None  # (N,) bool, whether gt_uvz is valid for that sample
    arm_slot: torch.Tensor | None = None # (N,) long, dual: action slot (0/1) this GT arm maps to

    def __len__(self):
        return self.gt_phys.shape[0]


def _find_lerobot_datasets(root: str, max_depth: int = 3) -> list[str]:
    """Find LeRobot dataset dirs (those with meta/info.json) under root.

    Bounded-depth scan that does NOT descend into a dataset's own data/ or videos/
    subtrees (or below a dir that already IS a dataset). The old recursive
    glob('**/meta/info.json') walked millions of per-episode parquet/mp4 files under
    the full training roots (AgiBot-all ~180k episodes) -> minutes-to-hours of stat()
    on dolphinfs, which looked like a hang at "building held-out eval set".
    """
    found = []

    def walk(d: str, depth: int):
        if os.path.isfile(os.path.join(d, "meta", "info.json")):
            found.append(d)
            return                        # a dataset leaf -> don't descend further
        if depth >= max_depth:
            return
        try:
            entries = os.scandir(d)
        except OSError:
            return
        for e in entries:
            if e.is_dir(follow_symlinks=False) and e.name not in ("data", "videos", "meta", "images"):
                walk(e.path, depth + 1)

    walk(root, 0)
    return sorted(found)


def _state_xyz_idx(ds_dir: str) -> list[int] | None:
    """eef xyz indices in observation.state, or None if the state has no cartesian
    x/y/z (e.g. joint-space datasets like RoboTwin — we can't recover eef position
    without forward kinematics, so those are skipped).

    Primary source is meta/modality.json (raw LeRobot datasets). The ``-all-aligned``
    format has no modality.json but exposes observation.state.cartesian_position and
    concatenates cartesian xyz at the front of observation.state (single/left arm),
    so we fall back to the info.json feature schema for those."""
    mp = os.path.join(ds_dir, "meta", "modality.json")
    try:
        st = json.load(open(mp))["state"]
        if all(k in st for k in ("x", "y", "z")):
            return [st["x"]["start"], st["y"]["start"], st["z"]["start"]]
    except Exception:
        pass
    # fallback: derive xyz from the info.json feature schema (-all-aligned format).
    try:
        feats = json.load(open(os.path.join(ds_dir, "meta", "info.json")))["features"]
    except Exception:
        return None
    state = feats.get("observation.state")
    if state is not None:
        names = state.get("names")
        axes = names.get("axes") if isinstance(names, dict) else names if isinstance(names, list) else None
        if axes:
            def _find(c):
                for cand in (c, c + "_left"):
                    if cand in axes:
                        return axes.index(cand)
                return None
            ixyz = [_find("x"), _find("y"), _find("z")]
            if None not in ixyz:
                return ixyz
    # no concatenated observation.state (or no usable names): rely on the aligned-format
    # convention with split columns (e.g. libero) -- cartesian xyz at 0:3.
    if "observation.state.cartesian_position" in feats:
        return [0, 1, 2]
    return None


def _pick_cams(feats: dict) -> tuple[str | None, str | None]:
    imgs = [k for k in feats if k.startswith("observation.images")]
    ext = next((c for c in _EXT_CANDS if c in imgs), None)
    wrist = next((c for c in _WRIST_CANDS if c in imgs), None)
    if ext is None:  # no known exterior name -> take any non-wrist image
        ext = next((k for k in imgs if k not in _WRIST_CANDS), imgs[0] if imgs else None)
    if wrist is None:  # single-cam dataset: reuse exterior as wrist
        wrist = ext
    return ext, wrist


def _video(ds_dir: str, cam: str, ep: int) -> str | None:
    hits = glob.glob(os.path.join(ds_dir, "videos", "chunk-*", cam, f"episode_{ep:06d}.mp4"))
    return hits[0] if hits else None


def _resolve_eval_ke(ds_dir, k_col, e_col, xyz, stride, max_eps=8):
    """Read exterior K/E from the first usable episode parquet and pick the
    extrinsics/inverse transform that puts EE points in front of the camera.
    Returns (K(3,3), E_world2cam(4,4)) or None."""
    import pandas as pd
    from ..core import geometry as geo
    parquets = sorted(glob.glob(os.path.join(ds_dir, "data", "chunk-*", "episode_*.parquet")))[:max_eps]
    direct_ok = inverse_ok = 0
    K = E = None
    for pq in parquets:
        try:
            df = pd.read_parquet(pq, columns=["observation.state", k_col, e_col])
        except Exception:
            continue
        if k_col not in df.columns or e_col not in df.columns or len(df) == 0:
            continue
        Kt = np.asarray(df[k_col].iloc[0], dtype=np.float64).reshape(3, 3)
        Et = np.asarray(df[e_col].iloc[0], dtype=np.float64).reshape(4, 4)
        if not (np.all(np.isfinite(Kt)) and np.all(np.isfinite(Et))) or abs(Kt[0, 0]) <= 10:
            continue
        K, E = Kt, Et
        state = np.stack(df["observation.state"].values).astype(np.float64)
        idx = np.arange(0, len(state) - stride, stride)
        pts = state[idx][:, xyz]
        for transform, E_try in (("d", E), ("i", geo.se3_inverse(E))):
            z = (E_try @ np.concatenate([pts, np.ones((len(pts), 1))], axis=1).T).T[:, 2]
            ok = int(np.sum(z > 1e-4))
            if transform == "d":
                direct_ok += ok
            else:
                inverse_ok += ok
        break
    if K is None:
        return None
    E_eff = E if direct_ok >= inverse_ok else geo.se3_inverse(E)
    return K, E_eff


def build_lerobot_eval(roots, total_samples=512, stride=5, max_episodes=8,
                       img_hw=(224, 224), seed=0,
                       action_space="base_delta_m", unit_px=80.0, z_scale_coef=1.0
                       ) -> LeRobotEvalCache:
    """Decode a fixed eval set spread across all raw LeRobot datasets under ``roots``.

    Run on rank 0. Each discovered dataset contributes ~total_samples/num_datasets
    samples; GT dp = eef-xyz state difference over ``stride``.

    When action_space=="camera_pixel_dz", also compute the camera-frame (du,dv,dz_norm)
    GT (口径2) for datasets that have exterior K/E; samples lacking K/E get has_uvz=False.
    """
    import pandas as pd
    from ..core import geometry as geo
    camera_absuv = action_space in ("camera_pixel_absuv_dz", "camera_pixel_absuv_dz_dual")
    camera = action_space == "camera_pixel_dz" or camera_absuv

    found = []
    for r in roots:
        found.extend(_find_lerobot_datasets(r))
    if not found:
        raise RuntimeError(f"no LeRobot datasets (meta/info.json) under {roots}")
    # keep only datasets whose state has cartesian eef xyz (skip joint-space ones).
    usable = [(d, _state_xyz_idx(d)) for d in found]
    skipped = [os.path.basename(d) for d, xyz in usable if xyz is None]
    usable = [(d, xyz) for d, xyz in usable if xyz is not None]
    if skipped:
        print(f"[lerobot_eval] skipped {len(skipped)} non-cartesian (joint-space) "
              f"dataset(s), e.g. {skipped[:3]}", flush=True)
    if not usable:
        raise RuntimeError("no cartesian-eef LeRobot datasets found for eval")
    # Cap how many datasets we PROBE. Each dataset costs a choose_ext_calib_dir (reads
    # ~8 parquets) + sample decode; over the full training roots there are 100s of
    # datasets, and with total_samples//len(usable) collapsing to quota=1 the build
    # would probe ALL of them -> minutes of dolphinfs reads at every (re)launch, which
    # looked like a hang at "building held-out eval set". Pull a few samples from a
    # bounded, seeded-random subset instead (reproducible across resumes), then stop.
    import random as _rnd
    _rnd.Random(seed).shuffle(usable)
    per_ds = 8
    n_ds = min(len(usable), max(12, -(-total_samples // per_ds)))   # ceil
    usable = usable[:n_ds]
    quota = max(1, -(-total_samples // n_ds))                       # ceil

    cols = {k: [] for k in _IMG_KEYS}
    gts, ds_tags = [], []
    uvzs, uvz_ok = [], []      # camera-frame GT (du,dv,dz_norm) + validity, when camera mode
    slots = []                 # dual: which action slot (0=left,1=right) this GT arm maps to
    for ds_dir, xyz in usable:
        name = os.path.basename(ds_dir)
        try:
            feats = json.load(open(os.path.join(ds_dir, "meta", "info.json")))["features"]
        except Exception:
            continue
        ext_cam, wr_cam = _pick_cams(feats)
        if ext_cam is None:
            continue
        # resolve exterior K/E + extrinsics ambiguity once per dataset (camera mode),
        # MIRRORING the training stream: rescale K to the video resolution, pick the
        # in-frame-best exterior camera + direction (calib_utils.choose_ext_calib_dir),
        # and (below) drop out-of-frame frames. Keeps eval GT consistent with the
        # camera_pixel_dz labels the model is trained on.
        cam_cols = None        # (k_col, e_col) for per-episode K/E reads
        kuavo = False
        H_ds = W_ds = None
        pos_off = np.zeros(3)
        have_calib = False
        ds_slot = 0            # dual: action slot this dataset's GT arm maps to (left default)
        if camera:
            cc = cu.choose_ext_calib_dir(ds_dir, xyz, stride)
            if cc is not None:
                ext_full, _Kfrozen, _Efrozen, H_ds, W_ds, _in_frac, xyz_best, pos_off = cc
                ext_cam = ext_full
                xyz = xyz_best          # follow the in-frame-best arm (dual-arm: right)
                # wrist for THIS arm, using the SAME per-arm candidate list as training
                # (_pick_cams' generic list misses hand_left/right + cam_l/r -> it would
                # wrongly feed the exterior as the wrist for AgiBot/LET).
                arm = 1 if list(xyz_best) == [10, 11, 12] else 0
                ds_slot = arm           # dual eval scores this slot for this dataset
                wr_cam = next((c for c in WRIST_CANDIDATES[arm] if c in feats), ext_full)
                suf = ext_full.split("observation.images.")[-1]
                cam_cols = (f"camera_intrinsics.{suf}", f"camera_extrinsics.{suf}")
                kuavo = cu.robot_is_kuavo(ds_dir)
                have_calib = True
        parquets = sorted(glob.glob(os.path.join(ds_dir, "data", "chunk-*", "episode_*.parquet")))
        got = 0
        for pq in parquets[:max_episodes]:
            if got >= quota:
                break
            ep = int(os.path.basename(pq).split("_")[-1].split(".")[0])
            ext_path, wr_path = _video(ds_dir, ext_cam, ep), _video(ds_dir, wr_cam, ep)
            if ext_path is None or wr_path is None:
                continue
            try:
                df = pd.read_parquet(pq, columns=["observation.state"])
                state = np.stack(df["observation.state"].values).astype(np.float64)
                T = len(state)
                ts0 = list(range(0, T - stride, stride))
                if not ts0:
                    continue
                # THIS episode's own K/E (extrinsics vary per episode); frozen task-
                # level K/E would offset the EE 100-200px and corrupt the GT (du,dv).
                K_ep = E_ep = None
                if have_calib:
                    ke = cu.episode_world2cam(pq, cam_cols[0], cam_cols[1], H_ds, W_ds,
                                              P=state[:, xyz] + pos_off, kuavo=kuavo)
                    if ke is not None:
                        K_ep, E_ep = ke
                need = set(ts0) | {t + stride for t in ts0}
                ext_f = _pyav_decode_needed(ext_path, need, img_hw)
                wr_f = ext_f if wr_cam == ext_cam else _pyav_decode_needed(wr_path, need, img_hw)
                for t in ts0:
                    t1 = t + stride
                    if not all(i in ext_f and i in wr_f for i in (t, t1)):
                        continue
                    cols["ext_start"].append(_to_hwc_u8(ext_f[t]))
                    cols["ext_end"].append(_to_hwc_u8(ext_f[t1]))
                    cols["wrist_start"].append(_to_hwc_u8(wr_f[t]))
                    cols["wrist_end"].append(_to_hwc_u8(wr_f[t1]))
                    gts.append((state[t1, xyz] - state[t, xyz]).astype(np.float32))
                    ds_tags.append(name)
                    slots.append(ds_slot)
                    if camera:
                        if K_ep is not None:
                            try:
                                p_s, p_e = state[t, xyz] + pos_off, state[t1, xyz] + pos_off
                                (u_s, v_s), z_s = geo.project_point(K_ep, E_ep, p_s)
                                (u_e, v_e), z_e = geo.project_point(K_ep, E_ep, p_e)
                                # drop out-of-frame pairs (BOTH endpoints must be inside
                                # the image), matching the training in-frame filter.
                                in_frame = (
                                    z_s > 1e-6 and z_e > 1e-6
                                    and 0 <= u_s < W_ds and 0 <= v_s < H_ds
                                    and 0 <= u_e < W_ds and 0 <= v_e < H_ds
                                )
                                if in_frame:
                                    f_eff = float(np.sqrt(abs(K_ep[0, 0] * K_ep[1, 1])))
                                    z_ref = 0.5 * (z_s + z_e)
                                    dz = (z_e - z_s) * (f_eff / z_ref) / unit_px * z_scale_coef
                                    if camera_absuv:
                                        # absolute normalized uv of both endpoints + rel dz
                                        us_n, vs_n = geo._norm_uv(u_s, v_s, W_ds, H_ds)
                                        ue_n, ve_n = geo._norm_uv(u_e, v_e, W_ds, H_ds)
                                        uvzs.append(np.array(
                                            [us_n, vs_n, ue_n, ve_n, dz], dtype=np.float32))
                                    else:
                                        uvzs.append(np.array([
                                            (u_e - u_s) / unit_px,
                                            (v_e - v_s) / unit_px,
                                            dz,
                                        ], dtype=np.float32))
                                    uvz_ok.append(True)
                                else:
                                    z = 5 if camera_absuv else 3
                                    uvzs.append(np.zeros(z, np.float32)); uvz_ok.append(False)
                            except Exception:
                                z = 5 if camera_absuv else 3
                                uvzs.append(np.zeros(z, np.float32)); uvz_ok.append(False)
                        else:
                            z = 5 if camera_absuv else 3
                            uvzs.append(np.zeros(z, np.float32)); uvz_ok.append(False)
                    got += 1
                    if got >= quota:
                        break
            except Exception:
                continue
        if len(gts) >= total_samples:
            break

    if not gts:
        raise RuntimeError("raw LeRobot eval set is empty; check --eval-roots")

    gt_phys = np.stack(gts)                                   # (N,3) meters
    # per-dataset isotropic scale = median ||dp|| (source self-scale).
    ds_arr = np.array(ds_tags)
    scale_iso = np.ones(len(gts), dtype=np.float32)
    for name in set(ds_tags):
        m = ds_arr == name
        s = float(np.quantile(np.linalg.norm(gt_phys[m], axis=1), 0.5))
        scale_iso[m] = s if s > 1e-9 else 1.0

    return LeRobotEvalCache(
        ext_start=torch.stack(cols["ext_start"]),
        ext_end=torch.stack(cols["ext_end"]),
        wrist_start=torch.stack(cols["wrist_start"]),
        wrist_end=torch.stack(cols["wrist_end"]),
        gt_phys=torch.from_numpy(gt_phys),
        scale_iso=torch.from_numpy(scale_iso),
        dataset=ds_tags,
        gt_uvz=(torch.from_numpy(np.stack(uvzs)) if camera and uvzs else None),
        has_uvz=(torch.tensor(uvz_ok, dtype=torch.bool) if camera and uvz_ok else None),
        arm_slot=(torch.tensor(slots, dtype=torch.long) if camera_absuv and slots else None),
    )


def _imgs_to_chw(u8: torch.Tensor, device) -> torch.Tensor:
    return u8.to(device).permute(0, 3, 1, 2).contiguous().float().div_(255.0)


@torch.no_grad()
def run_lerobot_eval(raw_model, cache: LeRobotEvalCache, device, step: int,
                     batch_size: int = 128, action_space: str = "base_delta_m") -> dict:
    """Predict on the raw held-out set (zeros proprio) and return RMSE metrics (m).

    camera_pixel_dz: the model outputs (du,dv,dz_norm); the "align" metric fits the
    constant inverse Jacobian J_inv to physical GT (口径1). RMSE-A (scale denorm) is
    not meaningful there, so it mirrors the J_inv residual.
    """
    was_training = raw_model.training
    raw_model.eval()
    dual = action_space == "camera_pixel_absuv_dz_dual"
    absuv = action_space == "camera_pixel_absuv_dz" or dual
    ncol = 5 if absuv else 3
    preds = []
    n = len(cache)
    for i in range(0, n, batch_size):
        sl = slice(i, i + batch_size)
        es = _imgs_to_chw(cache.ext_start[sl], device)
        ee = _imgs_to_chw(cache.ext_end[sl], device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=es.is_cuda and torch.cuda.is_bf16_supported()):
            if dual:
                # 2 exterior views, 18-d zeros proprio; output (B,2,12). Each held-out
                # GT follows ONE arm (the in-frame-best one, recorded per sample in
                # cache.arm_slot: 0=left, 1=right) -> score THAT slot, not always left.
                st = torch.zeros(es.shape[0], 18, device=device)
                if hasattr(raw_model, "predict"):
                    out = raw_model.predict(es, ee, state=st)
                else:
                    from aoe_idm.inference import sample_canonical_action
                    out = sample_canonical_action(raw_model, es, ee, st, seed=i)
                if cache.arm_slot is not None:
                    sl_idx = cache.arm_slot[sl].to(device).view(-1, 1, 1).expand(-1, 1, ncol)
                    chosen = torch.gather(out[:, :, :ncol], 1, sl_idx)[:, 0]  # (B,ncol)
                    preds.append(chosen.float().cpu().numpy())
                else:
                    preds.append(out[:, 0, :ncol].float().cpu().numpy())
            else:
                ws = _imgs_to_chw(cache.wrist_start[sl], device)
                we = _imgs_to_chw(cache.wrist_end[sl], device)
                st = torch.zeros(es.shape[0], 9, device=device)   # cross-embodiment
                out = raw_model.predict(es, ee, ws, we, state=st)  # (B,1,A)
                preds.append(out[:, 0, :ncol].float().cpu().numpy())
    if was_training:
        raw_model.train()

    pred = np.concatenate(preds, axis=0)                  # (N,ncol)
    gt = cache.gt_phys.numpy()                            # (N,3) meters
    scale = cache.scale_iso.numpy()                       # (N,)
    ds = np.array(cache.dataset)

    if absuv:
        # absuv: dims [us,vs,ue,ve,dz] (normalized). Report (1) absolute-uv RMSE and
        # (2) the DERIVED per-step delta RMSE = (ue-us, ve-vs, dz), the quantity that
        # matters for trajectory reconstruction. Both dimensionless; in-frame only.
        valid = (cache.has_uvz.numpy() if cache.has_uvz is not None
                 else np.zeros(n, bool))
        guvz = cache.gt_uvz.numpy() if cache.gt_uvz is not None else np.zeros((n, 5), np.float32)
        rmse_abs = rmse_del = None
        rmse_del_xyz = None
        if valid.any():
            p, g = pred[valid], guvz[valid]
            da = p - g                                    # abs-uv (+dz) error, 5-d
            rmse_abs = float(np.sqrt(np.mean(np.sum(da[:, :4] ** 2, axis=1))))
            # derived delta: (ue-us, ve-vs, dz)
            pd_ = np.stack([p[:, 2] - p[:, 0], p[:, 3] - p[:, 1], p[:, 4]], axis=1)
            gd_ = np.stack([g[:, 2] - g[:, 0], g[:, 3] - g[:, 1], g[:, 4]], axis=1)
            dd = pd_ - gd_
            rmse_del = float(np.sqrt(np.mean(np.sum(dd * dd, axis=1))))
            rmse_del_xyz = [float(np.sqrt(np.mean(dd[:, k] ** 2))) for k in range(3)]
        dz_var = float(np.var(pred[valid, 4])) if valid.any() else 0.0
        return {
            "step": step, "n": int(n), "n_uvz": int(valid.sum()), "action_space": action_space,
            "rmse_absuv": rmse_abs,                  # absolute normalized uv (both endpoints)
            "rmse_obs_uvz": rmse_del,                # DERIVED (du,dv,dz) -- comparable to camera_pixel_dz
            "rmse_obs_uvz_xyz": rmse_del_xyz,
            "rmse_Jinv_phys_m": None,
            "dz_var": dz_var,
            # ---- legacy keys for the train.py logger ----
            "rmse_scale_overall": rmse_del if rmse_del is not None else 0.0,
            "rmse_scale_xyz": (rmse_del_xyz if rmse_del_xyz is not None else [0.0, 0.0, dz_var]),
            "rmse_align_overall": rmse_abs,
        }

    camera = action_space == "camera_pixel_dz"

    if camera:
        # 口径2 (primary): direct error in the camera (du,dv,dz_norm) label space —
        # what the model actually regresses, no J_inv fit needed.
        rmse_obs = rmse_obs_xyz = None
        valid = np.ones(n, dtype=bool)
        if cache.gt_uvz is not None and cache.has_uvz is not None:
            valid = cache.has_uvz.numpy()
            if valid.any():
                guvz = cache.gt_uvz.numpy()[valid]
                puvz = pred[valid]
                d = puvz - guvz
                rmse_obs = float(np.sqrt(np.mean(np.sum(d * d, axis=1))))
                rmse_obs_xyz = [float(np.sqrt(np.mean(d[:, k] ** 2))) for k in range(3)]
        # 口径1 (secondary): fit constant inverse Jacobian (du,dv,dz_norm)->physical Δp.
        # Use the same in-frame samples as the camera-space label metric. Out-of-frame
        # pairs are outside the camera_pixel_dz training distribution and would bias
        # this physical diagnostic.
        from ..core.calibrate import calibrate_jacobian
        align_sq, rmse_b_by_ds = [], {}
        for name in sorted(set(cache.dataset)):
            m = (ds == name) & valid
            pm, pr = pred[m], gt[m]
            if pm.shape[0] < 4 or observability_rank(pm) < 3:
                rmse_b_by_ds[name] = None
                continue
            J_inv, _resid, _cond = calibrate_jacobian(pm, pr, check_rank=False)
            resid = pr - (J_inv @ pm.T).T
            gsq = np.sum(resid * resid, axis=1)
            rmse_b_by_ds[name] = float(np.sqrt(np.mean(gsq)))
            align_sq.append(gsq)
        rmse_b = float(np.sqrt(np.mean(np.concatenate(align_sq)))) if align_sq else None
        dz_var = float(np.var(pred[:, 2]))
        # train.py logger reads rmse_scale_xyz (3 vals) + rmse_align_overall; map the
        # uvz direct error into those slots so the curve shows the camera-space metric.
        return {
            "step": step, "n": int(n), "n_uvz": int(valid.sum()), "action_space": action_space,
            "rmse_obs_uvz": rmse_obs,                 # 口径2: dimensionless (du,dv,dz)
            "rmse_obs_uvz_xyz": rmse_obs_xyz,
            "rmse_Jinv_phys_m": rmse_b,               # 口径1: physical meters via J_inv
            "rmse_Jinv_by_ds": rmse_b_by_ds,
            "dz_var": dz_var,
            # ---- legacy keys for the train.py logger ----
            "rmse_scale_overall": rmse_obs if rmse_obs is not None else 0.0,
            "rmse_scale_xyz": (rmse_obs_xyz if rmse_obs_xyz is not None else [0.0, 0.0, dz_var]),
            "rmse_align_overall": rmse_b,
            "rmse_align_by_ds": rmse_b_by_ds,
        }

    # ---- RMSE-A: single isotropic scale (no frame correction) ------------- #
    d = pred * scale[:, None] - gt
    sq = np.sum(d * d, axis=1)
    rmse_a = float(np.sqrt(np.mean(sq)))
    rmse_a_xyz = [float(np.sqrt(np.mean(d[:, k] ** 2))) for k in range(3)]
    rmse_a_by_ds = {name: float(np.sqrt(np.mean(sq[ds == name])))
                    for name in sorted(set(cache.dataset))}

    # ---- RMSE-B: per-dataset anisotropic alignment, then residual --------- #
    align_sq, rmse_b_by_ds = [], {}
    for name in sorted(set(cache.dataset)):
        m = ds == name
        pm, pr = pred[m], gt[m]
        if pm.shape[0] < 4 or observability_rank(pm) < 3:
            rmse_b_by_ds[name] = None
            continue
        res = calibrate_anisotropic(pm, pr, check_rank=False)
        resid = pr - (res.S @ res.R @ pm.T).T
        gsq = np.sum(resid * resid, axis=1)
        rmse_b_by_ds[name] = float(np.sqrt(np.mean(gsq)))
        align_sq.append(gsq)
    rmse_b = float(np.sqrt(np.mean(np.concatenate(align_sq)))) if align_sq else None

    return {
        "step": step, "n": int(n),
        "rmse_scale_overall": rmse_a,
        "rmse_scale_xyz": rmse_a_xyz,
        "rmse_scale_by_ds": rmse_a_by_ds,
        "rmse_align_overall": rmse_b,
        "rmse_align_by_ds": rmse_b_by_ds,
    }
