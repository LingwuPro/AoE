"""Shared camera-calibration helpers for the camera_pixel_dz action space.

Two projection fixes, verified offline in data/viz_traj_gif.py and now shared by the
training stream (video_dataset_fast) and the preprocessing (build_camera_scale):

1. ``scale_K_to_video`` — the stored intrinsics K are calibrated at the ORIGINAL
   capture resolution, but the LeRobot videos are downscaled copies, so K must be
   rescaled to the actual video size. Assuming a roughly centered principal point
   (true for DROID/AgiBot/LET) => sx = W/(2*cx), sy = H/(2*cy). For DROID this maps
   a 1280x720 K onto a 640x480 video; for already-native K it's a near no-op.

2. ``choose_ext_calib`` — pick the exterior camera + extrinsics direction whose EE
   projection lands IN-FRAME most of the time. The old picker took the first camera
   by candidate-list order and only checked "in front of camera" (z>0), which on
   multi-exterior datasets (DROID ext1/ext2) silently chose a camera that can't see
   the gripper.
"""

from __future__ import annotations

import glob
import json
import os

import numpy as np

from ..core import geometry as geo
from . import lerobot_data as lr


# --- kuavo (LET) frame conventions -------------------------------------------
# LET / leju_kuavo humanoid stores the per-arm cartesian xyz RELATIVE to the
# shoulder center, and its camera_extrinsics is a cam->world "link"-frame pose, so
# projecting needs: p_base = p + SHOULDER_CENTER ; p_cam = inv(E) @ p_base ;
# p_optical = R_LINK_TO_OPTICAL @ p_cam ; px = K @ p_optical. (Mirrors the dataset's
# own visualize_eef.py.) Other datasets (DROID/AgiBot) are already OpenCV world->cam
# with base-frame xyz and need none of this.
KUAVO_SHOULDER_CENTER = np.array([-0.0175, 0.0, 0.4245], dtype=np.float64)
_R_LINK_TO_OPTICAL = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], dtype=np.float64)


def _kuavo_world2cam(E: np.ndarray) -> np.ndarray:
    """world->cam(optical) for kuavo: R_LINK_TO_OPTICAL @ inv(E_cam_pose)."""
    M = np.eye(4)
    M[:3, :3] = _R_LINK_TO_OPTICAL
    return M @ geo.se3_inverse(np.asarray(E, dtype=np.float64).reshape(4, 4))


def robot_is_kuavo(path) -> bool:
    """True if the dataset's info.json robot_type is a leju/kuavo humanoid.
    ``path`` is the dataset dir (str or pathlib.Path)."""
    try:
        info = json.loads(open(os.path.join(str(path), "meta", "info.json")).read())
        return "kuavo" in str(info.get("robot_type", "")).lower()
    except Exception:
        return False


def scale_K_to_video(K: np.ndarray, H: int, W: int) -> np.ndarray:
    """Rescale K (calibrated at ~2cx x ~2cy) onto the actual (W x H) video.
    Assumes a roughly centered principal point."""
    K = np.asarray(K, dtype=np.float64).reshape(3, 3).copy()
    cx, cy = K[0, 2], K[1, 2]
    if cx <= 1 or cy <= 1:
        return K
    K[0, :] *= W / (2.0 * cx)
    K[1, :] *= H / (2.0 * cy)
    return K


def native_hw(task: "lr.TaskRef", cam: str) -> tuple[int, int] | None:
    """Native (H, W) of camera ``cam``'s video from info.json features, or None.

    ``cam`` may be the bare suffix ("ext2") or the full "observation.images.ext2".
    """
    key = cam if cam.startswith("observation.images.") else f"observation.images.{cam}"
    try:
        info = json.loads((task.path / "meta" / "info.json").read_text())
        sh = info["features"][key]["shape"]   # [H, W, 3]
        return int(sh[0]), int(sh[1])
    except Exception:
        return None


def _exterior_cam_suffixes(task: "lr.TaskRef") -> list[str]:
    """All exterior (non-wrist) camera suffixes that have BOTH a video dir and K/E
    columns declared. Suffix = name without the 'observation.images.' prefix."""
    try:
        info = json.loads((task.path / "meta" / "info.json").read_text())
        feats = info.get("features", {})
    except Exception:
        return []
    out = []
    for k in feats:
        if not k.startswith("camera_intrinsics."):
            continue
        suf = k.split("camera_intrinsics.")[-1]
        if any(w in suf.lower() for w in ("wrist", "hand", "eye_in_hand")):
            continue
        img = f"observation.images.{suf}"
        if img not in feats:
            continue
        if not glob.glob(str(task.path / "videos" / "chunk-*" / img)):
            continue
        out.append(suf)
    return out


def _project_all(K: np.ndarray, E: np.ndarray, P: np.ndarray):
    """P:(N,3) world -> uv:(N,2), z:(N,). Vectorized pinhole."""
    cam = (E @ np.c_[P, np.ones(len(P))].T)[:3]    # (3,N)
    z = cam[2]
    uvw = K @ cam
    uv = np.full((len(P), 2), np.nan)
    ok = z > 1e-6
    uv[ok] = (uvw[:2, ok] / z[ok]).T
    return uv, z


def episode_world2cam(parquet_path, k_col, e_col, H, W, P=None,
                      kuavo=False, transform=None, fixed_ke=None):
    """Per-episode (K_scaled, E_world2cam), or None.

    Exterior extrinsics are constant WITHIN an episode but vary BETWEEN episodes, so
    the projection used for the camera_pixel_dz label MUST read THIS episode's own
    K/E -- a frozen task-level K/E offsets the EE by 100-200px on DROID/AgiBot. This
    is the single source of truth shared by training (video_dataset_fast), held-out
    eval (lerobot_eval) and the viz, so the three can't diverge.

      * fixed_ke=(K,E): use this exact (already-scaled) base->cam pair, ignore the
        vendor columns. For xingzhi, whose vendor extrinsics is head_link->cam (wrong)
        and whose head is FIXED per dataset, so a PnP-recovered base->cam E is used
        verbatim (see data/xingzhi_calib.py). No per-episode read, no kuavo hook.
      * kuavo: compose R_LINK_TO_OPTICAL @ inv(E) (no direction search).
      * transform given ("extrinsics"/"inverse_extrinsics"): use that direction
        (resolved once per task by choose_ext_calib -- robust, many episodes).
      * transform None: pick the direction maximizing the in-frame fraction over P.
    """
    if fixed_ke is not None:
        Kf, Ef = fixed_ke
        return (np.asarray(Kf, float).reshape(3, 3), np.asarray(Ef, float).reshape(4, 4))
    ke = lr.read_episode_KE(parquet_path, k_col, e_col)
    if ke is None:
        return None
    K_raw, E_raw = ke
    K = scale_K_to_video(K_raw, H, W)
    if kuavo:
        return K, _kuavo_world2cam(E_raw)
    if transform is not None:
        return K, geo.resolve_world2cam(E_raw, transform)
    if P is None:
        return K, geo.resolve_world2cam(E_raw, "extrinsics")
    best = None
    for E_try in (geo.resolve_world2cam(E_raw, "extrinsics"),
                  geo.resolve_world2cam(E_raw, "inverse_extrinsics")):
        uv, z = _project_all(K, E_try, P)
        inb = ((uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H) & (z > 1e-6)).mean()
        if best is None or inb > best[0]:
            best = (inb, E_try)
    return K, best[1]


def choose_ext_calib(task: "lr.TaskRef", stride: int = 5, max_eps: int = 8):
    """Pick (ext_cam_full, K_scaled, E_world2cam, transform, in_frac, pos_offset) for
    the exterior camera whose EE projection lands in-frame most often, with K rescaled
    to the video resolution and the extrinsics direction chosen the same way. Returns
    None if no exterior camera has usable K/E.

    ``pos_offset`` (3,) is added to the EE world xyz before projecting -- nonzero only
    for kuavo/LET (shoulder-relative xyz). For kuavo the extrinsics is also composed as
    R_LINK_TO_OPTICAL @ inv(E) (no direct/inverse search). Mirrors the dataset's
    visualize_eef.py. Other datasets keep base-frame xyz + the direct/inverse search.
    """
    files = lr.episode_parquets(task)[:max_eps]
    if not files:
        return None
    kuavo = robot_is_kuavo(task.path)
    pos_offset = KUAVO_SHOULDER_CENTER if kuavo else np.zeros(3)
    n_arms = max(1, lr.cartesian_width(task) // 6)
    best = None  # (ext_full, K_scaled, E_eff, transform, in_frac, pos_offset)
    import pandas as pd
    for suf in _exterior_cam_suffixes(task):
        hw = native_hw(task, suf)
        if hw is None:
            continue
        H, W = hw
        k_col, e_col = f"camera_intrinsics.{suf}", f"camera_extrinsics.{suf}"
        K = E = None
        pts = []
        for f in files:
            ke = lr.read_episode_KE(f, k_col, e_col)
            if ke is None:
                continue
            K, E = ke
            try:
                cart = np.stack(pd.read_parquet(f, columns=[lr.CARTESIAN_KEY])
                                [lr.CARTESIAN_KEY].values).astype(np.float64)
            except Exception:
                continue
            for arm in range(n_arms):
                pts.append(cart[:: max(1, stride), arm * 6: arm * 6 + 3])
        if K is None or not pts:
            continue
        Ks = scale_K_to_video(K, H, W)
        P = np.concatenate(pts, 0) + pos_offset
        if kuavo:
            cands = [("kuavo_link_optical", _kuavo_world2cam(E))]
        else:
            cands = [("extrinsics", E), ("inverse_extrinsics", geo.se3_inverse(E))]
        bestdir = (-1.0, None, None)
        for transform, E_eff in cands:
            E_eff = E_eff if kuavo else geo.resolve_world2cam(E, transform)
            uv, z = _project_all(Ks, E_eff, P)
            inb = ((uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H) & (z > 1e-6)).mean()
            if inb > bestdir[0]:
                bestdir = (inb, E_eff, transform)
        if best is None or bestdir[0] > best[4]:
            best = (f"observation.images.{suf}", Ks, bestdir[1], bestdir[2], bestdir[0], pos_offset)
    return best


def _exterior_cam_suffixes_dir(ds_dir: str, feats: dict) -> list[str]:
    """Path-based variant of _exterior_cam_suffixes (held-out eval works on a raw
    dataset dir, not a TaskRef)."""
    out = []
    for k in feats:
        if not k.startswith("camera_intrinsics."):
            continue
        suf = k.split("camera_intrinsics.")[-1]
        if any(w in suf.lower() for w in ("wrist", "hand", "eye_in_hand")):
            continue
        if f"observation.images.{suf}" not in feats:
            continue
        if not glob.glob(os.path.join(ds_dir, "videos", "chunk-*", f"observation.images.{suf}")):
            continue
        out.append(suf)
    return out


def choose_ext_calib_dir(ds_dir: str, xyz: list[int], stride: int = 5,
                         max_eps: int = 8, state_col: str = "observation.state",
                         force_arm_xyz: list[int] | None = None):
    """Held-out-eval counterpart of choose_ext_calib, working on a dataset DIR.

    Picks (ext_full, K_scaled, E_world2cam, H, W, in_frac, xyz_best, pos_offset) for the
    exterior camera + ARM whose EE projection lands in-frame most often. ``pos_offset``
    and the kuavo link->optical extrinsics are applied for LET (see choose_ext_calib).
    Returns None if no exterior camera has usable K/E.

    force_arm_xyz: if given, restrict the arm candidate to exactly this xyz (e.g.
    [0,1,2]=left, [10,11,12]=right on AgiBot's 20-d dual-arm state) instead of
    auto-picking the most-in-frame arm. The best EXTERIOR CAMERA is still chosen for
    that fixed arm.
    """
    import pandas as pd
    try:
        feats = json.load(open(os.path.join(ds_dir, "meta", "info.json")))["features"]
    except Exception:
        return None
    parquets = sorted(glob.glob(os.path.join(ds_dir, "data", "chunk-*", "episode_*.parquet")))[:max_eps]
    if not parquets:
        return None
    kuavo = robot_is_kuavo(ds_dir)
    pos_offset = KUAVO_SHOULDER_CENTER if kuavo else np.zeros(3)
    # arm xyz candidates: the given (default/left), plus right-arm [10,11,12] when the
    # state is the 20-d dual-arm layout (per-arm = xyz3+rot6d6+grip1).
    if force_arm_xyz is not None:
        arm_xyzs = [list(force_arm_xyz)]
    else:
        arm_xyzs = [list(xyz)]
        try:
            sdim = int(feats[state_col]["shape"][0])
        except Exception:
            sdim = 0
        if sdim >= 13 and list(xyz) != [10, 11, 12]:
            arm_xyzs.append([10, 11, 12])

    best = None  # (ext_full, K_scaled, E_eff, H, W, in_frac, xyz_best, pos_offset)
    for suf in _exterior_cam_suffixes_dir(ds_dir, feats):
        try:
            sh = feats[f"observation.images.{suf}"]["shape"]
            H, W = int(sh[0]), int(sh[1])
        except Exception:
            continue
        k_col, e_col = f"camera_intrinsics.{suf}", f"camera_extrinsics.{suf}"
        K = E = None
        states = []
        for pq in parquets:
            try:
                df = pd.read_parquet(pq, columns=[state_col, k_col, e_col])
            except Exception:
                continue
            if k_col not in df.columns or len(df) == 0:
                continue
            Kt = np.asarray(df[k_col].iloc[0], dtype=np.float64).reshape(3, 3)
            Et = np.asarray(df[e_col].iloc[0], dtype=np.float64).reshape(4, 4)
            if not (np.all(np.isfinite(Kt)) and np.all(np.isfinite(Et))) or abs(Kt[0, 0]) <= 10:
                continue
            K, E = Kt, Et
            states.append(np.stack(df[state_col].values).astype(np.float64)[:: max(1, stride)])
        if K is None or not states:
            continue
        Ks = scale_K_to_video(K, H, W)
        S = np.concatenate(states, 0)
        if kuavo:
            cands = [("kuavo_link_optical", _kuavo_world2cam(E))]
        else:
            cands = [("extrinsics", geo.resolve_world2cam(E, "extrinsics")),
                     ("inverse_extrinsics", geo.resolve_world2cam(E, "inverse_extrinsics"))]
        for axyz in arm_xyzs:
            P = S[:, axyz] + pos_offset
            for _transform, E_eff in cands:
                uv, z = _project_all(Ks, E_eff, P)
                inb = ((uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H) & (z > 1e-6)).mean()
                if best is None or inb > best[5]:
                    best = (f"observation.images.{suf}", Ks, E_eff, H, W, inb, list(axyz), pos_offset)
    return best
