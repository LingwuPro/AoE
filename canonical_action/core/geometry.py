"""Geometry core for the Canonical Action Pipeline.

Implements SE(3) helpers, the continuous 6D rotation representation (Zhou et al.
CVPR'19, spec §3) and the base-frame delta forward/inverse maps (spec §2).

All functions are pure numpy, batched on the leading axis where it makes sense,
and written so that ``decode(encode(R)) == R`` and the deploy reverse map is the
exact inverse of the train forward map (spec §6 gold-standard test).

Conventions (spec §1, §2):
    * base-frame delta (NOT body-frame).
    * translation increment:  dp = p_{t+1} - p_t
    * rotation increment (left-mul):  dR = R_{t+1} @ R_t^T   <=>  R_{t+1} = dR @ R_t
    * AoE per arm: [ us | vs | ue | ve | dz | rot6d(dR)(6) | gripper ]
    * legacy vector layout (R^10):  [ dp(3) | rot6d(dR)(6) | gripper(1) ]
"""

from __future__ import annotations

import numpy as np

ACTION_DIM = 10
DIM_LAYOUT = ["dpx", "dpy", "dpz", "r6_0", "r6_1", "r6_2", "r6_3", "r6_4", "r6_5", "grip"]
# Camera-observation label space (action_space="camera_pixel_dz"): the first three
# dims are (du, dv, dz_norm) in the exterior camera's image-equalized frame instead
# of (dpx, dpy, dpz) base-frame meters. Rotation/gripper unchanged.
DIM_LAYOUT_CAMERA = ["du", "dv", "dz", "r6_0", "r6_1", "r6_2", "r6_3", "r6_4", "r6_5", "grip"]

# ABSOLUTE-uv label space (action_space="camera_pixel_absuv_dz"): instead of the
# RELATIVE (du,dv) pixel delta, predict the ABSOLUTE normalized gripper pixel of
# BOTH endpoints (u_s,v_s,u_e,v_e), each in [-1,1] via (2*u/W-1, 2*v/H-1). Depth
# stays RELATIVE (dz_norm, same formula/units as camera_pixel_dz); rotation+gripper
# unchanged. -> 12-d. Deriving the pixel delta as (u_e-u_s, v_e-v_s) re-anchors every
# step on an observation, so open-loop trajectory reconstruction never accumulates
# the per-step error that the relative-delta space drifts on.
ACTION_DIM_ABSUV = 12
DIM_LAYOUT_ABSUV = ["us", "vs", "ue", "ve", "dz",
                    "r6_0", "r6_1", "r6_2", "r6_3", "r6_4", "r6_5", "grip"]

# DUAL-ARM absolute-uv label space (action_space="camera_pixel_absuv_dz_dual"):
# predict BOTH arms in one shot as [left 12-d absuv | right 12-d absuv] = 24-d. arm0
# (cartesian slice 0:6) is the LEFT slot, arm1 (slice 6:12, or 10:13 xyz on some
# dual-arm sources) the RIGHT slot. The model carries the two arms on the action
# expert's TOKEN axis (action_horizon=2, action_dim=12 per token), so this 24-d width
# is only the data-side concat; cfg.action_dim stays 12. A per-arm validity mask (2,)
# rides alongside (single-arm data copies its one arm into BOTH slots, mask [1,1];
# dual-arm masks an arm that is out of frame for a given pair).
NUM_ARMS_DUAL = 2
ACTION_DIM_ABSUV_DUAL = 24
DIM_LAYOUT_ABSUV_DUAL = [f"L_{n}" for n in DIM_LAYOUT_ABSUV] + [f"R_{n}" for n in DIM_LAYOUT_ABSUV]


def action_dim_for(action_space: str) -> int:
    """Per-(arm-)token action width. Both absuv spaces use the 12-d per-arm token; the
    dual space stacks two such tokens on the horizon axis, so the token dim is still 12.
    base/camera = 10."""
    return ACTION_DIM_ABSUV if action_space in (
        "camera_pixel_absuv_dz", "camera_pixel_absuv_dz_dual") else ACTION_DIM


def action_horizon_for(action_space: str) -> int:
    """Number of action tokens (=arms). Dual absuv predicts 2 arms in one forward; all
    other spaces are a single delta token."""
    return NUM_ARMS_DUAL if action_space == "camera_pixel_absuv_dz_dual" else 1


# --------------------------------------------------------------------------- #
# SE(3) helpers (spec §1.2)
# --------------------------------------------------------------------------- #
def make_se3(R: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Assemble a 4x4 homogeneous transform from R (3x3) and p (3,)."""
    R = np.asarray(R, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64).reshape(3)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = p
    return T


def se3_inverse(T: np.ndarray) -> np.ndarray:
    """Inverse of a homogeneous transform:  [R^T, -R^T p; 0, 1]."""
    R = T[:3, :3]
    p = T[:3, 3]
    Ti = np.eye(4, dtype=np.float64)
    Ti[:3, :3] = R.T
    Ti[:3, 3] = -R.T @ p
    return Ti


def split_se3(T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (R, p) from a 4x4 transform."""
    return T[:3, :3].copy(), T[:3, 3].copy()


def is_rotation(R: np.ndarray, atol: float = 1e-6) -> bool:
    """Check R in SO(3): orthonormal columns and det = +1."""
    R = np.asarray(R, dtype=np.float64)
    ortho = np.allclose(R.T @ R, np.eye(3), atol=atol)
    return bool(ortho and abs(np.linalg.det(R) - 1.0) < atol)


# --------------------------------------------------------------------------- #
# 6D rotation representation (spec §3, Zhou et al. CVPR'19)
# --------------------------------------------------------------------------- #
def rot6d_encode(R: np.ndarray) -> np.ndarray:
    """SO(3) -> 6D: take the first two columns, concat -> R^6 (spec §3.1)."""
    R = np.asarray(R, dtype=np.float64)
    return np.concatenate([R[:, 0], R[:, 1]], axis=-1)


def rot6d_decode(six: np.ndarray) -> np.ndarray:
    """6D -> SO(3) via Gram-Schmidt (spec §3.2).

    Always returns a valid SO(3) matrix, even if the 6D input is not exactly
    consistent -- this is precisely why 6D is used as a network output.
    """
    six = np.asarray(six, dtype=np.float64).reshape(6)
    a1, a2 = six[:3], six[3:]
    b1 = a1 / np.linalg.norm(a1)
    a2_proj = a2 - np.dot(b1, a2) * b1
    b2 = a2_proj / np.linalg.norm(a2_proj)
    b3 = np.cross(b1, b2)
    return np.stack([b1, b2, b3], axis=1)  # columns = b1|b2|b3


# --------------------------------------------------------------------------- #
# Base-frame delta forward map (spec §2.2 - §2.3, §10)
# --------------------------------------------------------------------------- #
def abs_pair_to_delta(T_start: np.ndarray, T_end: np.ndarray, g_end: float) -> np.ndarray:
    """(start pose, end pose, gripper) -> single 10-d base-frame delta (un-normalized).

    spec §2.2/§2.3/§10:
        dp = p_e - p_s
        dR = R_e @ R_s^T        (left-multiply convention)
        a  = [ dp(3) | rot6d(dR)(6) | g_end(1) ]
    """
    R_s, p_s = split_se3(T_start)
    R_e, p_e = split_se3(T_end)
    dp = p_e - p_s
    dR = R_e @ R_s.T
    return np.concatenate([dp, rot6d_encode(dR), [float(g_end)]])


# --------------------------------------------------------------------------- #
# Pinhole projection + camera-frame delta label (camera_pixel_dz space)
# --------------------------------------------------------------------------- #
def project_point(K: np.ndarray, T_world2cam: np.ndarray, p_world: np.ndarray) -> tuple[np.ndarray, float]:
    """Project a base/world 3D point into the camera image. Pinhole, no distortion.

    Returns (uv(2,), z) where z is the camera-frame optical-axis depth (meters).
    Mirrors data/build_camera_scale.py:_project for a single point.
    """
    K = np.asarray(K, dtype=np.float64).reshape(3, 3)
    T = np.asarray(T_world2cam, dtype=np.float64).reshape(4, 4)
    p = np.asarray(p_world, dtype=np.float64).reshape(3)
    p_cam = (T @ np.array([p[0], p[1], p[2], 1.0]))[:3]
    z = float(p_cam[2])
    uvw = K @ p_cam
    uv = uvw[:2] / uvw[2]
    return uv, z


def resolve_world2cam(E: np.ndarray, transform: str) -> np.ndarray:
    """Return the world(base)->camera 4x4, honoring the per-task extrinsics ambiguity.

    transform == "extrinsics"          -> E is already world->cam, use as-is.
    transform == "inverse_extrinsics"  -> E is cam->world, invert it.
    (Matches the direct/inverse pick in data/build_camera_scale.py:111-129.)
    """
    E = np.asarray(E, dtype=np.float64).reshape(4, 4)
    if transform == "inverse_extrinsics":
        return se3_inverse(E)
    return E


def abs_pair_to_camera_delta(
    T_start: np.ndarray,
    T_end: np.ndarray,
    g_end: float,
    K: np.ndarray,
    E_world2cam: np.ndarray,
    unit_px: float = 80.0,
    z_scale_coef: float = 1.0,
    rot_frame: str = "base",
) -> np.ndarray:
    """(start pose, end pose, gripper, K, E) -> camera-frame 10-d delta.

    Translation label is the exterior camera observation (spec route A):
        du = (u_e - u_s) / unit_px
        dv = (v_e - v_s) / unit_px
        dz_norm = (z_e - z_s) * (f_eff / z_ref) / unit_px * z_scale_coef
    where f_eff = sqrt(fx*fy), z_ref = 0.5*(z_s+z_e). du,dv,dz_norm are all in the
    same image-equalized unit ("1" == unit_px pixels).

    rot_frame controls the SO(3) increment frame (CE-equivariance, E2VLA §III-D):
      * "base" (default): rotation stays in base frame (dR = R_e R_s^T) -- the
        "half-CE" label (translation in camera, rotation in base). Only equivariant
        to G_b, not G_e. This is what the run9 / current checkpoints train on, so it
        stays the default to keep resumes label-consistent.
      * "camera": rotation is expressed in the CAMERA frame too, so the WHOLE label
        lives in camera coordinates (true CE-relative, equivariant to both base AND
        end-effector coordinate redefinitions G = G_b x G_e):
            dR_cam = R_wc @ (R_e R_s^T) @ R_wc^T,   R_wc = E_world2cam[:3,:3]

    Deploy must invert with the matching frame: pass R_cam=E_world2cam to
    delta_to_abs when rot_frame="camera". The chosen frame is recorded in NormStats.

    E_world2cam must already be the world->cam transform (use resolve_world2cam).
    Raises ValueError if either endpoint is behind the camera (z<=0) -- caller
    should drop such degenerate samples.
    """
    K = np.asarray(K, dtype=np.float64).reshape(3, 3)
    E_world2cam = np.asarray(E_world2cam, dtype=np.float64).reshape(4, 4)
    R_s, p_s = split_se3(T_start)
    R_e, p_e = split_se3(T_end)
    (u_s, v_s), z_s = project_point(K, E_world2cam, p_s)
    (u_e, v_e), z_e = project_point(K, E_world2cam, p_e)
    if z_s <= 1e-6 or z_e <= 1e-6:
        raise ValueError(f"point behind camera: z_s={z_s:.4f}, z_e={z_e:.4f}")
    du = (u_e - u_s) / unit_px
    dv = (v_e - v_s) / unit_px
    f_eff = float(np.sqrt(abs(K[0, 0] * K[1, 1])))
    z_ref = 0.5 * (z_s + z_e)
    dz_norm = (z_e - z_s) * (f_eff / z_ref) / unit_px * z_scale_coef
    dR = R_e @ R_s.T                                   # base-frame increment
    if rot_frame == "camera":
        R_wc = E_world2cam[:3, :3]                     # base/world -> camera rotation
        dR = R_wc @ dR @ R_wc.T                        # express increment in camera frame
    elif rot_frame != "base":
        raise ValueError(f"rot_frame must be 'camera' or 'base', got {rot_frame!r}")
    return np.concatenate([[du, dv, dz_norm], rot6d_encode(dR), [float(g_end)]])


def _norm_uv(u: float, v: float, W: float, H: float) -> tuple[float, float]:
    """Pixel -> [-1,1] image-normalized coords (center origin). Inverse of _denorm_uv."""
    return (2.0 * u / W - 1.0, 2.0 * v / H - 1.0)


def _denorm_uv(un: float, vn: float, W: float, H: float) -> tuple[float, float]:
    """[-1,1] image-normalized -> pixel coords. Inverse of _norm_uv."""
    return ((un + 1.0) * 0.5 * W, (vn + 1.0) * 0.5 * H)


def abs_pair_to_absuv_dz(
    T_start: np.ndarray,
    T_end: np.ndarray,
    g_end: float,
    K: np.ndarray,
    E_world2cam: np.ndarray,
    H: float,
    W: float,
    unit_px: float = 80.0,
    z_scale_coef: float = 1.0,
    rot_frame: str = "base",
) -> np.ndarray:
    """(start pose, end pose, gripper, K, E, H, W) -> camera-frame 12-d ABSUV label.

    Like ``abs_pair_to_camera_delta`` but the translation label is the ABSOLUTE
    gripper pixel of BOTH endpoints, image-normalized to [-1,1]:
        us,vs = norm(project(p_s))   ue,ve = norm(project(p_e))
    Depth stays RELATIVE (dz_norm, identical formula/units to camera_pixel_dz).
    Rotation (rot6d of dR, base or camera frame) and gripper are unchanged.

    Predicting absolute uv lets trajectory reconstruction read each frame's gripper
    pixel directly (no chaining), and the pixel delta is recovered as (ue-us, ve-vs).
    Same z<=0 guard as the relative builder.
    """
    K = np.asarray(K, dtype=np.float64).reshape(3, 3)
    E_world2cam = np.asarray(E_world2cam, dtype=np.float64).reshape(4, 4)
    R_s, p_s = split_se3(T_start)
    R_e, p_e = split_se3(T_end)
    (u_s, v_s), z_s = project_point(K, E_world2cam, p_s)
    (u_e, v_e), z_e = project_point(K, E_world2cam, p_e)
    if z_s <= 1e-6 or z_e <= 1e-6:
        raise ValueError(f"point behind camera: z_s={z_s:.4f}, z_e={z_e:.4f}")
    us_n, vs_n = _norm_uv(u_s, v_s, W, H)
    ue_n, ve_n = _norm_uv(u_e, v_e, W, H)
    f_eff = float(np.sqrt(abs(K[0, 0] * K[1, 1])))
    z_ref = 0.5 * (z_s + z_e)
    dz_norm = (z_e - z_s) * (f_eff / z_ref) / unit_px * z_scale_coef
    dR = R_e @ R_s.T
    if rot_frame == "camera":
        R_wc = E_world2cam[:3, :3]
        dR = R_wc @ dR @ R_wc.T
    elif rot_frame != "base":
        raise ValueError(f"rot_frame must be 'camera' or 'base', got {rot_frame!r}")
    return np.concatenate([[us_n, vs_n, ue_n, ve_n, dz_norm],
                           rot6d_encode(dR), [float(g_end)]])


def absuv_to_camera_delta(a_absuv: np.ndarray, H: float, W: float,
                          unit_px: float = 80.0) -> np.ndarray:
    """12-d ABSUV action -> 10-d camera_pixel_dz action (du,dv,dz,rot6d,grip).

    Recovers the relative pixel delta by differencing the two absolute normalized
    endpoints and rescaling to unit_px units, so existing camera_pixel_dz deploy /
    eval / viz math can consume an absuv prediction unchanged:
        du = (u_e - u_s)/unit_px,  dv = (v_e - v_s)/unit_px   (u,v in pixels)
    dz/rot6d/grip pass through (they were already relative).
    """
    a = np.asarray(a_absuv, dtype=np.float64).reshape(ACTION_DIM_ABSUV)
    u_s, v_s = _denorm_uv(a[0], a[1], W, H)
    u_e, v_e = _denorm_uv(a[2], a[3], W, H)
    du = (u_e - u_s) / unit_px
    dv = (v_e - v_s) / unit_px
    return np.concatenate([[du, dv], a[4:]])   # [du,dv,dz,rot6d(6),grip] = 10-d


# --------------------------------------------------------------------------- #
# Exact inverse projection (fully-calibrated deploy, spec §6 case 3)
# --------------------------------------------------------------------------- #
def pixel_depth_to_base(u: float, v: float, z_cam: float, K: np.ndarray,
                        E_world2cam: np.ndarray) -> np.ndarray:
    """Exact back-projection: pixel (u,v) + camera-frame depth z -> base 3D point.

    Pure pinhole inverse, NO estimation. Needs K, world->cam E, and the metric
    depth z of that pixel. p_cam = z * K^-1 [u,v,1]; p_base = E^-1 @ [p_cam;1].
    """
    K = np.asarray(K, dtype=np.float64).reshape(3, 3)
    Kinv = np.linalg.inv(K)
    p_cam = float(z_cam) * (Kinv @ np.array([u, v, 1.0]))
    E_cam2world = se3_inverse(np.asarray(E_world2cam, dtype=np.float64).reshape(4, 4))
    p_base = (E_cam2world @ np.array([p_cam[0], p_cam[1], p_cam[2], 1.0]))[:3]
    return p_base


def recover_depth(z_start: float, dz_norm: float, K: np.ndarray,
                  unit_px: float = 80.0, z_scale_coef: float = 1.0) -> float:
    """Invert dz scaled by the mean of the two depths using only start depth."""
    K = np.asarray(K, dtype=np.float64).reshape(3, 3)
    focal = float(np.sqrt(abs(K[0, 0] * K[1, 1])))
    if (not np.isfinite([z_start, dz_norm, focal, unit_px, z_scale_coef]).all()
            or min(z_start, focal, unit_px, z_scale_coef) <= 0):
        raise ValueError("Depth, focal length and normalization scales must be finite and positive")
    # r = 2 * (z_end - z_start) / (z_end + z_start)
    r = dz_norm * unit_px / (focal * z_scale_coef)
    if abs(r) >= 2.0 - 1e-6:
        raise ValueError("Predicted relative depth is outside the invertible positive-depth range")
    return float(z_start * (2.0 + r) / (2.0 - r))


def absuv_dz_to_abs(
    action: np.ndarray, T_start: np.ndarray, K: np.ndarray, E_world2cam: np.ndarray,
    H: float, W: float, unit_px: float = 80.0, z_scale_coef: float = 1.0,
    rot_frame: str = "base",
) -> tuple[np.ndarray, float]:
    """Recover one absolute endpoint and raw grip from a 12D AoE arm token.

    Use the predicted *end* UV directly. The measured start pose supplies depth
    and orientation. Start UV is diagnostic and does not shift the endpoint.
    """
    action = np.asarray(action, dtype=np.float64).reshape(ACTION_DIM_ABSUV)
    if not np.isfinite(action).all() or not np.isfinite([H, W]).all() or min(H, W) <= 0:
        raise ValueError("Expected a finite action and positive image dimensions")
    E = np.asarray(E_world2cam, dtype=np.float64).reshape(4, 4)
    R_start, p_start = split_se3(np.asarray(T_start, dtype=np.float64).reshape(4, 4))
    if not is_rotation(R_start, atol=1e-4):
        raise ValueError("Expected a valid initial rotation")
    _, z_start = project_point(K, E, p_start)
    z_end = recover_depth(z_start, action[4], K, unit_px, z_scale_coef)
    u, v = _denorm_uv(action[2], action[3], W, H)
    p_end = pixel_depth_to_base(u, v, z_end, K, E)
    a1, a2 = action[5:8], action[8:11]
    n1, n2 = np.linalg.norm(a1), np.linalg.norm(a2)
    if min(n1, n2) < 1e-6 or np.linalg.norm(np.cross(a1 / n1, a2 / n2)) < 1e-6:
        raise ValueError("Rotation needs two nonzero, independent columns")
    dR = rot6d_decode(action[5:11])
    if rot_frame == "camera":
        R_cw = E[:3, :3]
        dR = R_cw.T @ dR @ R_cw
    elif rot_frame != "base":
        raise ValueError("rot_frame must be 'camera' or 'base'")
    return make_se3(dR @ R_start, p_end), float(action[11])


def camera_delta_to_base_exact(
    du: float, dv: float, dz_norm: float,
    p_start_base: np.ndarray,
    K: np.ndarray, E_world2cam: np.ndarray,
    unit_px: float = 80.0, z_scale_coef: float = 1.0,
) -> np.ndarray:
    """Exact (du,dv,dz_norm) -> physical base-frame Δp, given the start EE pose.

    Used when the deploy env is fully calibrated (K, E known and the start EE
    camera-frame depth is computable from current FK). No J_inv fit, no estimation.
    The forward z_ref = 0.5*(z_s+z_e) is inverted exactly (closed form), so this is
    the exact inverse of abs_pair_to_camera_delta given the true start depth.
    """
    K = np.asarray(K, dtype=np.float64).reshape(3, 3)
    p_s = np.asarray(p_start_base, dtype=np.float64).reshape(3)
    (u_s, v_s), z_s = project_point(K, E_world2cam, p_s)
    f_eff = float(np.sqrt(abs(K[0, 0] * K[1, 1])))
    # Forward used z_ref = 0.5*(z_s+z_e). Invert EXACTLY (not z_ref≈z_s):
    #   dz_norm = (z_e - z_s) * f_eff / (0.5*(z_s+z_e)) / unit_px * z_scale_coef
    # let c = dz_norm*unit_px/(f_eff*z_scale_coef); then
    #   (z_e - z_s) = 0.5*c*(z_s + z_e)  ->  z_e = z_s*(1+0.5c)/(1-0.5c)
    c = dz_norm * unit_px / (f_eff * z_scale_coef)
    z_e = z_s * (1.0 + 0.5 * c) / (1.0 - 0.5 * c)
    u_e = u_s + du * unit_px
    v_e = v_s + dv * unit_px
    p_e = pixel_depth_to_base(u_e, v_e, z_e, K, E_world2cam)
    return p_e - p_s


# --------------------------------------------------------------------------- #
# Base-frame delta inverse map (spec §2.2 deploy, §6, §10)
# --------------------------------------------------------------------------- #
def delta_to_abs(
    a: np.ndarray,
    T_curr: np.ndarray,
    R: np.ndarray | None = None,
    S: np.ndarray | None = None,
    J_inv: np.ndarray | None = None,
    action_space: str = "base_delta_m",
    R_cam: np.ndarray | None = None,
    rot_frame: str = "base",
) -> tuple[np.ndarray, float]:
    """Single delta + downstream calibration -> next absolute pose.

    Two action spaces for the translation block a[0:3]:
      * "base_delta_m" (default):  dp_m is base-frame meters (dimensionless via
        scale_s at train time). Restore with anisotropic S·R (spec §12.5):
            dp_r = (S @ R) @ dp_m
      * "camera_pixel_dz":  the first three dims are camera-observation
        (du, dv, dz_norm). Restore physical base Δp with the calibrated constant
        inverse Jacobian J_inv (3x3):
            dp_r = J_inv @ [du, dv, dz_norm]
        (For a fully-calibrated env use camera_delta_to_base_exact instead.)

    Rotation handling depends on the frame the label was built in:
      * base_delta_m, or camera_pixel_dz with rot_frame="base":
            dR_r = R @ dR_m @ R^T              (R = base-convention alignment)
      * camera_pixel_dz with rot_frame="camera" (opt-in full-CE label):
            dR_m is in the DEPLOY camera frame; map back to base with the deploy
            world->cam rotation R_cam (3x3 or 4x4):
                dR_r = R_cam^T @ dR_m @ R_cam
            No base-alignment R is needed here -- the camera frame already carries
            the cross-embodiment equivariance (E2VLA §III-D, CE case).
    Case 1 (same base convention): R=S=I -> exact inverse of the base-delta map.
    """
    a = np.asarray(a, dtype=np.float64).reshape(ACTION_DIM)
    if R is None:
        R = np.eye(3)
    if S is None:
        S = np.eye(3)
    R = np.asarray(R, dtype=np.float64)
    S = np.asarray(S, dtype=np.float64)

    trans = a[0:3]
    dR_m = rot6d_decode(a[3:9])
    g = float(a[9])

    if action_space == "camera_pixel_dz":
        if J_inv is None:
            raise ValueError("camera_pixel_dz action space requires J_inv (3x3)")
        dp_r = np.asarray(J_inv, dtype=np.float64).reshape(3, 3) @ trans
        if rot_frame == "camera":
            if R_cam is None:
                raise ValueError(
                    "camera_pixel_dz with rot_frame='camera' requires R_cam "
                    "(deploy world->cam rotation, 3x3 or 4x4)")
            Rc = np.asarray(R_cam, dtype=np.float64)[:3, :3]   # accepts 3x3 or 4x4
            dR_r = Rc.T @ dR_m @ Rc            # camera-frame increment -> base
        elif rot_frame == "base":
            dR_r = R @ dR_m @ R.T              # legacy half-CE label
        else:
            raise ValueError(f"rot_frame must be 'camera' or 'base', got {rot_frame!r}")
    else:
        dp_r = (S @ R) @ trans
        dR_r = R @ dR_m @ R.T

    R_curr, p_curr = split_se3(T_curr)
    R_next = dR_r @ R_curr
    p_next = p_curr + dp_r
    return make_se3(R_next, p_next), g
