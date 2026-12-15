"""Per-simulator camera intrinsics/extrinsics extraction for the sim->aligned path.

Every helper returns the SAME convention so ``build_camera_scale`` /
``sim2aligned`` can consume them uniformly:

    K : (3,3) float64   OpenCV pinhole  [[fx,0,cx],[0,fy,cy],[0,0,1]]
    E : (4,4) float64   world->camera in OpenCV axes (x right, y down, z forward)

OpenCV vs OpenGL: MuJoCo / robosuite / PyBullet expose the camera in the OpenGL
convention (x right, y UP, z BACKWARD -- the camera looks down -z). SAPIEN /
ManiSkill2 already expose an OpenCV extrinsic. The single source of truth for the
axis flip is :func:`gl_view_to_cv_extrinsic`; everything else builds on it.

These run on the SIM machine (inside each simulator's conda env). The math here
(flip, projection-matrix -> K) is pure-numpy and unit-tested in the MAE env; the
sim-API calls are thin wrappers around documented functions.
"""

from __future__ import annotations

import numpy as np

# camera-frame axis flip: p_opencv = FLIP @ p_opengl  (negate Y and Z)
FLIP = np.diag([1.0, -1.0, -1.0])
FLIP4 = np.diag([1.0, -1.0, -1.0, 1.0])


# ----------------------------------------------------------------------------- #
# convention helpers (pure math, unit-tested)
# ----------------------------------------------------------------------------- #
def gl_view_to_cv_extrinsic(view_world_to_cam_gl: np.ndarray) -> np.ndarray:
    """OpenGL world->cam (camera looks down -z) -> OpenCV world->cam (looks +z)."""
    M = np.asarray(view_world_to_cam_gl, dtype=np.float64).reshape(4, 4)
    return FLIP4 @ M


def cam_pose_gl_to_cv_extrinsic(cam_to_world_gl: np.ndarray) -> np.ndarray:
    """OpenGL camera-pose-in-world (cam->world) -> OpenCV world->cam extrinsic.

    robosuite ``get_camera_extrinsic_matrix`` returns cam->world in GL axes; invert
    to world->cam, then flip Y/Z into OpenCV.
    """
    T = np.asarray(cam_to_world_gl, dtype=np.float64).reshape(4, 4)
    return FLIP4 @ np.linalg.inv(T)


def intrinsics_from_fovy(fovy_deg: float, height: int, width: int) -> np.ndarray:
    """MuJoCo vertical-FOV (degrees) + image size -> OpenCV K (centered principal point)."""
    f = 0.5 * height / np.tan(0.5 * np.deg2rad(fovy_deg))
    return np.array([[f, 0, width / 2.0], [0, f, height / 2.0], [0, 0, 1.0]], dtype=np.float64)


def intrinsics_from_gl_projection(proj_colmajor: np.ndarray, height: int, width: int) -> np.ndarray:
    """OpenGL projection matrix (PyBullet, column-major 16) -> OpenCV K.

    proj[0,0] = 2*fx/W, proj[1,1] = 2*fy/H, with principal point at the image
    centre for the symmetric frustums these sims use.
    """
    P = np.asarray(proj_colmajor, dtype=np.float64).reshape(4, 4, order="F")
    fx = P[0, 0] * width / 2.0
    fy = P[1, 1] * height / 2.0
    # P[0,2]/P[1,2] encode any principal-point offset; map GL NDC -> pixels.
    cx = (1.0 - P[0, 2]) * width / 2.0
    cy = (1.0 + P[1, 2]) * height / 2.0
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]], dtype=np.float64)


def _pad44(E: np.ndarray) -> np.ndarray:
    E = np.asarray(E, dtype=np.float64)
    if E.shape == (4, 4):
        return E
    if E.shape == (3, 4):
        out = np.eye(4)
        out[:3, :4] = E
        return out
    raise ValueError(f"extrinsic must be (3,4) or (4,4), got {E.shape}")


# ----------------------------------------------------------------------------- #
# robosuite / MuJoCo  (LIBERO, RoboCasa)
# ----------------------------------------------------------------------------- #
def mujoco_KE(sim, camera_name: str, height: int, width: int) -> tuple[np.ndarray, np.ndarray]:
    """robosuite MjSim + camera name -> (OpenCV K, world->cam OpenCV E).

    Uses ``robosuite.utils.camera_utils`` which returns the OpenGL intrinsic and
    cam->world pose; we convert both to OpenCV. Works for static (agentview) and
    eye-in-hand (robot0_eye_in_hand) cameras -- call per frame for the latter to
    capture the moving extrinsic.
    """
    from robosuite.utils.camera_utils import (
        get_camera_intrinsic_matrix,
        get_camera_extrinsic_matrix,
    )

    K = np.asarray(get_camera_intrinsic_matrix(sim, camera_name, height, width), dtype=np.float64)
    cam_to_world = np.asarray(get_camera_extrinsic_matrix(sim, camera_name), dtype=np.float64)
    E = cam_pose_gl_to_cv_extrinsic(cam_to_world)
    return K, E


# ----------------------------------------------------------------------------- #
# SAPIEN  (RoboTwin)
# ----------------------------------------------------------------------------- #
def sapien_KE(camera) -> tuple[np.ndarray, np.ndarray]:
    """SAPIEN camera -> (OpenCV K, world->cam OpenCV E). SAPIEN is already OpenCV."""
    K = np.asarray(camera.get_intrinsic_matrix(), dtype=np.float64).reshape(3, 3)
    E = _pad44(np.asarray(camera.get_extrinsic_matrix(), dtype=np.float64))
    return K, E


# ----------------------------------------------------------------------------- #
# ManiSkill2 / SimplerEnv  (camera_param in the obs dict)
# ----------------------------------------------------------------------------- #
def maniskill_KE(camera_param: dict) -> tuple[np.ndarray, np.ndarray]:
    """ManiSkill2 obs ``camera_param[cam]`` dict -> (OpenCV K, world->cam OpenCV E).

    ManiSkill2 exposes ``intrinsic_cv`` (3x3) and ``extrinsic_cv`` (3x4, world->cam,
    OpenCV) directly.
    """
    K = np.asarray(camera_param["intrinsic_cv"], dtype=np.float64).reshape(3, 3)
    E = _pad44(np.asarray(camera_param["extrinsic_cv"], dtype=np.float64))
    return K, E


# ----------------------------------------------------------------------------- #
# PyBullet  (CALVIN)
# ----------------------------------------------------------------------------- #
def pybullet_KE(view_matrix, projection_matrix, height: int, width: int
                ) -> tuple[np.ndarray, np.ndarray]:
    """PyBullet (view_matrix, projection_matrix, H, W) -> (OpenCV K, world->cam OpenCV E).

    ``view_matrix`` is column-major OpenGL world->cam (camera looks down -z);
    ``projection_matrix`` is column-major OpenGL. Both are length-16 sequences.
    """
    V = np.asarray(view_matrix, dtype=np.float64).reshape(4, 4, order="F")  # world->cam GL
    K = intrinsics_from_gl_projection(projection_matrix, height, width)
    E = gl_view_to_cv_extrinsic(V)
    return K, E


# ----------------------------------------------------------------------------- #
# operator-supplied calibration override (for sims whose camera handle is hard to
# reach from the dumper, e.g. dataset-replayed CALVIN or build-specific RoboTwin)
# ----------------------------------------------------------------------------- #
def load_calib_override(path: str):
    """Load a JSON calib override -> ((ext_K, ext_E), (wrist_K, wrist_E)).

    JSON schema (any field optional):
        {"exterior": {"K": [9 or 3x3], "E": [16 or 4x4]},
         "wrist":    {"K": [...],      "E": [...]}}
    K is OpenCV 3x3, E is world->cam OpenCV 4x4. Returns None entries when absent.
    """
    import json

    d = json.loads(open(path).read())

    def side(name):
        s = d.get(name) or {}
        K = np.asarray(s["K"], dtype=np.float64).reshape(3, 3) if "K" in s else None
        E = np.asarray(s["E"], dtype=np.float64).reshape(4, 4) if "E" in s else None
        return K, E

    return side("exterior"), side("wrist")

