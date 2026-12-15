"""Mount an eye-in-hand camera in Robocasa / robosuite (GR1 humanoid).

robosuite renders cameras that exist in the mujoco model. The GR1 model has no
eye-in-hand camera, so we add one (per hand) to the model XML before the sim is
built, then request it via ``camera_names``.

Apply by calling ``add_hand_cameras(env_xml_root)`` on the robot's MJCF, or use
``add_camera_to_body`` directly on the mujoco model spec. After this, the dumper's
camera_names=[..., "left_eye_in_hand", "right_eye_in_hand"] will render.

VERIFY: the hand body names in the GR1 MJCF and the camera pose offset.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET

# VERIFY: body names of the two hand mounts in the GR1 mujoco model.
HAND_BODY = {"left_eye_in_hand": "left_hand_mount",
             "right_eye_in_hand": "right_hand_mount"}

# camera pose in the hand body frame: look at the gripper from slightly behind.
# robosuite/mujoco camera looks down its local -z by default. VERIFY pos/quat.
CAM_POS = "0.0 -0.05 0.05"
CAM_QUAT = "0.707 0.707 0.0 0.0"   # wxyz


def add_hand_cameras(mjcf_root: ET.Element) -> ET.Element:
    """Insert an eye-in-hand <camera> under each hand <body> in a robosuite MJCF."""
    bodies = {b.get("name"): b for b in mjcf_root.iter("body")}
    for cam_name, body_name in HAND_BODY.items():
        body = bodies.get(body_name)
        if body is None:
            raise KeyError(f"hand body {body_name!r} not found in MJCF (VERIFY name)")
        if any(c.get("name") == cam_name for c in body.findall("camera")):
            continue
        ET.SubElement(body, "camera", {
            "name": cam_name, "mode": "fixed",
            "pos": CAM_POS, "quat": CAM_QUAT, "fovy": "60",
        })
    return mjcf_root


def add_camera_to_live_model(sim, cam_name: str, body_name: str):  # noqa
    """Fallback note: mujoco cameras cannot be added after model compile.

    Cameras must exist in the XML before robosuite builds the sim. If you can't
    edit the MJCF, instead set camera_names at env-construction so robosuite
    compiles them in. This stub exists only to flag that runtime-add won't work.
    """
    raise NotImplementedError(
        "Add the camera in the MJCF before sim compile (use add_hand_cameras).")
