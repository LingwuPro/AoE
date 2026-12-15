"""Mount an eye-in-hand camera in SimplerEnv / ManiSkill2 (bridge + google_robot).

SimplerEnv envs have no wrist camera. ManiSkill2 cameras are declared via
``CameraConfig`` mounted to a link. This helper builds a hand-mounted camera you
add to the env's sensor list so the dumper can render a wrist view.

Two ways to apply it (pick whichever your SimplerEnv fork supports):
  A. Pass extra sensor configs at make() time if the env forwards them.
  B. Monkeypatch the env class' ``_register_cameras`` to append HAND_CAM_CONFIG.

VERIFY: the TCP / hand link name per embodiment, and the pose offset so the
camera looks at the gripper. Defaults below are placeholders.
"""
from __future__ import annotations

import numpy as np

# link to mount on, per setup. VERIFY against your robot model.
HAND_LINK = {"bridge": "link_gripper", "google_robot": "link_wrist"}


def hand_camera_config(setup: str, width: int = 224, height: int = 224):
    """Return a ManiSkill2 CameraConfig for an eye-in-hand view."""
    from mani_skill2.sensors.camera import CameraConfig
    from sapien.core import Pose

    # camera sits behind/above the gripper, looking down the approach axis.
    # VERIFY pose: (xyz offset, quat wxyz) in the hand link frame.
    pose = Pose(p=[0.0, 0.0, 0.05], q=[0.0, 0.707, 0.0, 0.707])
    return CameraConfig(
        uid="hand_camera",
        p=pose.p, q=pose.q,
        width=width, height=height, fov=1.2, near=0.01, far=10.0,
        actor_uid=HAND_LINK[setup],   # mount to the hand link (VERIFY API: link/actor uid)
    )


def patch_env_class(env_cls, setup: str):
    """Append the hand camera to an env class' registered cameras (option B)."""
    orig = env_cls._register_cameras

    def _register_cameras(self):
        cams = orig(self)
        cams = list(cams) if isinstance(cams, (list, tuple)) else [cams]
        cams.append(hand_camera_config(setup))
        return cams

    env_cls._register_cameras = _register_cameras
    return env_cls
