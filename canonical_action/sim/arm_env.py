"""MuJoCo arm + GL-free pinhole renderer for paired calibration in sim.

Goal (user's "配对" approach, NOT OC-VLA, NO visual board):
    move a robot arm in simulation, collect paired
    (model dimensionless delta, true physical delta), and estimate the transform
    that aligns the model's output to the new environment's real actions.

We use MuJoCo only for *kinematics* (true EE SE(3) pose -> true deltas). Rendering
is a pure-numpy PINHOLE PROJECTION of the arm skeleton + EE marker (no OpenGL,
which is unavailable headless here). The camera is defined by an intrinsics matrix
K and an extrinsics T_cam_world, so the renderer is geometrically exact and lets
us control the view precisely.

A 6-DoF arm gives EE motion that spans full 3D (needed for rank-3 calibration).
"""

from __future__ import annotations

import numpy as np
import mujoco


ARM_XML = """
<mujoco model="cal_arm">
  <option gravity="0 0 0"/>
  <worldbody>
    <body name="l0" pos="0 0 0">
      <joint name="j0" type="hinge" axis="0 0 1"/>
      <geom type="capsule" fromto="0 0 0 0 0 .2" size=".035" rgba=".6 .6 .7 1"/>
      <body name="l1" pos="0 0 .2">
        <joint name="j1" type="hinge" axis="0 1 0"/>
        <geom type="capsule" fromto="0 0 0 .25 0 0" size=".03" rgba=".7 .5 .4 1"/>
        <body name="l2" pos=".25 0 0">
          <joint name="j2" type="hinge" axis="0 1 0"/>
          <geom type="capsule" fromto="0 0 0 .22 0 0" size=".028" rgba=".4 .7 .5 1"/>
          <body name="l3" pos=".22 0 0">
            <joint name="j3" type="hinge" axis="1 0 0"/>
            <geom type="capsule" fromto="0 0 0 .12 0 0" size=".024" rgba=".5 .5 .8 1"/>
            <body name="l4" pos=".12 0 0">
              <joint name="j4" type="hinge" axis="0 1 0"/>
              <geom type="capsule" fromto="0 0 0 .08 0 0" size=".02" rgba=".8 .5 .6 1"/>
              <body name="l5" pos=".08 0 0">
                <joint name="j5" type="hinge" axis="1 0 0"/>
                <geom type="box" size=".03 .03 .03" rgba=".9 .3 .3 1"/>
                <site name="tcp" pos=".04 0 0" size=".012"/>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


def look_at_extrinsics(eye, target, up=(0, 0, 1)) -> np.ndarray:
    """World->camera 4x4 (OpenCV convention: +z forward, +x right, +y down)."""
    eye = np.asarray(eye, float)
    target = np.asarray(target, float)
    up = np.asarray(up, float)
    z = target - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R_wc = np.stack([x, y, z], axis=0)   # rows = camera axes in world
    t = -R_wc @ eye
    T = np.eye(4)
    T[:3, :3] = R_wc
    T[:3, 3] = t
    return T


def intrinsics(fx, fy, cx, cy) -> np.ndarray:
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], float)


class SimArm:
    """6-DoF MuJoCo arm with GL-free pinhole rendering of its skeleton."""

    def __init__(self, img_hw=(224, 224), K=None, T_cam_world=None, seed=0):
        self.model = mujoco.MjModel.from_xml_string(ARM_XML)
        self.data = mujoco.MjData(self.model)
        self.nq = self.model.nq
        self.tcp_sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "tcp")
        self.rng = np.random.default_rng(seed)
        self.H, self.W = img_hw
        # default camera: looking at the workspace from front-up
        if K is None:
            f = 0.9 * self.W
            K = intrinsics(f, f, self.W / 2, self.H / 2)
        if T_cam_world is None:
            T_cam_world = look_at_extrinsics(eye=(1.1, -0.2, 0.7), target=(0.4, 0.0, 0.25))
        self.K = K
        self.T_cam_world = T_cam_world
        # body ids to draw as skeleton points
        self._body_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, n)
                          for n in ["l0", "l1", "l2", "l3", "l4", "l5"]]

    # ---- kinematics ------------------------------------------------------- #
    def set_q(self, q):
        self.data.qpos[:] = np.asarray(q, float)
        mujoco.mj_forward(self.model, self.data)

    def random_q(self, scale=1.0):
        return self.rng.uniform(-np.pi, np.pi, self.nq) * scale

    def ee_pose(self) -> np.ndarray:
        """TCP pose in world as 4x4 SE(3)."""
        p = self.data.site_xpos[self.tcp_sid].copy()
        R = self.data.site_xmat[self.tcp_sid].reshape(3, 3).copy()
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = p
        return T

    def body_points_world(self) -> np.ndarray:
        """All arm body origins + TCP in world (N,3) for skeleton rendering."""
        pts = [self.data.xpos[b].copy() for b in self._body_ids]
        pts.append(self.data.site_xpos[self.tcp_sid].copy())
        return np.stack(pts)

    # ---- eye-in-hand (wrist) camera mounted on the TCP -------------------- #
    def wrist_extrinsics(self, back: float = 0.18, lift: float = 0.02) -> np.ndarray:
        """World->camera for a camera mounted just behind the TCP, looking along
        the EE approach axis (local +x). Gives the eye-in-hand view the 4-image
        model expects, distinct from the fixed exterior camera."""
        T = self.ee_pose()
        R, p = T[:3, :3], T[:3, 3]
        fwd, up = R[:, 0], R[:, 2]              # EE approach axis, EE up
        eye = p - back * fwd + lift * up
        target = p + 0.15 * fwd
        return look_at_extrinsics(eye, target, up=up)

    def render_wrist(self, back: float = 0.18) -> np.ndarray:
        return self.render(self.wrist_extrinsics(back))

    # ---- GL-free pinhole render ------------------------------------------ #
    def render(self, T_cam_world=None) -> np.ndarray:
        """Project arm skeleton to an (H,W,3) uint8 image (no OpenGL).

        Uses the fixed exterior camera by default; pass an extrinsic (e.g. from
        ``wrist_extrinsics``) to render an alternate view.
        """
        T_cam = self.T_cam_world if T_cam_world is None else T_cam_world
        pts_w = self.body_points_world()
        img = np.full((self.H, self.W, 3), 235, np.uint8)
        # transform world -> camera
        Rwc, twc = T_cam[:3, :3], T_cam[:3, 3]
        cam = (Rwc @ pts_w.T).T + twc                  # (N,3) camera coords
        uv = []
        for X in cam:
            if X[2] <= 1e-3:
                uv.append(None)
                continue
            u = self.K[0, 0] * X[0] / X[2] + self.K[0, 2]
            v = self.K[1, 1] * X[1] / X[2] + self.K[1, 2]
            uv.append((u, v, X[2]))
        # draw links (consecutive points) then joints, then EE marker
        colors = [(80, 80, 160), (180, 120, 90), (90, 170, 110),
                  (110, 110, 200), (200, 110, 140), (220, 70, 70), (230, 40, 40)]
        for i in range(len(uv) - 1):
            if uv[i] and uv[i + 1]:
                self._line(img, uv[i][:2], uv[i + 1][:2], (60, 60, 60), 2)
        for i, p in enumerate(uv):
            if p:
                rad = 7 if i == len(uv) - 1 else 4   # EE bigger
                self._disk(img, p[0], p[1], rad, colors[min(i, len(colors) - 1)])
        return img

    @staticmethod
    def _disk(img, u, v, r, color):
        H, W = img.shape[:2]
        u0, v0 = int(round(u)), int(round(v))
        for dv in range(-r, r + 1):
            for du in range(-r, r + 1):
                if du * du + dv * dv <= r * r:
                    x, y = u0 + du, v0 + dv
                    if 0 <= x < W and 0 <= y < H:
                        img[y, x] = color

    @staticmethod
    def _line(img, a, b, color, w):
        H, W = img.shape[:2]
        a = np.array(a); b = np.array(b)
        n = int(max(2, np.linalg.norm(b - a)))
        for t in np.linspace(0, 1, n):
            x, y = a + t * (b - a)
            xi, yi = int(round(x)), int(round(y))
            for dx in range(-w, w + 1):
                for dy in range(-w, w + 1):
                    px, py = xi + dx, yi + dy
                    if 0 <= px < W and 0 <= py < H:
                        img[py, px] = color
