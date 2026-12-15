"""Read-only LeRobot v2.1 loader for the RoboCOIN-all-aligned dataset.

STRICTLY READ-ONLY: this module never writes to, moves, or mutates anything under
the dataset root. It only reads parquet + meta json.

Dataset layout (per DATA_SUMMARY.md):
    <root>/<embodiment>/<task>/
        meta/info.json            # features, robot_type, fps, ...
        data/chunk-XXX/episode_*.parquet
        videos/chunk-XXX/<cam>/episode_*.mp4

Pose source: ``observation.state.cartesian_position``. For the aloha embodiments
this is a 12-vector = [left(x,y,z, e0,e1,e2) | right(x,y,z, e0,e1,e2)] where the
3 rotation values are euler angles (range ±pi on axes 0/2; norm exceeds pi, so
NOT axis-angle). We decode with euler-'xyz' -> SO(3); the delta pipeline is
invariant to the exact convention as long as forward/inverse agree.

Other embodiments may pack cartesian differently; ``arm_slices`` lets the caller
declare how many arms and the per-arm layout. Default = infer from vector width
assuming 6 dims/arm (xyz + 3 euler).
"""

from __future__ import annotations

import json
import glob
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
from scipy.spatial.transform import Rotation as Rot

from ..core.geometry import make_se3
from ..core.pipeline import Frame


CARTESIAN_KEY = "observation.state.cartesian_position"
GRIPPER_KEY = "observation.state.gripper_position"
EULER_CONVENTION = "xyz"


@dataclass
class TaskRef:
    embodiment: str
    task: str
    path: Path

    @property
    def name(self) -> str:
        return f"{self.embodiment}__{self.task}"


def find_tasks(root: str | Path) -> list[TaskRef]:
    """List every leaf dataset that has meta/info.json.

    Handles both layouts found in LeRobot_v2_1:
      * depth-2  <root>/<embodiment>/<task>/meta/info.json   (e.g. RoboCOIN)
      * depth-1  <root>/<task>/meta/info.json                (e.g. DROID, Agibot)
    For depth-1 the embodiment is set to the root's basename.
    """
    root = Path(root)
    out: list[TaskRef] = []
    for lvl1 in sorted(p for p in root.iterdir() if p.is_dir()):
        if (lvl1 / "meta" / "info.json").exists():          # depth-1 leaf
            out.append(TaskRef(root.name, lvl1.name, lvl1))
            continue
        for task in sorted(p for p in lvl1.iterdir() if p.is_dir()):
            if (task / "meta" / "info.json").exists():       # depth-2 leaf
                out.append(TaskRef(lvl1.name, task.name, task))
    return out


def read_info(task: TaskRef) -> dict:
    return json.loads((task.path / "meta" / "info.json").read_text())


def cartesian_width(task: TaskRef) -> int:
    feats = read_info(task).get("features", {})
    return int(feats.get(CARTESIAN_KEY, {}).get("shape", [0])[0])


def episode_parquets(task: TaskRef) -> list[str]:
    return sorted(glob.glob(str(task.path / "data" / "chunk-*" / "episode_*.parquet")))


# --------------------------------------------------------------------------- #
# camera calibration (K/E) columns, for camera_pixel_dz label space
# --------------------------------------------------------------------------- #
def _calib_name(video_key: str) -> str:
    """observation.images.<cam> -> <cam> (the calibration column suffix)."""
    prefix = "observation.images."
    return video_key[len(prefix):] if video_key.startswith(prefix) else video_key


def exterior_calib_cols(task: TaskRef, ext_video_key: str) -> tuple[str, str] | None:
    """Return (k_col, e_col) parquet column names for an exterior camera, or None.

    None means this task lacks intrinsics/extrinsics for that camera -> caller
    should fall back (or drop the task for camera_pixel_dz training).
    """
    cam = _calib_name(ext_video_key)
    feats = read_info(task).get("features", {})
    k_col = f"camera_intrinsics.{cam}"
    e_col = f"camera_extrinsics.{cam}"
    return (k_col, e_col) if (k_col in feats and e_col in feats) else None


def read_episode_KE(parquet_path: str, k_col: str, e_col: str) -> tuple[np.ndarray, np.ndarray] | None:
    """Read per-episode constant K(3x3), E(4x4) from the first frame, or None.

    Exterior cameras are fixed within an episode, so iloc[0] is representative.
    Rejects non-finite or degenerate intrinsics (|fx|<=10), matching
    build_camera_scale.py's validity checks.
    """
    try:
        import pandas as pd
        df = pd.read_parquet(parquet_path, columns=[k_col, e_col])
    except Exception:
        return None
    if k_col not in df.columns or e_col not in df.columns or len(df) == 0:
        return None
    K = np.asarray(df[k_col].iloc[0], dtype=np.float64).reshape(3, 3)
    E = np.asarray(df[e_col].iloc[0], dtype=np.float64).reshape(4, 4)
    if not (np.all(np.isfinite(K)) and np.all(np.isfinite(E))):
        return None
    if abs(K[0, 0]) <= 10 or abs(K[1, 1]) <= 10:
        return None
    return K, E


def _decode_arm(vec6: np.ndarray) -> np.ndarray:
    """[x,y,z, e0,e1,e2] -> 4x4 SE(3) (euler-'xyz')."""
    p = vec6[0:3]
    R = Rot.from_euler(EULER_CONVENTION, vec6[3:6]).as_matrix()
    return make_se3(R, p)


def load_episode_arms(
    parquet_path: str,
    n_arms: int | None = None,
    with_rgb: bool = False,
) -> list[list[Frame]]:
    """Read one episode parquet -> per-arm list of Frame trajectories.

    Returns ``arms`` where arms[a] is the frame list for arm a. Gripper is taken
    from GRIPPER_KEY per-arm if its width matches n_arms, else 0.0.
    rgb handles are left None unless with_rgb (then a (path, frame_idx) tuple, so
    the actual decode is deferred and the dataset stays untouched).
    """
    import pandas as pd
    df = pd.read_parquet(parquet_path, columns=None if with_rgb else
                         [c for c in [CARTESIAN_KEY, GRIPPER_KEY] ])
    cart = np.stack(df[CARTESIAN_KEY].values).astype(np.float64)  # (T, W)
    T, W = cart.shape
    if n_arms is None:
        n_arms = max(1, W // 6)
    grip = None
    if GRIPPER_KEY in df.columns:
        grip = np.stack(df[GRIPPER_KEY].values).astype(np.float64)  # (T, n_arms?)

    arms: list[list[Frame]] = []
    for a in range(n_arms):
        sl = slice(a * 6, a * 6 + 6)
        frames: list[Frame] = []
        for t in range(T):
            g = float(grip[t, a]) if (grip is not None and grip.shape[1] > a) else 0.0
            rgb = (parquet_path, t) if with_rgb else None
            frames.append(Frame(T=_decode_arm(cart[t, sl]), g=g, rgb=rgb))
        arms.append(frames)
    return arms


def iter_task_arm_trajectories(
    task: TaskRef,
    max_episodes: int | None = None,
) -> Iterator[list[Frame]]:
    """Yield per-arm Frame trajectories across (a subset of) the task's episodes."""
    W = cartesian_width(task)
    n_arms = max(1, W // 6)
    files = episode_parquets(task)
    if max_episodes is not None:
        files = files[:max_episodes]
    for f in files:
        for arm_frames in load_episode_arms(f, n_arms=n_arms):
            yield arm_frames
