"""xingzhi calibration registry: which buy_data datasets have a verified PnP-recovered
base->cam head extrinsics, and what their fixed (K, E, H, W) are.

xingzhi's vendor camera_extrinsics.head is head_link->cam (not base->cam) and projects
the EE hundreds of px off the gripper; its robot_type is kuavo but the LET kuavo hook
is wrong for it too (verified). So for absuv labels we MUST project with the
hand-label + PnP recovered base->cam E (canonical_action/data/xingzhi_pnp_solve.py,
overlays verified to sit on the gripper). The recovered E is CONSTANT per dataset (the
head is fixed; vendor E is identical across that dataset's episodes), so a single fixed
(K_scaled, E_base2cam) per dataset is correct -- no per-episode read.

This module loads recovered_E_<id>.json, filters by reprojection rms, and exposes the
buy_data lerobot dir + fixed calib for each usable dataset, for the training stream's
xingzhi branch.
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np

# kuavo per-arm cartesian xyz is shoulder-center-relative (same offset as calib_utils /
# the PnP solver -- the recovered E was fit with this offset applied).
KUAVO_SHOULDER_CENTER = np.array([-0.0175, 0.0, 0.4245], dtype=np.float64)

BUY_ROOT = os.environ.get("XINGZHI_ROOT", "data/xingzhi")
CALIB_DIR = "canonical_action/out/xingzhi_calibcheck"
# drop datasets whose PnP fit is too loose (likely mis-clicked labels). The good ones
# are <=10px; a handful (e.g. rms 69/25/24) should be re-labeled before use.
MAX_RMS_PX = float(os.environ.get("XINGZHI_MAX_RMS", "12"))


def _find_lerobot_dir(buy_root: str, dsid: str) -> str | None:
    hits = glob.glob(os.path.join(buy_root, "part*", dsid, "lerobot"))
    return hits[0] if hits else None


def load_registry(buy_root: str = BUY_ROOT, calib_dir: str = CALIB_DIR,
                  max_rms: float = MAX_RMS_PX) -> dict[str, dict]:
    """dataset_id -> {dir, K(3,3), E(4,4), H, W, rms}, for datasets whose recovered_E
    passes the rms gate AND whose buy_data lerobot dir exists."""
    out: dict[str, dict] = {}
    for jf in sorted(glob.glob(os.path.join(calib_dir, "recovered_E_*.json"))):
        try:
            j = json.load(open(jf))
        except Exception:
            continue
        if float(j.get("rms_px", 1e9)) > max_rms:
            continue
        dsid = j["dataset_id"]
        dl = _find_lerobot_dir(buy_root, dsid)
        if dl is None:
            continue
        H, W = j["HxW"]
        out[dsid] = {
            "dir": dl,
            "K": np.asarray(j["K_scaled"], float).reshape(3, 3),
            "E": np.asarray(j["E_base2cam"], float).reshape(4, 4),
            "H": int(H), "W": int(W), "rms": float(j["rms_px"]),
        }
    return out


if __name__ == "__main__":
    reg = load_registry()
    print(f"xingzhi usable datasets (rms<={MAX_RMS_PX}px): {len(reg)}")
    for dsid, r in sorted(reg.items(), key=lambda kv: kv[1]["rms"]):
        print(f"  {dsid}  rms={r['rms']:.1f}px  {r['H']}x{r['W']}  {r['dir']}")
