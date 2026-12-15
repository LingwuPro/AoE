"""Stream-side calibration provider for buy_data sources whose vendor extrinsics is
missing/wrong and was recovered by hand-labeling + PnP (canonical_action.data.
buydata_label_tool / buydata_pnp_solve / buydata_rig_solve).

Given a source root basename, returns the list of (TaskRef, calib-entry) to feed the
training stream, where each entry carries a FIXED base->cam (K,E) plus the 3D-EE point
convention (pos_off) so the projection matches how the E was solved. Two source kinds:

  songling      (bodeng/0622/松灵): head camera is FIXED per physical rig (SL-###); one
                shared E covers ALL leaves of that rig (visually verified). preset
                cartesian -> EE xyz = cartesian_position[arm*6:arm*6+3], pos_off = 0.
                Uses rig_registry.json; every leaf under a calibrated rig is usable.

  xingzhi0630   (buy_data/xingzhi0630): head is head_link->cam (wrong) like xingzhi and
                NOT fixed across recordings, so calibration is PER LEAF; only hand-
                labeled leaves that pass the PnP gate are usable. preset kuavo -> EE xyz
                = cartesian_position[arm*6:arm*6+3] + KUAVO shoulder offset.

The stream keys sources by root basename; point simmix.json's train_sources root at a
dir whose basename is one of these names (a symlink is fine).
"""
from __future__ import annotations

import glob
import json
import os
import re
from pathlib import Path

import numpy as np

from . import lerobot_data as lr

KUAVO_SHOULDER_CENTER = np.array([-0.0175, 0.0, 0.4245], dtype=np.float64)

CALIB_DIR = "canonical_action/out/buydata_calib"
RIG_REGISTRY = os.path.join(CALIB_DIR, "rig_registry.json")
LEAF_REGISTRY = os.path.join(CALIB_DIR, "registry.json")

# which stream source name maps to which registry + convention
SONGLING = "songling"
XINGZHI0630 = "xingzhi0630"
KNOWN = {SONGLING, XINGZHI0630}


def _entry(dir_, K, E, H, W, cam, pos_off):
    return {"dir": dir_, "K": np.asarray(K, float).reshape(3, 3),
            "E": np.asarray(E, float).reshape(4, 4), "H": int(H), "W": int(W),
            "cam": cam, "pos_off": np.asarray(pos_off, float)}


def load_songling(rig_registry: str = RIG_REGISTRY) -> dict[str, dict]:
    """task.name -> entry, for EVERY leaf under a calibrated 松灵 rig (shared rig E)."""
    if not os.path.exists(rig_registry):
        return {}
    reg = json.load(open(rig_registry))
    rigs = {k: v for k, v in reg.items() if v.get("preset") == "cartesian"}
    out: dict[str, dict] = {}
    for key, r in rigs.items():
        root, pat, rig = r["supplier_root"], r["rig_pattern"], r["rig"]
        for ij in glob.glob(os.path.join(root, "**", "meta", "info.json"), recursive=True):
            leaf = os.path.dirname(os.path.dirname(ij))
            m = re.search(pat, leaf)
            if not m or m.group(0) != rig:
                continue
            t = lr.TaskRef(SONGLING, f"{rig}__{os.path.basename(leaf)}", Path(leaf))
            out[t.name] = {**_entry(leaf, r["K"], r["E"], r["H"], r["W"],
                                    r.get("cam", "head"), np.zeros(3)),
                           "taskref": t}
    return out


def load_xingzhi0630(leaf_registry: str = LEAF_REGISTRY) -> dict[str, dict]:
    """task.name -> entry, for each hand-labeled xingzhi0630 leaf that passed the gate."""
    if not os.path.exists(leaf_registry):
        return {}
    reg = json.load(open(leaf_registry))
    out: dict[str, dict] = {}
    for tag, r in reg.items():
        if r.get("preset") != "kuavo":
            continue
        leaf = r["dir"]
        # part id from path .../xingzhi0630/partNN/<id>/lerobot
        dsid = os.path.basename(os.path.dirname(leaf.rstrip("/")))
        t = lr.TaskRef(XINGZHI0630, dsid, Path(leaf))
        out[t.name] = {**_entry(leaf, r["K"], r["E"], r["H"], r["W"],
                                r.get("cam", "head"), KUAVO_SHOULDER_CENTER),
                       "taskref": t}
    return out


def load_source(rname: str) -> dict[str, dict]:
    """task.name -> entry for a buy_data fixed-calib source, or {} if not one."""
    if rname == SONGLING:
        return load_songling()
    if rname == XINGZHI0630:
        return load_xingzhi0630()
    return {}


if __name__ == "__main__":
    for name in (SONGLING, XINGZHI0630):
        reg = load_source(name)
        print(f"{name}: {len(reg)} usable leaves")
        for k in list(reg)[:2]:
            e = reg[k]
            print(f"  {k}  cam={e['cam']} HxW={e['H']}x{e['W']} pos_off={e['pos_off'].round(3)}")
