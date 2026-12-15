#!/bin/bash
# Sim dumps (ep_*.npz with K/E) -> aligned-LeRobot -> shared preproc artifacts.
# Runs the NO-SIM half: convert + build_camera_scale + build_norm. Do the per-sim
# `dump_<sim>.py --with-calib` step first, on a sim machine (see README_sim2aligned.md).
#
# Usage:
#   DUMP=<dir of ep_*.npz> OUT=<aligned out dir> bash build_sim_aligned.sh
set -euo pipefail

MAE_ROOT=${MAE_ROOT:-$(cd "$(dirname "$0")/../../.." && pwd)}
cd "$MAE_ROOT"

DUMP=${DUMP:?set DUMP=<dir holding ep_*.npz from the sim dumpers>}
OUT=${OUT:-canonical_action/out/sim2aligned/datasets}
UNIT_PX=${UNIT_PX:-80}
STRIDE=${STRIDE:-5}
CAMERA_SCALE_JSON=${CAMERA_SCALE_JSON:-canonical_action/out/sim2aligned/camera_scale.json}
NORM_DIR=${NORM_DIR:-canonical_action/out/norm_px_${UNIT_PX}}   # SAME dir the run reads

echo "[1/3] convert npz dumps -> aligned LeRobot  ($DUMP -> $OUT)"
python -m canonical_action.data.sim2aligned --dump-root "$DUMP" --out-root "$OUT"

echo "[2/3] build_camera_scale over the new sim tasks"
mkdir -p "$(dirname "$CAMERA_SCALE_JSON")"
python -m canonical_action.data.build_camera_scale \
  --root "$OUT" --out "$CAMERA_SCALE_JSON" --stride "$STRIDE" --max-episodes 20

echo "[3/3] build_norm (geometric-px, unit_px=$UNIT_PX) per task -> $NORM_DIR"
mkdir -p "$NORM_DIR"
python -m canonical_action.data.build_norm \
  --root "$OUT" --out "$NORM_DIR" --stride "$STRIDE" --max-episodes 200 \
  --scale-mode geometric-px --unit-px "$UNIT_PX" \
  --camera-scale-json "$CAMERA_SCALE_JSON"

echo "Aligned datasets written to $OUT"
