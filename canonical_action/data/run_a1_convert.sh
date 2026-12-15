#!/bin/bash
# InternData-A1 -> aligned absuv_dual conversion (CPU-only: pandas/scipy/av + video symlinks).
# One EMBODIMENT per cluster job; each writes its own root a1_<emb> under interndata_a1_2aligned/.
#   EMB=franka bash run_a1_convert.sh
set -euo pipefail

REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"; export PYTHONPATH="$REPO:${PYTHONPATH:-}"

: "${A1:?Set A1 to the source directory}"
EMB="${EMB:-franka}"
OUT="${OUT:-$REPO/canonical_action/out/interndata_a1_2aligned/a1_${EMB}}"
WORKERS="${WORKERS:-60}"

echo "[a1-cluster] EMB=$EMB OUT=$OUT WORKERS=$WORKERS"
python -m canonical_action.data.interndata_a1_2aligned \
  --src "$A1/$EMB" --out "$OUT" --workers "$WORKERS" --max-tasks 0 --max-episodes-per-task 0
echo "[a1-cluster] EMB=$EMB DONE"
