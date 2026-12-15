#!/bin/bash
# EgoDex -> aligned absuv_dual conversion (CPU-only: numpy + h5py + video symlinks, no GPU).
# One PART per cluster job; all write into the SAME datasets_egodex root (disjoint task dirs).
#   PART=part2 bash run_egodex_convert.sh
set -euo pipefail

REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"; export PYTHONPATH="$REPO:${PYTHONPATH:-}"

# Output per-part to canonical_action/out/egodex2aligned/egodex_<PART> -- the 5 SEPARATE roots
# the canonical action-expert data config (config/data/simmix*.json) already references. Re-run
# is idempotent: existing parquet is skipped and only task_index + tasks.jsonl get backfilled.
: "${EGODEX:?Set EGODEX to the source directory}"
PART="${PART:-part1}"
OUT="${OUT:-$REPO/canonical_action/out/egodex2aligned/egodex_${PART}}"
WORKERS="${WORKERS:-60}"

echo "[egodex-cluster] PART=$PART OUT=$OUT WORKERS=$WORKERS"
python -m canonical_action.data.egodex2aligned \
  --src "$EGODEX/$PART" --out "$OUT" \
  --max-tasks 0 --max-episodes-per-task 0 --workers "$WORKERS"
echo "[egodex-cluster] PART=$PART DONE"
