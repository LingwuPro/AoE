#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WEIGHTS_ROOT="$PROJECT_ROOT/work_dirs/train_libero_aoe/checkpoints/weights"
CHECKPOINT=${FASTWAM_CHECKPOINT:-}
GPUS=${GPUS:-8}
ORIGINAL_TEST_NUM=${ORIGINAL_TEST_NUM:-50}

if [[ -z "${VIRTUAL_ENV:-}${CONDA_PREFIX:-}" && -f "$PROJECT_ROOT/.venv/bin/activate" ]]; then
    source "$PROJECT_ROOT/.venv/bin/activate"
fi
export DEBUG_MODE="${DEBUG_MODE:-0}"

if [[ -z "$CHECKPOINT" ]]; then
    shopt -s nullglob
    CANDIDATES=("$WEIGHTS_ROOT"/step_*.pt)
    shopt -u nullglob
    if (( ${#CANDIDATES[@]} == 0 )); then
        echo "No FastWAM LIBERO checkpoint found under $WEIGHTS_ROOT; set FASTWAM_CHECKPOINT explicitly" >&2
        exit 2
    fi
    mapfile -t CANDIDATES < <(printf '%s\n' "${CANDIDATES[@]}" | sort -V)
    CHECKPOINT=${CANDIDATES[-1]}
fi
if [[ ! -f "$CHECKPOINT" ]]; then
    echo "FastWAM LIBERO checkpoint is missing: $CHECKPOINT" >&2
    exit 2
fi
REVISION=$(basename "$CHECKPOINT" .pt)
CHECKPOINT_ID=${CHECKPOINT_ID:-aoe-fastwam-libero@$REVISION}
EVAL_ROOT=${EVAL_ROOT:-$PROJECT_ROOT/work_dirs/eval_libero_and_plus_$REVISION}
export FASTWAM_CHECKPOINT="$CHECKPOINT"
export EVAL_ROOT

PROTOCOL=original \
CHECKPOINT_ID="$CHECKPOINT_ID" \
GPUS="$GPUS" \
TEST_NUM="$ORIGINAL_TEST_NUM" \
bash "$PROJECT_ROOT/scripts/eval_libero.sh" "$@"

env -u TEST_NUM -u LIBERO_ROOT -u LIBERO_CONFIG_PATH \
    PROTOCOL=plus \
    CHECKPOINT_ID="$CHECKPOINT_ID" \
    GPUS="$GPUS" \
    bash "$PROJECT_ROOT/scripts/eval_libero_plus.sh" "$@"
