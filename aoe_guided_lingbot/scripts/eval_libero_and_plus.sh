#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BASE_MODEL="${LINGBOT_PRETRAINED_MODEL:-$PROJECT_ROOT/checkpoints/lingbot-va-base}"
TRAINED_CHECKPOINT=${LINGBOT_EVAL_CHECKPOINT:-$PROJECT_ROOT/work_dirs/train_libero/checkpoints/checkpoint_step_5000}
REVISION=$(basename "$TRAINED_CHECKPOINT")
REVISION=${REVISION#checkpoint_}
MODEL_ROOT=${LINGBOT_INFERENCE_MODEL:-$PROJECT_ROOT/work_dirs/assembled_libero_$REVISION}
EVAL_ROOT=${EVAL_ROOT:-$PROJECT_ROOT/work_dirs/eval_libero_and_plus_$REVISION}
CHECKPOINT_ID=${CHECKPOINT_ID:-aoe-lingbot-libero@$REVISION}
GPUS=${GPUS:-8}
ORIGINAL_TEST_NUM=${ORIGINAL_TEST_NUM:-50}
ORIGINAL_START_PORT=${START_PORT:-29056}
ORIGINAL_MASTER_PORT=${MASTER_PORT:-29156}
PLUS_START_PORT=${PLUS_START_PORT:-$((ORIGINAL_START_PORT + 200))}
PLUS_MASTER_PORT=${PLUS_MASTER_PORT:-$((ORIGINAL_MASTER_PORT + 200))}

if [[ -z "${VIRTUAL_ENV:-}${CONDA_PREFIX:-}" && -f "$PROJECT_ROOT/.venv/bin/activate" ]]; then
    source "$PROJECT_ROOT/.venv/bin/activate"
fi
export DEBUG_MODE="${DEBUG_MODE:-0}"

if [[ -z "${LINGBOT_INFERENCE_MODEL:-}" ]]; then
    python "$PROJECT_ROOT/tools/assemble_checkpoint.py" \
        --base "$BASE_MODEL" \
        --trained "$TRAINED_CHECKPOINT" \
        --output "$MODEL_ROOT"
fi
if [[ ! -f "$MODEL_ROOT/transformer/config.json" ]]; then
    echo "Assembled LingBot transformer config is missing: $MODEL_ROOT/transformer/config.json" >&2
    exit 2
fi
shopt -s nullglob
MODEL_WEIGHTS=("$MODEL_ROOT"/transformer/*.safetensors)
shopt -u nullglob
if (( ${#MODEL_WEIGHTS[@]} == 0 )); then
    echo "Assembled LingBot transformer weights are missing: $MODEL_ROOT/transformer" >&2
    exit 2
fi
export LINGBOT_INFERENCE_MODEL="$MODEL_ROOT"
export EVAL_ROOT

PROTOCOL=original \
CHECKPOINT_ID="$CHECKPOINT_ID" \
GPUS="$GPUS" \
TEST_NUM="$ORIGINAL_TEST_NUM" \
START_PORT="$ORIGINAL_START_PORT" \
MASTER_PORT="$ORIGINAL_MASTER_PORT" \
bash "$PROJECT_ROOT/scripts/eval_libero.sh" "$@"

env -u TEST_NUM -u LIBERO_ROOT -u LIBERO_CONFIG_PATH \
    PROTOCOL=plus \
    CHECKPOINT_ID="$CHECKPOINT_ID" \
    GPUS="$GPUS" \
    START_PORT="$PLUS_START_PORT" \
    MASTER_PORT="$PLUS_MASTER_PORT" \
    bash "$PROJECT_ROOT/scripts/eval_libero_plus.sh" "$@"
