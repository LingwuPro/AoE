#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VENDOR_ROOT="$PROJECT_ROOT/vendor"
ORIGINAL_LIBERO_ROOT="${ORIGINAL_LIBERO_ROOT:-$PROJECT_ROOT/../external/LIBERO}"
PLUS_LIBERO_ROOT="${PLUS_LIBERO_ROOT:-$PROJECT_ROOT/../external/LIBERO-Plus}"
LIBERO_DATA_ROOT="${LIBERO_DATA_ROOT:-$PROJECT_ROOT/../data/libero}"
PROTOCOL=${PROTOCOL:-original}
CHECKPOINT=${FASTWAM_CHECKPOINT:?Set FASTWAM_CHECKPOINT}
DATASET_STATS=${FASTWAM_LIBERO_STATS:-$PROJECT_ROOT/work_dirs/data_contract/libero/dataset_stats.json}
GPUS=${GPUS:-4}
PARENT_CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}
SUITES=(libero_10 libero_goal libero_spatial libero_object)
EVAL_PIDS=()

if [[ -z "${VIRTUAL_ENV:-}${CONDA_PREFIX:-}" && -f "$PROJECT_ROOT/.venv/bin/activate" ]]; then
    source "$PROJECT_ROOT/.venv/bin/activate"
fi
export DEBUG_MODE="${DEBUG_MODE:-0}"
export GIT_PYTHON_REFRESH=quiet
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export DIFFSYNTH_MODEL_BASE_PATH="$PROJECT_ROOT/checkpoints"
export FASTWAM_LIBERO_ROOT="${FASTWAM_LIBERO_ROOT:-$LIBERO_DATA_ROOT}"
export FASTWAM_LIBERO_STATS="$DATASET_STATS"
export FASTWAM_LIBERO_GEOMETRY_INDEX="${FASTWAM_LIBERO_GEOMETRY_INDEX:-$PROJECT_ROOT/work_dirs/geometry/libero/libero_index.jsonl}"
export FASTWAM_TEXT_CACHE_ROOT="${FASTWAM_TEXT_CACHE_ROOT:-$PROJECT_ROOT/work_dirs/text_embeds_cache}"
export FASTWAM_ACTION_DIT="${FASTWAM_ACTION_DIT:-$PROJECT_ROOT/checkpoints/ActionDiT_linear_interp_Wan22_alphascale_1024hdim.pt}"

case "$PROTOCOL" in
    original)
        LIBERO_ROOT=${LIBERO_ROOT:-$ORIGINAL_LIBERO_ROOT}
        export LIBERO_CONFIG_PATH="${LIBERO_CONFIG_PATH:-$PROJECT_ROOT/work_dirs/libero_config}"
        OUTPUT_ROOT=${EVAL_ROOT:-$PROJECT_ROOT/work_dirs/eval}/libero
        ;;
    plus)
        LIBERO_ROOT=${LIBERO_ROOT:-$PLUS_LIBERO_ROOT}
        export LIBERO_CONFIG_PATH="${LIBERO_CONFIG_PATH:-$LIBERO_ROOT/libero}"
        OUTPUT_ROOT=${EVAL_ROOT:-$PROJECT_ROOT/work_dirs/eval}/libero_plus
        if [[ -z "${CHECKPOINT_ID:-}" ]]; then
            echo "CHECKPOINT_ID=NAME@REVISION is required for LIBERO-Plus" >&2
            exit 2
        fi
        ;;
    *)
        echo "PROTOCOL must be original or plus, got: $PROTOCOL" >&2
        exit 2
        ;;
esac

VISIBLE_GPUS=$(python -c 'import torch; print(torch.cuda.device_count())')
if (( GPUS < 1 || GPUS > 8 || GPUS > VISIBLE_GPUS )); then
    echo "GPUS must be between 1 and min(8, visible GPUs=$VISIBLE_GPUS), got $GPUS" >&2
    exit 2
fi
if (( GPUS > 4 && GPUS != 8 )); then
    echo "GPUS values above 4 require GPUS=8 so every LIBERO suite has exactly two shards" >&2
    exit 2
fi
if (( GPUS == 8 )) && [[ -z "${CHECKPOINT_ID:-}" ]]; then
    echo "CHECKPOINT_ID=NAME@REVISION is required for stable 8-GPU aggregation" >&2
    exit 2
fi
GPU_DEVICES=()
if [[ -n "$PARENT_CUDA_VISIBLE_DEVICES" ]]; then
    IFS=',' read -r -a GPU_DEVICES <<< "$PARENT_CUDA_VISIBLE_DEVICES"
else
    for ((worker = 0; worker < VISIBLE_GPUS; worker++)); do
        GPU_DEVICES+=("$worker")
    done
fi
if (( ${#GPU_DEVICES[@]} < GPUS )); then
    echo "CUDA_VISIBLE_DEVICES exposes ${#GPU_DEVICES[@]} entries, fewer than GPUS=$GPUS" >&2
    exit 2
fi
if [[ ! -e "$CHECKPOINT" ]]; then
    echo "FastWAM checkpoint is missing: $CHECKPOINT" >&2
    exit 2
fi
if [[ ! -f "$DATASET_STATS" ]]; then
    echo "FastWAM LIBERO dataset stats are missing: $DATASET_STATS" >&2
    exit 2
fi
if [[ ! -d "$LIBERO_ROOT" ]]; then
    echo "LIBERO root is missing: $LIBERO_ROOT" >&2
    exit 2
fi

export PYTHONPATH="$PROJECT_ROOT/..:$PROJECT_ROOT/src:$VENDOR_ROOT:$VENDOR_ROOT/src:$VENDOR_ROOT/experiments/libero:$LIBERO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$OUTPUT_ROOT/logs"
COMMON_ARGS=(
    --protocol "$PROTOCOL"
    --checkpoint "$CHECKPOINT"
    --dataset-stats "$DATASET_STATS"
    --out-dir "$OUTPUT_ROOT"
)
if [[ -n "${TEST_NUM:-}" ]]; then
    COMMON_ARGS+=(--test-num "$TEST_NUM")
fi
if [[ -n "${CHECKPOINT_ID:-}" ]]; then
    COMMON_ARGS+=(--checkpoint-id "$CHECKPOINT_ID")
fi
if [[ -n "${TASK_CLASSIFICATION:-}" ]]; then
    COMMON_ARGS+=(--task-classification "$TASK_CLASSIFICATION")
fi

COORDINATED_RUN=0
if [[ -n "${CHECKPOINT_ID:-}" ]]; then
    COORDINATED_RUN=1
    for suite in "${SUITES[@]}"; do
        python "$PROJECT_ROOT/tools/eval_libero.py" \
            --libero-benchmark "$suite" \
            --summary-only \
            "${COMMON_ARGS[@]}" \
            "$@" \
            >"$OUTPUT_ROOT/logs/initialize_${suite}.log" 2>&1
    done
fi

for ((worker = 0; worker < GPUS; worker++)); do
    (
        device=${GPU_DEVICES[$worker]}
        export CUDA_VISIBLE_DEVICES="$device"
        export MUJOCO_EGL_DEVICE_ID=0
        if (( GPUS == 8 )); then
            suite_index=$((worker % ${#SUITES[@]}))
            shard_index=$((worker / ${#SUITES[@]}))
            suite=${SUITES[$suite_index]}
            python "$PROJECT_ROOT/tools/eval_libero.py" \
                --libero-benchmark "$suite" \
                --gpu-id 0 \
                --worker-index "$shard_index" \
                --worker-count 2 \
                "${COMMON_ARGS[@]}" \
                "$@" \
                >"$OUTPUT_ROOT/logs/eval_${worker}_${suite}.log" 2>&1
        else
            for ((suite_index = worker; suite_index < ${#SUITES[@]}; suite_index += GPUS)); do
                suite=${SUITES[$suite_index]}
                python "$PROJECT_ROOT/tools/eval_libero.py" \
                    --libero-benchmark "$suite" \
                    --gpu-id 0 \
                    "${COMMON_ARGS[@]}" \
                    "$@" \
                    >"$OUTPUT_ROOT/logs/eval_${worker}_${suite}.log" 2>&1
            done
        fi
    ) &
    EVAL_PIDS+=("$!")
done

status=0
for pid in "${EVAL_PIDS[@]}"; do
    wait "$pid" || status=$?
done
if (( COORDINATED_RUN == 1 )); then
    for suite in "${SUITES[@]}"; do
        python "$PROJECT_ROOT/tools/eval_libero.py" \
            --libero-benchmark "$suite" \
            --summary-only \
            "${COMMON_ARGS[@]}" \
            "$@" \
            >"$OUTPUT_ROOT/logs/finalize_${suite}.log" 2>&1 || status=$?
    done
fi
exit "$status"
