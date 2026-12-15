#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VENDOR_ROOT="$PROJECT_ROOT/vendor"
LIBERO_SOURCE_DEFAULT="$PROJECT_ROOT/../data/libero"
LIBERO_RUNTIME_DEFAULT="$PROJECT_ROOT/../external/LIBERO"
ROBOTWIN_ROOT_DEFAULT="$PROJECT_ROOT/../external/RoboTwin"
ROBOTWIN_DOWNLOAD_DEFAULT="$PROJECT_ROOT/work_dirs/official_fastwam_data/robotwin2.0"
LIBERO_STATS_DEFAULT="$PROJECT_ROOT/work_dirs/data_contract/libero/dataset_stats.json"
TEACHER_ROOT_DEFAULT="${AOE_TEACHER_RUN_DIR:-$PROJECT_ROOT/../checkpoints/AoE-Native}"
TEXT_MODEL_DEFAULT="$PROJECT_ROOT/checkpoints/Wan2.2-TI2V-5B-Diffusers/text_encoder"
TEXT_TOKENIZER_DEFAULT="$PROJECT_ROOT/checkpoints/Wan2.2-TI2V-5B-Diffusers/tokenizer"

if [[ -z "${VIRTUAL_ENV:-}${CONDA_PREFIX:-}" && -f "$PROJECT_ROOT/.venv/bin/activate" ]]; then
    source "$PROJECT_ROOT/.venv/bin/activate"
fi
export DEBUG_MODE="${DEBUG_MODE:-0}"
export GIT_PYTHON_REFRESH=quiet
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$PROJECT_ROOT/work_dirs/hf_datasets_cache}"
export PYTHONPATH="$PROJECT_ROOT/../:$PROJECT_ROOT/src:$VENDOR_ROOT:$VENDOR_ROOT/src:${LIBERO_RUNTIME_ROOT:-$LIBERO_RUNTIME_DEFAULT}${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export DIFFSYNTH_MODEL_BASE_PATH="$PROJECT_ROOT/checkpoints"

configure_cuda_home() {
    if [[ -n "${CUDA_HOME:-}" && -x "$CUDA_HOME/bin/nvcc" ]]; then
        return 0
    fi
    local system_nvcc
    system_nvcc="$(command -v nvcc || true)"
    if [[ -n "$system_nvcc" ]]; then
        export CUDA_HOME="$(dirname "$(dirname "$system_nvcc")")"
        return 0
    fi
    local fallback="$PROJECT_ROOT/work_dirs/cuda_toolkit"
    if [[ -x "$fallback/bin/nvcc" ]]; then
        export CUDA_HOME="$fallback"
        return 0
    fi
    return 1
}

prepare_cuda_toolkit() {
    if configure_cuda_home; then
        return
    fi
    local archive="$PROJECT_ROOT/work_dirs/cuda_toolkit_probe/cuda-nvcc-tools-12.8.93-0.conda"
    mkdir -p "$(dirname "$archive")"
    curl -fL --retry 5 \
        -o "$archive" \
        "${FASTWAM_NVCC_URL:-https://api.anaconda.org/download/nvidia/cuda-nvcc-tools/12.8.93/linux-64/cuda-nvcc-tools-12.8.93-0.conda}"
    python "$PROJECT_ROOT/tools/extract_conda_package.py" \
        --archive "$archive" \
        --output "$PROJECT_ROOT/work_dirs/cuda_toolkit"
    configure_cuda_home
    "$CUDA_HOME/bin/nvcc" -V
}

require_file() {
    if [[ ! -f "$1" ]]; then
        echo "Required file is missing: $1" >&2
        exit 2
    fi
}

require_dir() {
    if [[ ! -d "$1" ]]; then
        echo "Required directory is missing: $1" >&2
        exit 2
    fi
}

wait_for_file() {
    local path=$1
    local attempt
    for ((attempt = 0; attempt < 1800; attempt++)); do
        if [[ -f "$path" ]]; then
            return
        fi
        sleep 2
    done
    echo "Timed out waiting for $path" >&2
    exit 2
}

VISIBLE_GPUS="$(python -c 'import torch; print(torch.cuda.device_count())')"
REQUESTED_GPUS="${GPUS:-$VISIBLE_GPUS}"
if [[ ! "$REQUESTED_GPUS" =~ ^[1-9][0-9]*$ ]]; then
    echo "Specify a positive GPUS count and check CUDA visibility." >&2
    exit 2
fi
if (( VISIBLE_GPUS <= 0 )); then
    echo "No CUDA devices are visible" >&2
    exit 2
fi
if (( REQUESTED_GPUS > VISIBLE_GPUS )); then
    echo "Requested $REQUESTED_GPUS GPUs, but only $VISIBLE_GPUS are visible" >&2
    exit 2
fi
NPROC_PER_NODE="$REQUESTED_GPUS"
NODE_RANK="${NODE_RANK:-0}"
NNODES="${NNODES:-1}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29500}"
EXPECTED_NNODES="${EXPECTED_NNODES:-0}"
case "$EXPECTED_NNODES" in ''|*[!0-9]*) echo "Invalid expected node count: $EXPECTED_NNODES" >&2; exit 2 ;; esac
if [[ -n "${AFO_ENV_CLUSTER_SPEC:-}" ]]; then
    if ! CLUSTER_OUTPUT="$(python -c 'import json, os; spec=json.loads(os.environ["AFO_ENV_CLUSTER_SPEC"]); role=spec["role"]; assert role == "worker", role; workers=spec[role]; host, ports=workers[0].split(":", 1); print(spec["index"]); print(len(workers)); print(host); print(ports.split(",", 1)[0])')"; then
        echo "Invalid AFO_ENV_CLUSTER_SPEC" >&2
        exit 2
    fi
    mapfile -t CLUSTER_FIELDS <<< "$CLUSTER_OUTPUT"
    if (( ${#CLUSTER_FIELDS[@]} != 4 )); then
        echo "Incomplete AFO_ENV_CLUSTER_SPEC" >&2
        exit 2
    fi
    NODE_RANK="${CLUSTER_FIELDS[0]}"
    NNODES="${CLUSTER_FIELDS[1]}"
    MASTER_ADDR="${CLUSTER_FIELDS[2]}"
    MASTER_PORT="${CLUSTER_FIELDS[3]}"
fi
case "$NODE_RANK" in ''|*[!0-9]*) echo "Invalid node rank: $NODE_RANK" >&2; exit 2 ;; esac
case "$NNODES" in ''|*[!0-9]*) echo "Invalid node count: $NNODES" >&2; exit 2 ;; esac
case "$MASTER_PORT" in ''|*[!0-9]*) echo "Invalid master port: $MASTER_PORT" >&2; exit 2 ;; esac
if (( NODE_RANK >= NNODES )); then
    echo "Node rank $NODE_RANK is outside node count $NNODES" >&2
    exit 2
fi
if (( EXPECTED_NNODES > 0 && NNODES != EXPECTED_NNODES )); then
    echo "Expected $EXPECTED_NNODES nodes, but topology contains $NNODES" >&2
    exit 2
fi
WORLD_SIZE=$((NNODES * NPROC_PER_NODE))
echo "Distributed topology: node=$NODE_RANK/$NNODES, gpus_per_node=$NPROC_PER_NODE, master=$MASTER_ADDR:$MASTER_PORT"

export FASTWAM_LIBERO_ROOT="${FASTWAM_LIBERO_ROOT:-$LIBERO_SOURCE_DEFAULT}"
export FASTWAM_LIBERO_STATS="${FASTWAM_LIBERO_STATS:-$LIBERO_STATS_DEFAULT}"
export FASTWAM_ROBOTWIN_DATASET="${FASTWAM_ROBOTWIN_DATASET:-$ROBOTWIN_DOWNLOAD_DEFAULT/robotwin2.0}"
export FASTWAM_ROBOTWIN_STATS="${FASTWAM_ROBOTWIN_STATS:-$ROBOTWIN_DOWNLOAD_DEFAULT/dataset_stats.json}"
export FASTWAM_TEXT_CACHE_ROOT="${FASTWAM_TEXT_CACHE_ROOT:-$PROJECT_ROOT/work_dirs/text_embeds_cache}"
export FASTWAM_LIBERO_GEOMETRY_INDEX="${FASTWAM_LIBERO_GEOMETRY_INDEX:-$PROJECT_ROOT/work_dirs/geometry/libero/libero_index.jsonl}"
export FASTWAM_ROBOTWIN_GEOMETRY_INDEX="${FASTWAM_ROBOTWIN_GEOMETRY_INDEX:-$PROJECT_ROOT/work_dirs/geometry/robotwin/robotwin_index.jsonl}"
export FASTWAM_ACTION_DIT="${FASTWAM_ACTION_DIT:-$PROJECT_ROOT/checkpoints/ActionDiT_linear_interp_Wan22_alphascale_1024hdim.pt}"
export FASTWAM_TEXT_MODEL="${FASTWAM_TEXT_MODEL:-$TEXT_MODEL_DEFAULT}"
export FASTWAM_TEXT_TOKENIZER="${FASTWAM_TEXT_TOKENIZER:-$TEXT_TOKENIZER_DEFAULT}"
export AOE_TEACHER_CHECKPOINT="${AOE_TEACHER_CHECKPOINT:-$TEACHER_ROOT_DEFAULT/aoe_teacher_final.pt}"
export AOE_TEACHER_CONFIDENCE="${AOE_TEACHER_CONFIDENCE:-$TEACHER_ROOT_DEFAULT/aoe_teacher_confidence.json}"

prepare_action_dit() {
    if [[ -f "$FASTWAM_ACTION_DIT" ]]; then
        return
    fi
    python "$PROJECT_ROOT/tools/preprocess_action_dit.py" \
        --model-config "$VENDOR_ROOT/configs/model/fastwam.yaml" \
        --output "$FASTWAM_ACTION_DIT" \
        --device cuda:0
}

precompute_text() {
    local task=$1
    require_dir "$FASTWAM_TEXT_MODEL"
    require_dir "$FASTWAM_TEXT_TOKENIZER"
    local dataset_args=()
    if [[ "$task" == libero ]]; then
        dataset_args=(
            --dataset "$FASTWAM_LIBERO_ROOT/libero_spatial_no_noops_1.0.0_lerobot"
            --dataset "$FASTWAM_LIBERO_ROOT/libero_object_no_noops_1.0.0_lerobot"
            --dataset "$FASTWAM_LIBERO_ROOT/libero_goal_no_noops_1.0.0_lerobot"
            --dataset "$FASTWAM_LIBERO_ROOT/libero_10_no_noops_1.0.0_lerobot"
        )
    else
        dataset_args=(--dataset "$FASTWAM_ROBOTWIN_DATASET")
    fi
    python -m torch.distributed.run --standalone --nproc_per_node="$NPROC_PER_NODE" \
        "$PROJECT_ROOT/tools/precompute_text_embeds.py" \
        "${dataset_args[@]}" \
        --cache-dir "$FASTWAM_TEXT_CACHE_ROOT/$task" \
        --model "$FASTWAM_TEXT_MODEL" \
        --tokenizer "$FASTWAM_TEXT_TOKENIZER"
}

prepare_libero() {
    require_dir "$FASTWAM_LIBERO_ROOT"
    if [[ ! -f "$FASTWAM_LIBERO_GEOMETRY_INDEX" || "${REFRESH_GEOMETRY:-0}" == "1" ]]; then
        local geometry_root
        geometry_root="$(dirname "$FASTWAM_LIBERO_GEOMETRY_INDEX")"
        local geometry_marker="$geometry_root/.ready_libero_${MASTER_ADDR}_${MASTER_PORT}"
        if (( NODE_RANK == 0 )); then
            export MUJOCO_GL=egl
            export PYOPENGL_PLATFORM=egl
            export MUJOCO_EGL_DEVICE_ID=0
            export LIBERO_CONFIG_PATH="${LIBERO_CONFIG_PATH:-$PROJECT_ROOT/work_dirs/libero_config}"
            python "$PROJECT_ROOT/tools/setup_libero_config.py" \
                --libero-root "${LIBERO_RUNTIME_ROOT:-$LIBERO_RUNTIME_DEFAULT}" \
                --datasets-root "$FASTWAM_LIBERO_ROOT" \
                --output "$LIBERO_CONFIG_PATH"
            python "$PROJECT_ROOT/tools/collect_geometry.py" \
                --benchmark libero \
                --source-root "$FASTWAM_LIBERO_ROOT" \
                --output-root "$geometry_root"
            touch "$geometry_marker"
        else
            wait_for_file "$geometry_marker"
        fi
    fi
    require_file "$FASTWAM_LIBERO_GEOMETRY_INDEX"
    precompute_text libero
    local stats_path="$FASTWAM_LIBERO_STATS"
    if [[ ! -f "$stats_path" ]]; then
        stats_path=""
    fi
    FASTWAM_LIBERO_STATS="$stats_path" DEBUG_MODE=1 python "$PROJECT_ROOT/tools/verify_data_contract.py" --task libero --samples 3
    require_file "$FASTWAM_LIBERO_STATS"
}

verify_full_robotwin_dataset() {
    local info_path="$FASTWAM_ROBOTWIN_DATASET/meta/info.json"
    require_file "$info_path"
    python - "$info_path" <<'PY'
import json
import sys
from pathlib import Path

info_path = Path(sys.argv[1])
total_episodes = int(json.loads(info_path.read_text(encoding="utf-8"))["total_episodes"])
episodes_per_task = 50 + 500
expected_tasks = 50
expected_episodes = expected_tasks * episodes_per_task
if total_episodes != expected_episodes:
    raise ValueError(
        f"FastWAM RoboTwin must contain {expected_tasks} full tasks and {expected_episodes} episodes, "
        f"got {total_episodes}: {info_path}"
    )
print(json.dumps({"robotwin_tasks": expected_tasks, "robotwin_episodes": total_episodes}))
PY
}

download_robotwin() {
    if [[ -f "$FASTWAM_ROBOTWIN_DATASET/meta/info.json" && -f "$FASTWAM_ROBOTWIN_STATS" ]]; then
        verify_full_robotwin_dataset
        return
    fi
    mkdir -p "$ROBOTWIN_DOWNLOAD_DEFAULT/archive" "$ROBOTWIN_DOWNLOAD_DEFAULT"
    huggingface-cli download yuanty/robotwin2.0-fastwam \
        --repo-type dataset \
        --local-dir "$ROBOTWIN_DOWNLOAD_DEFAULT/archive"
    huggingface-cli download yuanty/fastwam \
        robotwin_uncond_3cam_384_dataset_stats.json \
        --local-dir "$ROBOTWIN_DOWNLOAD_DEFAULT/release"
    if [[ ! -f "$FASTWAM_ROBOTWIN_DATASET/meta/info.json" ]]; then
        mapfile -t PARTS < <(find "$ROBOTWIN_DOWNLOAD_DEFAULT/archive" -maxdepth 1 -name 'robotwin2.0.tar.gz.part-*' -type f | sort)
        if (( ${#PARTS[@]} == 0 )); then
            echo "No RoboTwin archive parts were downloaded" >&2
            exit 2
        fi
        cat "${PARTS[@]}" | tar -xzf - -C "$ROBOTWIN_DOWNLOAD_DEFAULT"
    fi
    cp "$ROBOTWIN_DOWNLOAD_DEFAULT/release/robotwin_uncond_3cam_384_dataset_stats.json" "$FASTWAM_ROBOTWIN_STATS"
    require_file "$FASTWAM_ROBOTWIN_DATASET/meta/info.json"
    require_file "$FASTWAM_ROBOTWIN_STATS"
    verify_full_robotwin_dataset
}

prepare_robotwin() {
    download_robotwin
    require_dir "${ROBOTWIN_ROOT:-$ROBOTWIN_ROOT_DEFAULT}"
    if [[ ! -f "$FASTWAM_ROBOTWIN_GEOMETRY_INDEX" || "${REFRESH_GEOMETRY:-0}" == "1" ]]; then
        local geometry_root
        geometry_root="$(dirname "$FASTWAM_ROBOTWIN_GEOMETRY_INDEX")"
        local geometry_marker="$geometry_root/.ready_robotwin_${MASTER_ADDR}_${MASTER_PORT}"
        if (( NODE_RANK == 0 )); then
            python "$PROJECT_ROOT/tools/collect_geometry.py" \
                --benchmark robotwin \
                --source-root "$FASTWAM_ROBOTWIN_DATASET" \
                --robotwin-root "${ROBOTWIN_ROOT:-$ROBOTWIN_ROOT_DEFAULT}" \
                --output-root "$geometry_root"
            touch "$geometry_marker"
        else
            wait_for_file "$geometry_marker"
        fi
    fi
    require_file "$FASTWAM_ROBOTWIN_GEOMETRY_INDEX"
    precompute_text robotwin
    DEBUG_MODE=1 python "$PROJECT_ROOT/tools/verify_data_contract.py" --task robotwin --samples 3
}

train_world_model() {
    local benchmark=$1
    local mode=$2
    local task="$benchmark"
    local run_name="${benchmark}_aoe"
    if [[ "$mode" == baseline ]]; then
        task="${benchmark}_baseline"
        run_name="${benchmark}_baseline"
    fi
    if ! configure_cuda_home; then
        echo "CUDA toolkit is missing; run prepare_all before training" >&2
        exit 2
    fi
    require_file "$FASTWAM_ACTION_DIT"
    if [[ "$benchmark" == libero ]]; then
        require_dir "$FASTWAM_LIBERO_ROOT"
        require_file "$FASTWAM_LIBERO_STATS"
        require_file "$FASTWAM_LIBERO_GEOMETRY_INDEX"
    else
        require_dir "$FASTWAM_ROBOTWIN_DATASET"
        require_file "$FASTWAM_ROBOTWIN_STATS"
        require_file "$FASTWAM_ROBOTWIN_GEOMETRY_INDEX"
        verify_full_robotwin_dataset
    fi
    if [[ "$mode" == aoe ]]; then
        require_file "$AOE_TEACHER_CHECKPOINT"
        require_file "$AOE_TEACHER_CONFIDENCE"
    fi
    export RUN_DIR="${RUN_DIR:-$PROJECT_ROOT/work_dirs/train_$run_name}"
    local smoke_overrides=()
    if [[ -n "${FASTWAM_BATCH_SIZE:-}" ]]; then
        smoke_overrides+=("batch_size=$FASTWAM_BATCH_SIZE")
    fi
    if [[ -n "${FASTWAM_GRADIENT_ACCUMULATION_STEPS:-}" ]]; then
        smoke_overrides+=("gradient_accumulation_steps=$FASTWAM_GRADIENT_ACCUMULATION_STEPS")
    fi
    if [[ -n "${FASTWAM_MAX_STEPS:-}" ]]; then
        smoke_overrides+=("max_steps=$FASTWAM_MAX_STEPS")
    fi
    if [[ -n "${FASTWAM_LOG_EVERY:-}" ]]; then
        smoke_overrides+=("log_every=$FASTWAM_LOG_EVERY")
    fi
    if [[ -n "${FASTWAM_SAVE_EVERY:-}" ]]; then
        smoke_overrides+=("save_every=$FASTWAM_SAVE_EVERY")
    fi
    if [[ -n "${FASTWAM_EVAL_EVERY:-}" ]]; then
        smoke_overrides+=("eval_every=$FASTWAM_EVAL_EVERY")
    fi
    if [[ -n "${FASTWAM_RESUME:-}" ]]; then
        require_dir "$FASTWAM_RESUME"
        smoke_overrides+=("resume=$FASTWAM_RESUME")
    fi
    cd "$VENDOR_ROOT"
    python -m accelerate.commands.launch \
        --config_file "$VENDOR_ROOT/scripts/accelerate_configs/accelerate_zero1_ds.yaml" \
        --deepspeed_multinode_launcher standard \
        --num_processes "$WORLD_SIZE" \
        --num_machines "$NNODES" \
        --machine_rank "$NODE_RANK" \
        --main_process_ip "$MASTER_ADDR" \
        --main_process_port "$MASTER_PORT" \
        "$PROJECT_ROOT/tools/train.py" \
        "task=$task" \
        "output_dir=$RUN_DIR" \
        "num_workers=${NUM_WORKERS:-8}" \
        "${smoke_overrides[@]}"
}

case "${1:-}" in
    prepare_cuda_toolkit) prepare_cuda_toolkit ;;
    prepare_action_dit) prepare_action_dit ;;
    prepare_libero) prepare_libero ;;
    download_robotwin) download_robotwin ;;
    prepare_robotwin) prepare_robotwin ;;
    prepare_all) prepare_cuda_toolkit; prepare_action_dit; prepare_libero; prepare_robotwin ;;
    train_libero) train_world_model libero aoe ;;
    train_robotwin) train_world_model robotwin aoe ;;
    train_libero_baseline) train_world_model libero baseline ;;
    train_robotwin_baseline) train_world_model robotwin baseline ;;
    *) echo "Usage: $0 {prepare_cuda_toolkit|prepare_action_dit|prepare_libero|download_robotwin|prepare_robotwin|prepare_all|train_libero|train_robotwin|train_libero_baseline|train_robotwin_baseline}" >&2; exit 2 ;;
esac
