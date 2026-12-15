#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VENDOR_ROOT="$PROJECT_ROOT/vendor/lingbot-va"
BOOTSTRAP_CKPT="${BOOTSTRAP_CKPT:-$PROJECT_ROOT/../checkpoints/AoE-Base/aoe_base.pt}"
BASE_MODEL="${LINGBOT_PRETRAINED_MODEL:-$PROJECT_ROOT/checkpoints/lingbot-va-base}"
TEACHER_RUN_DIR_DEFAULT="${AOE_TEACHER_RUN_DIR:-$PROJECT_ROOT/work_dirs/stage1_teacher_bs256_100k}"
LIBERO_SOURCE_DEFAULT="$PROJECT_ROOT/../data/libero"
ROBOTWIN_SOURCE_DEFAULT="$PROJECT_ROOT/../data/robotwin"
ROBOTWIN_NATIVE_SOURCE_DEFAULT="$PROJECT_ROOT/work_dirs/official_robotwin_dataset"
ROBOTWIN_TASK_LIST="$PROJECT_ROOT/configs/robotwin_train_tasks.txt"
ROBOTWIN_EXPECTED_TASKS=50
ROBOTWIN_EXPECTED_EPISODES=27500
LIBERO_ROOT_DEFAULT="$PROJECT_ROOT/../external/LIBERO"
ROBOTWIN_ROOT_DEFAULT="$PROJECT_ROOT/../external/RoboTwin"

if [[ -z "${VIRTUAL_ENV:-}${CONDA_PREFIX:-}" && -f "$PROJECT_ROOT/.venv/bin/activate" ]]; then
    source "$PROJECT_ROOT/.venv/bin/activate"
fi
export DEBUG_MODE="${DEBUG_MODE:-0}"
export LINGBOT_VENDOR_ROOT="$VENDOR_ROOT"
export PYTHONPATH="$PROJECT_ROOT/../:$PROJECT_ROOT/compat:$PROJECT_ROOT/src:$VENDOR_ROOT:$VENDOR_ROOT/wan_va${PYTHONPATH:+:$PYTHONPATH}"
python "$PROJECT_ROOT/tools/check_runtime.py"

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
    echo "Requested $REQUESTED_GPUS GPUs, but only $VISIBLE_GPUS are visible; using $VISIBLE_GPUS" >&2
fi
NPROC_PER_NODE="$REQUESTED_GPUS"
if (( NPROC_PER_NODE > VISIBLE_GPUS )); then
    NPROC_PER_NODE="$VISIBLE_GPUS"
fi
NODE_RANK="${NODE_RANK:-0}"
NNODES="${NNODES:-1}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29500}"
if [[ -n "${AFO_ENV_CLUSTER_SPEC:-}" ]]; then
    mapfile -t CLUSTER_FIELDS < <(python -c 'import json, os; spec=json.loads(os.environ["AFO_ENV_CLUSTER_SPEC"]); host, ports=spec["worker"][0].split(":", 1); print(spec["index"]); print(len(spec["worker"])); print(host); print(ports.split(",", 1)[0])')
    if (( ${#CLUSTER_FIELDS[@]} == 4 )) && [[ "${CLUSTER_FIELDS[0]}" =~ ^[0-9]+$ ]] && [[ "${CLUSTER_FIELDS[1]}" =~ ^[0-9]+$ ]]; then
        NODE_RANK="${CLUSTER_FIELDS[0]}"
        NNODES="${CLUSTER_FIELDS[1]}"
        MASTER_ADDR="${CLUSTER_FIELDS[2]}"
        MASTER_PORT="${CLUSTER_FIELDS[3]}"
    else
        echo "Ignoring incomplete AFO_ENV_CLUSTER_SPEC and using a single-node topology" >&2
    fi
fi
case "$NODE_RANK" in ''|*[!0-9]*) echo "Invalid node rank: $NODE_RANK" >&2; exit 2 ;; esac
case "$NNODES" in ''|*[!0-9]*) echo "Invalid node count: $NNODES" >&2; exit 2 ;; esac
if (( NNODES < 1 || NODE_RANK >= NNODES )); then
    echo "NODE_RANK must be in 0..NNODES-1" >&2
    exit 2
fi
if (( NNODES > 1 )); then
    TORCHRUN_ARGS=(--nnodes="$NNODES" --node_rank="$NODE_RANK" --nproc_per_node="$NPROC_PER_NODE" --master_addr="$MASTER_ADDR" --master_port="$MASTER_PORT")
else
    TORCHRUN_ARGS=(--standalone --nproc_per_node="$NPROC_PER_NODE")
fi
echo "Distributed topology: node=$NODE_RANK/$NNODES, gpus_per_node=$NPROC_PER_NODE, master=$MASTER_ADDR:$MASTER_PORT"
WORLD_SIZE=$((NNODES * NPROC_PER_NODE))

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

require_task_count() {
    local path=$1
    local expected=$2
    require_file "$path"
    local entries
    local unique_entries
    entries="$(awk 'NF {count++} END {print count + 0}' "$path")"
    unique_entries="$(awk 'NF && !seen[$0]++ {count++} END {print count + 0}' "$path")"
    if (( entries != expected || unique_entries != expected )); then
        echo "RoboTwin task list must contain $expected unique tasks, got entries=$entries unique=$unique_entries: $path" >&2
        exit 2
    fi
}

require_jsonl_count() {
    local path=$1
    local expected=$2
    require_file "$path"
    local rows
    rows="$(awk 'NF {count++} END {print count + 0}' "$path")"
    if (( rows != expected )); then
        echo "Required JSONL is incomplete: expected=$expected rows=$rows path=$path" >&2
        exit 2
    fi
}

run_torchrun() {
    python -m torch.distributed.run "${TORCHRUN_ARGS[@]}" "$@"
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

setup_libero_runtime() {
    export LIBERO_CONFIG_PATH="$PROJECT_ROOT/work_dirs/libero_config"
    export MUJOCO_GL=egl
    export PYOPENGL_PLATFORM=egl
    python "$PROJECT_ROOT/tools/setup_libero_config.py" \
        --libero-root "${LIBERO_ROOT:-$LIBERO_ROOT_DEFAULT}" \
        --output "$LIBERO_CONFIG_PATH"
}

prepare_data() {
    local benchmark=$1
    local source_var="${benchmark^^}_SOURCE_ROOT"
    local trajectory_var="${benchmark^^}_TRAJECTORY_INDEX"
    local source_default="$LIBERO_SOURCE_DEFAULT"
    if [[ "$benchmark" == robotwin ]]; then
        source_default="$ROBOTWIN_NATIVE_SOURCE_DEFAULT"
    fi
    local source_root="${!source_var:-$source_default}"
    local geometry_root="$PROJECT_ROOT/work_dirs/geometry/$benchmark"
    local trajectory_index="${!trajectory_var:-$geometry_root/${benchmark}_index.jsonl}"
    local data_root="${LINGBOT_DATA_ROOT:-$PROJECT_ROOT/work_dirs/data}"
    if [[ "$benchmark" == robotwin ]]; then
        data_root="${LINGBOT_DATA_ROOT:-$PROJECT_ROOT/work_dirs/data_native}"
    fi
    local output_root="$data_root/$benchmark"
    local refresh_geometry="${REFRESH_GEOMETRY:-0}"
    local refresh_aoe_sidecars="${REFRESH_AOE_SIDECARS:-$refresh_geometry}"
    if [[ "$benchmark" == robotwin ]]; then
        require_task_count "$ROBOTWIN_TASK_LIST" "$ROBOTWIN_EXPECTED_TASKS"
    fi
    require_dir "$source_root"
    if [[ ! -f "$trajectory_index" || "$refresh_geometry" == "1" ]]; then
        local geometry_marker="$geometry_root/.ready_${benchmark}_${MASTER_ADDR}_${MASTER_PORT}"
        if (( NODE_RANK == 0 )); then
            if [[ "$benchmark" == libero ]]; then
                setup_libero_runtime
                export PYTHONPATH="${LIBERO_ROOT:-$LIBERO_ROOT_DEFAULT}:$PYTHONPATH"
                python "$PROJECT_ROOT/tools/collect_geometry.py" \
                    --benchmark libero \
                    --source-root "$source_root" \
                    --output-root "$geometry_root"
            else
                python "$PROJECT_ROOT/tools/collect_geometry.py" \
                    --benchmark robotwin \
                    --source-root "$source_root" \
                    --robotwin-root "${ROBOTWIN_ROOT:-$ROBOTWIN_ROOT_DEFAULT}" \
                    --task-list "$ROBOTWIN_TASK_LIST" \
                    --output-root "$geometry_root"
            fi
            touch "$geometry_marker"
        else
            wait_for_file "$geometry_marker"
        fi
    fi
    require_file "$trajectory_index"
    require_dir "$BASE_MODEL"
    local task_args=()
    if [[ "$benchmark" == robotwin ]]; then
        task_args=(--task-list "$ROBOTWIN_TASK_LIST" --repair-missing-latents)
    elif [[ -n "${LINGBOT_REUSE_PREPARED_ROOT:-}" ]]; then
        task_args=(--reuse-prepared-root "$LINGBOT_REUSE_PREPARED_ROOT")
    fi
    if [[ "$refresh_aoe_sidecars" == "1" ]]; then
        task_args+=(--refresh-aoe-sidecars)
    fi
    run_torchrun "$PROJECT_ROOT/tools/prepare_lingbot_data.py" \
        --benchmark "$benchmark" \
        --source-root "$source_root" \
        --output-root "$output_root" \
        --trajectory-index "$trajectory_index" \
        --model "$BASE_MODEL" \
        "${task_args[@]}"
    local alignment_manifest="$output_root/alignment.jsonl"
    local manifest_source=(--dataset-root "$output_root")
    python "$PROJECT_ROOT/tools/build_alignment_manifest.py" \
        "${manifest_source[@]}" \
        --output "$alignment_manifest"
    if [[ "$benchmark" == robotwin ]]; then
        require_jsonl_count "$trajectory_index" "$ROBOTWIN_EXPECTED_EPISODES"
        require_jsonl_count "$alignment_manifest" "$ROBOTWIN_EXPECTED_EPISODES"
    fi
}

download_robotwin_native() {
    local output_root="${ROBOTWIN_SOURCE_ROOT:-$ROBOTWIN_NATIVE_SOURCE_DEFAULT}"
    require_task_count "$ROBOTWIN_TASK_LIST" "$ROBOTWIN_EXPECTED_TASKS"
    python "$PROJECT_ROOT/tools/download_official_robotwin.py" \
        --output "$output_root" \
        --task-list "$ROBOTWIN_TASK_LIST" \
        --workers "${DOWNLOAD_WORKERS:-32}"
}

train_teacher() {
    local pair_manifest=${AOE_PAIR_MANIFEST:-${LINGBOT_DATA_ROOT:-$PROJECT_ROOT/work_dirs/data}/combined_alignment.jsonl}
    local run_dir=${AOE_TEACHER_RUN_DIR:-$TEACHER_RUN_DIR_DEFAULT}
    local global_batch_size="${AOE_GLOBAL_BATCH_SIZE:-256}"
    local per_device_batch_size="${AOE_BATCH_SIZE:-16}"
    local distributed_batch_size=$((WORLD_SIZE * per_device_batch_size))
    if (( global_batch_size % distributed_batch_size != 0 )); then
        echo "Global batch size $global_batch_size must be divisible by world_size * per_device_batch_size ($distributed_batch_size)" >&2
        exit 2
    fi
    local accumulation_steps=$((global_batch_size / distributed_batch_size))
    echo "Teacher batch size: global=$global_batch_size, per_device=$per_device_batch_size, accumulation=$accumulation_steps"
    # The rank-zero host writes shared artifacts before the torchrun rendezvous.
    if (( NODE_RANK == 0 )); then
        python "$PROJECT_ROOT/tools/combine_manifests.py" \
            --input "${LINGBOT_DATA_ROOT:-$PROJECT_ROOT/work_dirs/data}/libero/alignment.jsonl" "${LINGBOT_DATA_ROOT:-$PROJECT_ROOT/work_dirs/data_native}/robotwin/alignment.jsonl" \
            --output "$pair_manifest"
        require_file "$pair_manifest"
    fi
    require_file "$BOOTSTRAP_CKPT"
    run_torchrun "$PROJECT_ROOT/tools/train_teacher.py" \
        --bootstrap "$BOOTSTRAP_CKPT" \
        --manifest "$pair_manifest" \
        --output "$run_dir" \
        --steps "${AOE_STEPS:-100000}" \
        --batch-size "$per_device_batch_size" \
        --global-batch-size "$global_batch_size" \
        --workers "${WORKERS:-8}" \
        --learning-rate "${AOE_LEARNING_RATE:-1e-5}" \
        --eval-interval "${AOE_EVAL_INTERVAL:-1000}" \
        --save-interval "${AOE_SAVE_INTERVAL:-1000}" \
        --validation-pairs-per-domain "${AOE_VALIDATION_PAIRS_PER_DOMAIN:-1024}"
    if (( NODE_RANK != 0 )); then
        return
    fi
    python "$PROJECT_ROOT/tools/calibrate_confidence.py" \
        --checkpoint "$run_dir/aoe_teacher_final.pt" \
        --manifest "$pair_manifest" \
        --output "$run_dir/aoe_teacher_confidence.json"
    python "$PROJECT_ROOT/tools/write_teacher_manifest.py" \
        --checkpoint "$run_dir/aoe_teacher_final.pt" \
        --confidence "$run_dir/aoe_teacher_confidence.json" \
        --alignment-manifest "$pair_manifest" \
        --output "$run_dir/aoe_teacher_manifest.json"
}

train_world_model() {
    local benchmark=$1
    local data_var="${benchmark^^}_LINGBOT_DATASET"
    local manifest_var="${benchmark^^}_LINGBOT_MANIFEST"
    local trajectory_var="${benchmark^^}_TRAJECTORY_INDEX"
    local default_data="${LINGBOT_DATA_ROOT:-$PROJECT_ROOT/work_dirs/data}/$benchmark"
    if [[ "$benchmark" == robotwin ]]; then
        default_data="${LINGBOT_DATA_ROOT:-$PROJECT_ROOT/work_dirs/data_native}/$benchmark"
    fi
    export LINGBOT_DATASET_PATH="${!data_var:-$default_data}"
    export AOE_LINGBOT_ALIGNMENT_MANIFEST="${!manifest_var:-$default_data/alignment.jsonl}"
    export AOE_TRAJECTORY_INDEX="${!trajectory_var:-$PROJECT_ROOT/work_dirs/geometry/$benchmark/${benchmark}_index.jsonl}"
    export LINGBOT_EMPTY_EMBEDDING="$LINGBOT_DATASET_PATH/empty_emb.pt"
    export LINGBOT_PRETRAINED_MODEL="$BASE_MODEL"
    local suffix=""
    if [[ "${WM_OBJECTIVE:-vita}" == "native" ]]; then suffix="_native"; fi
    export RUN_DIR="${RUN_DIR:-$PROJECT_ROOT/work_dirs/train_${benchmark}$suffix}"
    export AOE_TEACHER_CHECKPOINT=${AOE_TEACHER_CHECKPOINT:-$TEACHER_RUN_DIR_DEFAULT/aoe_teacher_final.pt}
    export AOE_TEACHER_CONFIDENCE=${AOE_TEACHER_CONFIDENCE:-$TEACHER_RUN_DIR_DEFAULT/aoe_teacher_confidence.json}
    require_dir "$LINGBOT_DATASET_PATH"
    require_file "$LINGBOT_EMPTY_EMBEDDING"
    require_file "$AOE_LINGBOT_ALIGNMENT_MANIFEST"
    require_file "$AOE_TRAJECTORY_INDEX"
    case "${WM_OBJECTIVE:-vita}" in
        native) export AOE_LAMBDA_MATCH=0 AOE_LAMBDA_GT=0 AOE_LAMBDA_ROI=0 ;;
        vita) require_file "$AOE_TEACHER_CHECKPOINT"; require_file "$AOE_TEACHER_CONFIDENCE" ;;
        *) echo "WM_OBJECTIVE must be native or vita" >&2; exit 2 ;;
    esac
    if [[ "$benchmark" == robotwin ]]; then
        require_task_count "$ROBOTWIN_TASK_LIST" "$ROBOTWIN_EXPECTED_TASKS"
        require_jsonl_count "$AOE_TRAJECTORY_INDEX" "$ROBOTWIN_EXPECTED_EPISODES"
        require_jsonl_count "$AOE_LINGBOT_ALIGNMENT_MANIFEST" "$ROBOTWIN_EXPECTED_EPISODES"
    fi
    run_torchrun "$PROJECT_ROOT/tools/train_lingbot.py" --benchmark "$benchmark"
}

evaluate_world_model() {
    local benchmark=$1
    local default_step=5000
    if [[ "$benchmark" == robotwin ]]; then
        default_step=50000
    fi
    local trained=${LINGBOT_EVAL_CHECKPOINT:-$PROJECT_ROOT/work_dirs/train_$benchmark/checkpoints/checkpoint_step_$default_step}
    local revision
    revision=$(basename "$trained")
    revision=${revision#checkpoint_}
    local assembled="${ASSEMBLED_MODEL_ROOT:-$PROJECT_ROOT/work_dirs/assembled_${benchmark}_$revision}"
    python "$PROJECT_ROOT/tools/assemble_checkpoint.py" --base "$BASE_MODEL" --trained "$trained" --output "$assembled"
    export LINGBOT_INFERENCE_MODEL="$assembled"
    if [[ "$benchmark" == libero ]]; then
        setup_libero_runtime
        bash "$PROJECT_ROOT/scripts/eval_libero.sh"
    else
        bash "$PROJECT_ROOT/scripts/eval_robotwin.sh"
    fi
}

case "${1:-}" in
    prepare_and_train_idm) prepare_data libero; prepare_data robotwin; train_teacher ;;
    prepare_libero) prepare_data libero ;;
    prepare_and_train_libero) prepare_data libero; train_world_model libero ;;
    prepare_robotwin) prepare_data robotwin ;;
    download_robotwin_native) download_robotwin_native ;;
    download_and_prepare_robotwin) download_robotwin_native; prepare_data robotwin ;;
    train_teacher) train_teacher ;;
    train_libero) train_world_model libero ;;
    train_robotwin) train_world_model robotwin ;;
    eval_libero) evaluate_world_model libero ;;
    eval_robotwin) evaluate_world_model robotwin ;;
    *) echo "Usage: $0 {prepare_and_train_idm|prepare_libero|prepare_and_train_libero|prepare_robotwin|download_robotwin_native|download_and_prepare_robotwin|train_teacher|train_libero|train_robotwin|eval_libero|eval_robotwin}" >&2; exit 2 ;;
esac
