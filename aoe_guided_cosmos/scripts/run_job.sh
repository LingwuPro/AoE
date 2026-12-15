#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VENDOR_ROOT="$PROJECT_ROOT/vendor/cosmos-predict2"
COSMOS_VENV_DEFAULT="${VIRTUAL_ENV:-${CONDA_PREFIX:-$PROJECT_ROOT/.venv}}"
COSMOS_CHECKPOINTS_DEFAULT="${COSMOS_CHECKPOINTS:-$PROJECT_ROOT/checkpoints}"
GR1_CHECKPOINT_DEFAULT="$COSMOS_CHECKPOINTS_DEFAULT/nvidia/Cosmos-Predict2-14B-Sample-GR00T-Dreams-GR1/model-480p-16fps.pt"
GR1_TOKENIZER_DEFAULT="$COSMOS_CHECKPOINTS_DEFAULT/nvidia/Cosmos-Predict2-14B-Sample-GR00T-Dreams-GR1/tokenizer/tokenizer.pth"
ROBOTWIN_FOLD="${ROBOTWIN_FOLD:-1}"
case "$ROBOTWIN_FOLD" in 1|2) ;; *) exit 2 ;; esac
COSMOS_DATA_DEFAULT="${COSMOS_DATA_ROOT:-$PROJECT_ROOT/work_dirs/data_16fps/fold$ROBOTWIN_FOLD}"
AOE_TEACHER_RUN_DEFAULT="${AOE_TEACHER_RUN_DIR:-$PROJECT_ROOT/work_dirs/stage1_teacher_16fps/fold$ROBOTWIN_FOLD}"
BOOTSTRAP_CKPT="${BOOTSTRAP_CKPT:-$PROJECT_ROOT/../checkpoints/AoE-Base/aoe_base.pt}"
LIBERO_SOURCE_DEFAULT="$PROJECT_ROOT/../data/libero"
ROBOTWIN_SOURCE_DEFAULT="$PROJECT_ROOT/../data/robotwin"
LIBERO_ROOT_DEFAULT="$PROJECT_ROOT/../external/LIBERO"
ROBOTWIN_ROOT_DEFAULT="$PROJECT_ROOT/../external/RoboTwin"

if [[ -z "${VIRTUAL_ENV:-}${CONDA_PREFIX:-}" && -f "$PROJECT_ROOT/.venv/bin/activate" ]]; then
    source "$PROJECT_ROOT/.venv/bin/activate"
fi
export DEBUG_MODE="${DEBUG_MODE:-0}"
export PYTHONPATH="$PROJECT_ROOT/../:$PROJECT_ROOT/src:$VENDOR_ROOT${PYTHONPATH:+:$PYTHONPATH}"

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
NPROC_PER_NODE=$((REQUESTED_GPUS < VISIBLE_GPUS ? REQUESTED_GPUS : VISIBLE_GPUS))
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

setup_cosmos_runtime() {
    local cosmos_venv="${COSMOS_VENV:-$COSMOS_VENV_DEFAULT}"
    local site_packages
    local compat_dir="$PROJECT_ROOT/work_dirs/cosmos_cuda_compat"
    require_file "$cosmos_venv/bin/python"
    require_file "$cosmos_venv/bin/torchrun"
    require_dir "${COSMOS_CHECKPOINTS:-$COSMOS_CHECKPOINTS_DEFAULT}"
    site_packages="$("$cosmos_venv/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
    if [[ -d "$site_packages/nvidia" ]]; then
        mkdir -p "$compat_dir"
        while IFS= read -r library; do
            local soname
            soname="$(basename "$library" | sed -E 's/\.so\..*/.so/')"
            if [[ ! -e "$compat_dir/$soname" ]]; then
                ln -s "$library" "$compat_dir/$soname" 2>/dev/null || [[ -e "$compat_dir/$soname" ]]
            fi
        done < <(find -H "$site_packages/nvidia" -name 'lib*.so.*' -type f 2>/dev/null)
        local nvidia_libs
        nvidia_libs="$(find -H "$site_packages/nvidia" -maxdepth 2 -name lib -type d 2>/dev/null | tr '\n' ':')"
        export CUDA_HOME="$site_packages/nvidia"
        export LD_LIBRARY_PATH="$compat_dir:${nvidia_libs}${LD_LIBRARY_PATH:-}"
    fi
    export COSMOS_PREDICT2_ARGS="--checkpoints ${COSMOS_CHECKPOINTS:-$COSMOS_CHECKPOINTS_DEFAULT}"
    export TOKENIZERS_PARALLELISM=false
    COSMOS_PYTHON="$cosmos_venv/bin/python"
    COSMOS_TORCHRUN="$cosmos_venv/bin/torchrun"
    "$COSMOS_PYTHON" -c 'import ctypes; ctypes.CDLL("libcudart.so")'
}

run_cosmos_python() (
    setup_cosmos_runtime
    "$COSMOS_PYTHON" "$@"
)

run_cosmos_torchrun() (
    setup_cosmos_runtime
    "$COSMOS_TORCHRUN" "${TORCHRUN_ARGS[@]}" "$@"
)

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
    local trajectory_index_var="${benchmark^^}_TRAJECTORY_INDEX"
    local source_default="$LIBERO_SOURCE_DEFAULT"
    if [[ "$benchmark" == robotwin ]]; then
        source_default="$ROBOTWIN_SOURCE_DEFAULT"
    fi
    local source_root="${!source_var:-$source_default}"
    local geometry_root="$PROJECT_ROOT/work_dirs/geometry_full/$benchmark"
    local trajectory_index="${!trajectory_index_var:-$geometry_root/${benchmark}_index.jsonl}"
    local output_root="${COSMOS_DATA_ROOT:-$COSMOS_DATA_DEFAULT}/$benchmark"
    require_dir "$source_root"
    if [[ ! -f "$trajectory_index" || "${REFRESH_GEOMETRY:-0}" == "1" ]]; then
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
                    --task-list "$PROJECT_ROOT/../splits/robotwin_all.txt" \
                    --output-root "$geometry_root"
            fi
            touch "$geometry_marker"
        else
            wait_for_file "$geometry_marker"
        fi
    fi
    require_file "$trajectory_index"
    python "$PROJECT_ROOT/tools/prepare_cosmos_data.py" \
        --trajectory-index "$trajectory_index" \
        --output-root "$output_root"
    cd "$VENDOR_ROOT"
    run_cosmos_python -m scripts.get_t5_embeddings --dataset_path "$output_root"
    cd "$PROJECT_ROOT"
    local task_args=()
    if [[ "$benchmark" == robotwin ]]; then
        task_args=(--train-task-list "$PROJECT_ROOT/../splits/robotwin_group$ROBOTWIN_FOLD.txt")
    elif [[ "${LIBERO_CROSS_TASK:-1}" == "1" ]]; then
        task_args=(--libero-cross-task)
    fi
    python "$PROJECT_ROOT/tools/build_alignment_manifest.py" \
        --episode-index "$output_root/episode_index.jsonl" \
        --output "$output_root/alignment.jsonl" \
        "${task_args[@]}"
}

train_teacher() {
    local data_root="${COSMOS_DATA_ROOT:-$COSMOS_DATA_DEFAULT}"
    local pair_manifest=${AOE_PAIR_MANIFEST:-$data_root/combined_alignment.jsonl}
    local run_dir=${AOE_TEACHER_RUN_DIR:-$AOE_TEACHER_RUN_DEFAULT}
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
            --input "$data_root/libero/alignment.jsonl" "$data_root/robotwin/alignment.jsonl" \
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
        --save-interval "${AOE_SAVE_INTERVAL:-1000}"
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
    local manifest_var="${benchmark^^}_COSMOS_MANIFEST"
    export AOE_COSMOS_DATA_MANIFEST="${!manifest_var:-$COSMOS_DATA_DEFAULT/$benchmark/alignment.jsonl}"
    export AOE_TEACHER_CHECKPOINT=${AOE_TEACHER_CHECKPOINT:-$AOE_TEACHER_RUN_DEFAULT/aoe_teacher_final.pt}
    export AOE_TEACHER_CONFIDENCE=${AOE_TEACHER_CONFIDENCE:-$AOE_TEACHER_RUN_DEFAULT/aoe_teacher_confidence.json}
    export COSMOS_INITIAL_CHECKPOINT=${COSMOS_INITIAL_CHECKPOINT:-$GR1_CHECKPOINT_DEFAULT}
    export COSMOS_TOKENIZER_CHECKPOINT=${COSMOS_TOKENIZER_CHECKPOINT:-$GR1_TOKENIZER_DEFAULT}
    export NVTE_FUSED_ATTN=0
    case "${WM_OBJECTIVE:-vita}" in
        native) export AOE_LAMBDA_MATCH=0 AOE_LAMBDA_GT=0 AOE_LAMBDA_ROI=0 ;;
        vita) require_file "$AOE_TEACHER_CHECKPOINT"; require_file "$AOE_TEACHER_CONFIDENCE" ;;
        *) exit 2 ;;
    esac
    export RUN_NAME="${RUN_NAME:-aoe_cosmos_${benchmark}_fold${ROBOTWIN_FOLD}_${WM_OBJECTIVE:-vita}}"
    export TRAIN_STEPS="${TRAIN_STEPS:-10000}"
    export SAVE_INTERVAL="${SAVE_INTERVAL:-500}"
    export IMAGINAIRE_OUTPUT_ROOT="${IMAGINAIRE_OUTPUT_ROOT:-$PROJECT_ROOT/work_dirs/train_$benchmark}"
    require_file "$AOE_COSMOS_DATA_MANIFEST"
    require_file "$COSMOS_INITIAL_CHECKPOINT"
    require_file "$COSMOS_TOKENIZER_CHECKPOINT"
    cd "$PROJECT_ROOT"
    run_cosmos_torchrun -m scripts.train \
        --config=configs/cosmos_aoe.py -- experiment=aoe_guided_14b
}

evaluate_world_model() {
    local benchmark=$1
    local manifest_var="${benchmark^^}_COSMOS_MANIFEST"
    local manifest="${!manifest_var:-$COSMOS_DATA_DEFAULT/$benchmark/alignment.jsonl}"
    local eval_step=${EVAL_STEP:-10000}
    local eval_checkpoint=${COSMOS_EVAL_CHECKPOINT:-$PROJECT_ROOT/work_dirs/train_$benchmark/aoe_guided_cosmos/video2world/${RUN_NAME:-aoe_cosmos_${benchmark}_fold${ROBOTWIN_FOLD}_${WM_OBJECTIVE:-vita}}/checkpoints/model/iter_$(printf '%09d' "$eval_step").pt}
    local teacher_checkpoint=${AOE_TEACHER_CHECKPOINT:-$AOE_TEACHER_RUN_DEFAULT/aoe_teacher_final.pt}
    local tokenizer_checkpoint=${COSMOS_TOKENIZER_CHECKPOINT:-$GR1_TOKENIZER_DEFAULT}
    local output_root="${EVAL_ROOT:-$PROJECT_ROOT/work_dirs/eval}/$benchmark/fold$ROBOTWIN_FOLD/${RUN_NAME:-${WM_OBJECTIVE:-vita}}/${EVAL_EXPOSURE:-unseen}/step-$eval_step"
    require_file "$manifest"
    require_file "$eval_checkpoint"
    require_file "$teacher_checkpoint"
    require_file "$tokenizer_checkpoint"
    python "$PROJECT_ROOT/tools/prepare_generation_batch.py" \
        --manifest "$manifest" \
        --split test \
        --exposure "${EVAL_EXPOSURE:-unseen}" \
        --output-root "$output_root" \
        --limit "${EVAL_EPISODE_LIMIT:-0}"
    local checkpoint_overlay="$PROJECT_ROOT/work_dirs/cosmos_checkpoint_overlay"
    local tokenizer_overlay="$checkpoint_overlay/nvidia/Cosmos-Predict2-14B-Video2World/tokenizer/tokenizer.pth"
    mkdir -p "$(dirname "$tokenizer_overlay")"
    ln -sfn "$tokenizer_checkpoint" "$tokenizer_overlay"
    ln -sfn "$COSMOS_CHECKPOINTS_DEFAULT/google-t5" "$checkpoint_overlay/google-t5"
    export COSMOS_CHECKPOINTS="$checkpoint_overlay"
    cd "$VENDOR_ROOT"
    run_cosmos_torchrun examples/video2world.py \
        --model_size 14B \
        --resolution 480 \
        --fps 16 \
        --dit_path "$eval_checkpoint" \
        --aspect_ratio 16:9 \
        --num_conditional_frames 1 \
        --num_gpus "$WORLD_SIZE" \
        --batch_input_json "$output_root/cosmos_batch.json" \
        --disable_guardrail \
        --disable_prompt_refiner
    cd "$PROJECT_ROOT"
    python "$PROJECT_ROOT/tools/evaluate_generated_videos.py" \
        --manifest "$output_root/evaluation.jsonl" \
        --teacher-checkpoint "$teacher_checkpoint" \
        --output "$output_root/action_metrics.json"
}

case "${1:-}" in
    prepare_and_train_idm) prepare_data libero; prepare_data robotwin; train_teacher ;;
    prepare_libero) prepare_data libero ;;
    prepare_robotwin) prepare_data robotwin ;;
    train_teacher) train_teacher ;;
    train_libero) train_world_model libero ;;
    train_robotwin) train_world_model robotwin ;;
    eval_libero) evaluate_world_model libero ;;
    eval_robotwin) evaluate_world_model robotwin ;;
    *) echo "Usage: $0 {prepare_and_train_idm|prepare_libero|prepare_robotwin|train_teacher|train_libero|train_robotwin|eval_libero|eval_robotwin}" >&2; exit 2 ;;
esac
