#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VENDOR_ROOT="$PROJECT_ROOT/vendor/lingbot-va"
ORIGINAL_LIBERO_ROOT="${ORIGINAL_LIBERO_ROOT:-$PROJECT_ROOT/../external/LIBERO}"
PLUS_LIBERO_ROOT="${PLUS_LIBERO_ROOT:-$PROJECT_ROOT/../external/LIBERO-Plus}"
PROTOCOL=${PROTOCOL:-original}
MODEL_ROOT=${LINGBOT_INFERENCE_MODEL:?Set LINGBOT_INFERENCE_MODEL}
GPUS=${GPUS:-4}
START_PORT=${START_PORT:-29056}
MASTER_PORT=${MASTER_PORT:-29156}
SERVER_STARTUP_TIMEOUT=${SERVER_STARTUP_TIMEOUT:-1800}
CLIENT_MAX_RETRIES=${CLIENT_MAX_RETRIES:-5}
CLIENT_RETRY_DELAY=${CLIENT_RETRY_DELAY:-5}
PARENT_CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}
SUITES=(libero_10 libero_goal libero_spatial libero_object)
SERVER_PIDS=()
CLIENT_PIDS=()

if [[ ! "$CLIENT_MAX_RETRIES" =~ ^[0-9]+$ || ! "$CLIENT_RETRY_DELAY" =~ ^[0-9]+$ ]]; then
    echo "CLIENT_MAX_RETRIES and CLIENT_RETRY_DELAY must be nonnegative integers" >&2
    exit 2
fi

if [[ -z "${VIRTUAL_ENV:-}${CONDA_PREFIX:-}" && -f "$PROJECT_ROOT/.venv/bin/activate" ]]; then
    source "$PROJECT_ROOT/.venv/bin/activate"
fi
export DEBUG_MODE="${DEBUG_MODE:-0}"
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
if [[ -n "${EGL_VENDOR_CONFIG:-}" ]]; then
    export __EGL_VENDOR_LIBRARY_FILENAMES="$EGL_VENDOR_CONFIG"
fi
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
MODEL_PYTHON="$(command -v python)"

case "$PROTOCOL" in
    original)
        LIBERO_ROOT=${LIBERO_ROOT:-$ORIGINAL_LIBERO_ROOT}
        CLIENT_PYTHON=${LIBERO_PYTHON:-$MODEL_PYTHON}
        export LIBERO_CONFIG_PATH="${LIBERO_CONFIG_PATH:-$PROJECT_ROOT/work_dirs/libero_config}"
        OUTPUT_ROOT=${EVAL_ROOT:-$PROJECT_ROOT/work_dirs/eval}/libero
        ;;
    plus)
        LIBERO_ROOT=${LIBERO_ROOT:-$PLUS_LIBERO_ROOT}
        CLIENT_PYTHON=${LIBERO_PLUS_PYTHON:-$MODEL_PYTHON}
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

if [[ ! -x "$CLIENT_PYTHON" ]]; then
    echo "LIBERO client Python is missing or not executable: $CLIENT_PYTHON" >&2
    exit 2
fi
if [[ -n "${__EGL_VENDOR_LIBRARY_FILENAMES:-}" && ! -f "$__EGL_VENDOR_LIBRARY_FILENAMES" ]]; then
    echo "EGL vendor configuration is missing: $__EGL_VENDOR_LIBRARY_FILENAMES" >&2
    exit 2
fi

VISIBLE_GPUS=$("$MODEL_PYTHON" -c 'import torch; print(torch.cuda.device_count())')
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
if [[ ! -d "$MODEL_ROOT" ]]; then
    echo "LingBot model directory is missing: $MODEL_ROOT" >&2
    exit 2
fi
if [[ ! -d "$LIBERO_ROOT" ]]; then
    echo "LIBERO root is missing: $LIBERO_ROOT" >&2
    exit 2
fi

export PYTHONPATH="$PROJECT_ROOT/..:$PROJECT_ROOT/compat:$PROJECT_ROOT/src:$LIBERO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$OUTPUT_ROOT/logs" "$OUTPUT_ROOT/server_artifacts"

COMMON_ARGS=(--protocol "$PROTOCOL" --out-dir "$OUTPUT_ROOT"
    --episode-max-retries "${EPISODE_MAX_RETRIES:-5}"
    --episode-retry-delay "${EPISODE_RETRY_DELAY:-5}"
    --episode-timeout "${EPISODE_TIMEOUT:-7200}")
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
        "$CLIENT_PYTHON" "$PROJECT_ROOT/tools/eval_libero.py" \
            --libero-benchmark "$suite" \
            --summary-only \
            "${COMMON_ARGS[@]}" \
            "$@" \
            >"$OUTPUT_ROOT/logs/initialize_${suite}.log" 2>&1
    done
fi

cleanup() {
    if (( ${#CLIENT_PIDS[@]} > 0 )); then
        kill "${CLIENT_PIDS[@]}" 2>/dev/null || true
        for pid in "${CLIENT_PIDS[@]}"; do
            wait "$pid" 2>/dev/null || true
        done
    fi
    if (( ${#SERVER_PIDS[@]} > 0 )); then
        kill "${SERVER_PIDS[@]}" 2>/dev/null || true
        for pid in "${SERVER_PIDS[@]}"; do
            wait "$pid" 2>/dev/null || true
        done
    fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

stop_client_worker() {
    if [[ -n "${ACTIVE_CLIENT_PID:-}" ]]; then
        kill "$ACTIVE_CLIENT_PID" 2>/dev/null || true
        wait "$ACTIVE_CLIENT_PID" 2>/dev/null || true
    fi
    exit "$1"
}

run_client_with_retry() {
    local worker_id=$1 suite_name=$2
    shift 2
    local attempt=0 status attempt_log
    local supervisor_log="$OUTPUT_ROOT/logs/client_${worker_id}_${suite_name}.log"
    while true; do
        attempt_log=$(mktemp "$OUTPUT_ROOT/logs/client_${worker_id}_${suite_name}.attempt${attempt}.XXXXXX.log")
        echo "client worker=$worker_id suite=$suite_name attempt=$attempt CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES MUJOCO_EGL_DEVICE_ID=$MUJOCO_EGL_DEVICE_ID log=$attempt_log" | tee -a "$supervisor_log"
        "$CLIENT_PYTHON" "$PROJECT_ROOT/tools/eval_libero.py" "$@" >"$attempt_log" 2>&1 &
        ACTIVE_CLIENT_PID=$!
        if wait "$ACTIVE_CLIENT_PID"; then
            ACTIVE_CLIENT_PID=
            echo "client worker=$worker_id suite=$suite_name completed" | tee -a "$supervisor_log"
            return 0
        else
            status=$?
        fi
        ACTIVE_CLIENT_PID=
        echo "client worker=$worker_id suite=$suite_name exited=$status log=$attempt_log" | tee -a "$supervisor_log"
        tail -n 35 "$attempt_log" >&2
        if (( status == 2 || status == 130 || status == 143 || attempt >= CLIENT_MAX_RETRIES || COORDINATED_RUN == 0 )); then
            echo "client stopped; retry limit reached, non-retryable exit, or no CHECKPOINT_ID for safe resume" | tee -a "$supervisor_log"
            return "$status"
        fi
        if ! kill -0 "${SERVER_PIDS[$worker_id]}" 2>/dev/null; then
            echo "server worker=$worker_id exited; client-only restart cannot recover" | tee -a "$supervisor_log"
            return "$status"
        fi
        attempt=$((attempt + 1))
        echo "retry $attempt/$CLIENT_MAX_RETRIES in ${CLIENT_RETRY_DELAY}s; resume saved episode results" | tee -a "$supervisor_log"
        sleep "$CLIENT_RETRY_DELAY" &
        ACTIVE_CLIENT_PID=$!
        wait "$ACTIVE_CLIENT_PID"
        ACTIVE_CLIENT_PID=
    done
}

for ((worker = 0; worker < GPUS; worker++)); do
    port=$((START_PORT + worker))
    distributed_port=$((MASTER_PORT + worker))
    device=${GPU_DEVICES[$worker]}
    env -u MUJOCO_EGL_DEVICE_ID PYTHONPATH="$PROJECT_ROOT/compat:$PROJECT_ROOT/src:$VENDOR_ROOT:$VENDOR_ROOT/wan_va${PYTHONPATH:+:$PYTHONPATH}" CUDA_VISIBLE_DEVICES="$device" "$MODEL_PYTHON" -m torch.distributed.run --nproc_per_node=1 --master_port="$distributed_port" \
        "$PROJECT_ROOT/tools/launch_server.py" \
        --benchmark libero \
        --model "$MODEL_ROOT" \
        --vendor-root "$VENDOR_ROOT" \
        --port "$port" \
        --save-root "$OUTPUT_ROOT/server_artifacts/worker_$worker" \
        >"$OUTPUT_ROOT/logs/server_$worker.log" 2>&1 &
    SERVER_PIDS+=("$!")
done

"$MODEL_PYTHON" - "$START_PORT" "$GPUS" "$SERVER_STARTUP_TIMEOUT" "$OUTPUT_ROOT/logs" "${SERVER_PIDS[@]}" <<'PY'
import os
import socket
import sys
import time
from pathlib import Path

start = int(sys.argv[1])
count = int(sys.argv[2])
timeout = int(sys.argv[3])
log_root = Path(sys.argv[4])
pids = [int(value) for value in sys.argv[5:]]
assert len(pids) == count
if timeout <= 0:
    raise ValueError("SERVER_STARTUP_TIMEOUT must be positive")
started = time.monotonic()
deadline = started + timeout
next_report = started
pending = set(range(count))
while pending:
    for worker, pid in enumerate(pids):
        process_stat = Path(f"/proc/{pid}/stat")
        alive = process_stat.exists()
        if alive:
            alive = process_stat.read_text().rsplit(")", 1)[1].split()[0] != "Z"
        if not alive:
            log_path = log_root / f"server_{worker}.log"
            print(log_path.read_text(errors="replace")[-12000:], file=sys.stderr, flush=True)
            raise RuntimeError(f"LingBot server {worker} exited before startup completed; see {log_path}")
        os.kill(pid, 0)
    for worker in sorted(pending):
        with socket.socket() as connection:
            connection.settimeout(0.2)
            if connection.connect_ex(("127.0.0.1", start + worker)) == 0:
                pending.remove(worker)
                print(f"LingBot server {worker} ready on port {start + worker}", flush=True)
    now = time.monotonic()
    if pending and now >= deadline:
        for worker in sorted(pending):
            log_path = log_root / f"server_{worker}.log"
            print(f"--- {log_path} ---\n{log_path.read_text(errors='replace')[-6000:]}",
                  file=sys.stderr, flush=True)
        raise RuntimeError(f"LingBot startup exceeded {timeout}s; pending ports: {[start + i for i in sorted(pending)]}")
    if pending and now >= next_report:
        print(f"Waiting for LingBot servers: {count - len(pending)}/{count} ready, "
              f"elapsed={now - started:.0f}s, timeout={timeout}s; logs: {log_root}", flush=True)
        next_report = now + 30
    if pending:
        time.sleep(1)
PY

for ((worker = 0; worker < GPUS; worker++)); do
    (
        ACTIVE_CLIENT_PID=
        trap 'stop_client_worker 130' INT
        trap 'stop_client_worker 143' TERM
        device=${GPU_DEVICES[$worker]}
        export CUDA_VISIBLE_DEVICES="$device"
        export MUJOCO_EGL_DEVICE_ID="$device"
        export PYTHONFAULTHANDLER=1 PYTHONUNBUFFERED=1
        export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
        if (( GPUS == 8 )); then
            suite_index=$((worker % ${#SUITES[@]}))
            shard_index=$((worker / ${#SUITES[@]}))
            suite=${SUITES[$suite_index]}
            port=$((START_PORT + worker))
            run_client_with_retry "$worker" "$suite" \
                --libero-benchmark "$suite" \
                --port "$port" \
                --worker-index "$shard_index" \
                --worker-count 2 \
                "${COMMON_ARGS[@]}" \
                "$@"
        else
            for ((suite_index = worker; suite_index < ${#SUITES[@]}; suite_index += GPUS)); do
                suite=${SUITES[$suite_index]}
                port=$((START_PORT + worker))
                run_client_with_retry "$worker" "$suite" \
                    --libero-benchmark "$suite" \
                    --port "$port" \
                    "${COMMON_ARGS[@]}" \
                    "$@"
            done
        fi
    ) &
    CLIENT_PIDS+=("$!")
done

status=0
for pid in "${CLIENT_PIDS[@]}"; do
    wait "$pid" || status=$?
done
if (( COORDINATED_RUN == 1 )); then
    for suite in "${SUITES[@]}"; do
        "$CLIENT_PYTHON" "$PROJECT_ROOT/tools/eval_libero.py" \
            --libero-benchmark "$suite" \
            --summary-only \
            "${COMMON_ARGS[@]}" \
            "$@" \
            >"$OUTPUT_ROOT/logs/finalize_${suite}.log" 2>&1 || status=$?
    done
fi
exit "$status"
