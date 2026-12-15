#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VENDOR_ROOT="$PROJECT_ROOT/vendor/lingbot-va"
ROBOTWIN_ROOT=${ROBOTWIN_ROOT:-$PROJECT_ROOT/../external/RoboTwin}
ROBOTWIN_PYTHON=${ROBOTWIN_PYTHON:-$(command -v python)}
MODEL_ROOT=${LINGBOT_INFERENCE_MODEL:?Set LINGBOT_INFERENCE_MODEL}
OUTPUT_ROOT=${EVAL_ROOT:-$PROJECT_ROOT/work_dirs/eval}/robotwin
START_PORT=${START_PORT:-29556}
MASTER_PORT=${MASTER_PORT:-29656}
TEST_NUM=${TEST_NUM:-50}
GPU_COUNT=${GPUS:-4}
SERVER_STARTUP_TIMEOUT=${SERVER_STARTUP_TIMEOUT:-1800}
SERVER_PIDS=()
CLIENT_PIDS=()

cleanup() {
    if (( ${#CLIENT_PIDS[@]} > 0 )); then
        kill "${CLIENT_PIDS[@]}" 2>/dev/null || true
    fi
    if (( ${#SERVER_PIDS[@]} > 0 )); then
        kill "${SERVER_PIDS[@]}" 2>/dev/null || true
    fi
}
trap cleanup EXIT INT TERM
if [[ ! "$GPU_COUNT" =~ ^[1-9][0-9]*$ ]]; then
    echo "GPUS must be a positive integer, got: $GPU_COUNT" >&2
    exit 2
fi
VISIBLE_GPUS=$(python -c 'import torch; print(torch.cuda.device_count())')
if (( GPU_COUNT > VISIBLE_GPUS )); then
    echo "Requested $GPU_COUNT GPUs, but only $VISIBLE_GPUS are visible" >&2
    exit 2
fi
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    IFS=',' read -r -a GPU_DEVICES <<< "$CUDA_VISIBLE_DEVICES"
else
    mapfile -t GPU_DEVICES < <(seq 0 $((VISIBLE_GPUS - 1)))
fi
mkdir -p "$OUTPUT_ROOT/logs" "$OUTPUT_ROOT/server_artifacts"
export ROBOTWIN_ROOT LINGBOT_VENDOR_ROOT="$VENDOR_ROOT"
export PYTHONPATH="$PROJECT_ROOT/..:$PROJECT_ROOT/compat:$PROJECT_ROOT/src:$VENDOR_ROOT:$VENDOR_ROOT/wan_va:$ROBOTWIN_ROOT${PYTHONPATH:+:$PYTHONPATH}"
mapfile -t TASKS < <(find "$ROBOTWIN_ROOT/envs" -maxdepth 1 -type f -name '*.py' -printf '%f\n' | sed 's/\.py$//' | grep -v '^_' | sort)
if (( ${#TASKS[@]} != 50 )); then
    echo "Expected 50 RoboTwin tasks, found ${#TASKS[@]}" >&2
    exit 2
fi

for component in transformer vae tokenizer text_encoder; do
    if [[ ! -e "$MODEL_ROOT/$component" ]]; then
        echo "Inference model component is missing: $MODEL_ROOT/$component" >&2
        exit 2
    fi
done

for worker in $(seq 0 $((GPU_COUNT - 1))); do
    port=$((START_PORT + worker))
    distributed_port=$((MASTER_PORT + worker))
    CUDA_VISIBLE_DEVICES="${GPU_DEVICES[$worker]}" python -m torch.distributed.run --nproc_per_node=1 --master_port="$distributed_port" \
        "$PROJECT_ROOT/tools/launch_server.py" \
        --benchmark robotwin \
        --model "$MODEL_ROOT" \
        --vendor-root "$VENDOR_ROOT" \
        --port "$port" \
        --save-root "$OUTPUT_ROOT/server_artifacts/worker_$worker" \
        >"$OUTPUT_ROOT/logs/server_$worker.log" 2>&1 &
    SERVER_PIDS+=("$!")
done

python - "$START_PORT" "$GPU_COUNT" "$SERVER_STARTUP_TIMEOUT" "$OUTPUT_ROOT/logs" "${SERVER_PIDS[@]}" <<'PY'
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

for worker in $(seq 0 $((GPU_COUNT - 1))); do
    (
        for task_index in "${!TASKS[@]}"; do
            if (( task_index % GPU_COUNT != worker )); then
                continue
            fi
            task=${TASKS[$task_index]}
            for task_config in demo_clean demo_randomized; do
                result_group=clean
                if [[ "$task_config" == demo_randomized ]]; then
                    result_group=random
                fi
                CUDA_VISIBLE_DEVICES="${GPU_DEVICES[$worker]}" PATH="$(dirname "$ROBOTWIN_PYTHON"):$PATH" \
                    "$ROBOTWIN_PYTHON" "$PROJECT_ROOT/tools/run_robotwin_client.py" \
                    --config "$ROBOTWIN_ROOT/policy/ACT/deploy_policy.yml" \
                    --port "$((START_PORT + worker))" \
                    --save_root "$OUTPUT_ROOT/results/$result_group" \
                    --video_guidance_scale 5 \
                    --action_guidance_scale 1 \
                    --test_num "$TEST_NUM" \
                    --overrides \
                    --port "$((START_PORT + worker))" \
                    --save_root "$OUTPUT_ROOT/results/$result_group" \
                    --video_guidance_scale 5 \
                    --action_guidance_scale 1 \
                    --test_num "$TEST_NUM" \
                    --task_name "$task" \
                    --task_config "$task_config" \
                    --train_config_name 0 \
                    --model_name 0 \
                    --ckpt_setting lingbot_aoe \
                    --seed 0 \
                    --policy_name ACT \
                    >>"$OUTPUT_ROOT/logs/client_$worker.log" 2>&1
            done
        done
    ) &
    CLIENT_PIDS+=("$!")
done
for pid in "${CLIENT_PIDS[@]}"; do
    wait "$pid"
done
python "$PROJECT_ROOT/tools/summarize_success.py" \
    --root "$OUTPUT_ROOT/results/clean" \
    --output "$OUTPUT_ROOT/clean_success_summary.json"
python "$PROJECT_ROOT/tools/summarize_success.py" \
    --root "$OUTPUT_ROOT/results/random" \
    --output "$OUTPUT_ROOT/random_success_summary.json"
