#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="$ROOT/../:$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
MODE="${1:?specify prepare, train, generate or evaluate}"
DOMAIN="${2:?specify libero or robotwin}"
case "$DOMAIN" in libero|robotwin) ;; *) exit 2 ;; esac
FOLD="${ROBOTWIN_FOLD:-1}"
case "$FOLD" in 1|2) ;; *) exit 2 ;; esac
DATA="${WAN_DATA_DIR:-$ROOT/work_dirs/data/$DOMAIN/fold$FOLD}"
MANIFEST="${WAN_MANIFEST:-$DATA/alignment.jsonl}"
OBJECTIVE="${WM_OBJECTIVE:-vita}"
RUN="${RUN_DIR:-$ROOT/work_dirs/$DOMAIN/fold$FOLD/$OBJECTIVE}"
EVAL="${EVAL_DIR:-$RUN/eval}/${EVAL_SPLIT:-test}/${EVAL_EXPOSURE:-unseen}/candidate-${CANDIDATE:-0}"
case "$MODE" in
  prepare)
    python "$ROOT/tools/prepare_wan_data.py" --trajectory-index "${TRAJECTORY_INDEX:?}" --output-root "$DATA"
    if [[ "$DOMAIN" == robotwin ]]; then
      SPLIT_ARGS=(--train-task-list "$ROOT/../splits/robotwin_group$FOLD.txt")
    else
      SPLIT_ARGS=(--libero-cross-task)
    fi
    python "$ROOT/tools/build_alignment_manifest.py" --episode-index "$DATA/episode_index.jsonl" "${SPLIT_ARGS[@]}" --output "$MANIFEST"
    ;;
  train)
    shift 2
    accelerate launch "$ROOT/tools/train_wan.py" --config "${WAN_CONFIG:-$ROOT/configs/wan22.json}" --manifest "$MANIFEST" --objective "$OBJECTIVE" --output "$RUN" "$@"
    ;;
  generate)
    python "$ROOT/tools/prepare_generation_batch.py" --manifest "$MANIFEST" --split "${EVAL_SPLIT:-test}" --exposure "${EVAL_EXPOSURE:-unseen}" --output-root "$EVAL"
    python "$ROOT/tools/generate_wan.py" --checkpoint "${WAN_CHECKPOINT:?}" --batch "$EVAL/wan_batch.json" --candidate "${CANDIDATE:-0}" --seed "${WAN_SEED:-0}"
    ;;
  evaluate)
    python "$ROOT/tools/evaluate_generated_videos.py" --manifest "$EVAL/evaluation.jsonl" --teacher-checkpoint "${AOE_TEACHER_CHECKPOINT:?}" --output "$EVAL/action_metrics.json"
    ;;
  *) exit 2 ;;
esac
