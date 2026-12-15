#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="$ROOT/../:$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
MODE="${1:?specify prepare, train, generate or evaluate}"
DOMAIN="${2:?specify libero, robotwin or real_world}"
case "$DOMAIN" in libero|robotwin|real_world) ;; *) exit 2 ;; esac
FOLD="${ROBOTWIN_FOLD:-1}"
case "$FOLD" in 1|2) ;; *) exit 2 ;; esac
DATA="${COSMOS3_DATA_DIR:-$ROOT/work_dirs/data/$DOMAIN/fold$FOLD}"
MANIFEST="${COSMOS3_MANIFEST:-$DATA/alignment.jsonl}"
OBJECTIVE="${WM_OBJECTIVE:-vita}"
RUN="${RUN_DIR:-$ROOT/work_dirs/$DOMAIN/fold$FOLD/$OBJECTIVE}"
EVAL="${EVAL_DIR:-$RUN/eval}/${EVAL_SPLIT:-test}/${EVAL_EXPOSURE:-unseen}/candidate-${CANDIDATE:-0}"
case "$MODE" in
  prepare)
    python "$ROOT/tools/prepare_data.py" --trajectory-index "${TRAJECTORY_INDEX:?}" --output-root "$DATA"
    if [[ "$DOMAIN" == robotwin ]]; then
      SPLIT_ARGS=(--train-task-list "$ROOT/../splits/robotwin_group$FOLD.txt")
    elif [[ "$DOMAIN" == libero ]]; then
      SPLIT_ARGS=(--libero-cross-task)
    else
      SPLIT_ARGS=(--adaptation-tasks "${SOURCE_TASKS:?provide the tabletop-tidying task id list}")
    fi
    python "$ROOT/tools/build_alignment_manifest.py" --episode-index "$DATA/episode_index.jsonl" "${SPLIT_ARGS[@]}" --output "$MANIFEST"
    ;;
  train)
    shift 2
    accelerate launch "$ROOT/tools/train_cosmos3.py" --config "${COSMOS3_CONFIG:-$ROOT/configs/cosmos3_droid.json}" --manifest "$MANIFEST" --objective "$OBJECTIVE" --output "$RUN" "$@"
    ;;
  generate)
    python "$ROOT/tools/prepare_generation_batch.py" --manifest "$MANIFEST" --split "${EVAL_SPLIT:-test}" --exposure "${EVAL_EXPOSURE:-unseen}" --output-root "$EVAL"
    python "$ROOT/tools/generate_cosmos3.py" --checkpoint "${COSMOS3_CHECKPOINT:?}" --batch "$EVAL/cosmos3_batch.json" --candidate "${CANDIDATE:-0}" --seed "${COSMOS3_SEED:-0}"
    ;;
  evaluate)
    python "$ROOT/tools/evaluate_generated_videos.py" --manifest "$EVAL/evaluation.jsonl" --teacher-checkpoint "${AOE_TEACHER_CHECKPOINT:?}" --output "$EVAL/action_metrics.json"
    ;;
  *) exit 2 ;;
esac
