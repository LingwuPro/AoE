#!/bin/bash
# Launch the xingzhi gripper hand-label web tool.
#
# Opens a browser labeler (stdlib http.server, no deps) to click gripper pixels on
# xingzhi head frames -> hand_labels.json, which feeds the PnP solver that recovers
# each dataset's base->cam head extrinsics (the vendor camera_extrinsics.head is
# head_link->cam and projects the EE far off the gripper).
#
# IMPORTANT: uses buy_data (state scale is correct), NOT LeRobot_v2_1 (rescaled state).
#
# Usage:
#   bash canonical_action/data/label_xingzhi.sh                 # auto-select COUNT diverse datasets
#   COUNT=40 bash canonical_action/data/label_xingzhi.sh        # extend to 40 total
#   PORT=8888 FRAMES=10 bash canonical_action/data/label_xingzhi.sh
#   DATASETS="<.../lerobot> <.../lerobot>" bash canonical_action/data/label_xingzhi.sh   # explicit set
#
# When DATASETS is unset, xingzhi_select picks a max-min DIVERSE set across all 1181
# datasets (spanning vendor-E clusters), keeping the already-labeled ones and adding
# new ones up to COUNT. Already-labeled frames persist in hand_labels.json, so you only
# label the new datasets; re-running with a bigger COUNT extends coverage.
#
# After it prints "open http://<ip>:<port>/", open that in your browser, pick arm
# (L/R), click the gripper claw center, arrows = prev/next. Ctrl-C when done; labels
# are saved live to canonical_action/out/xingzhi_calibcheck/hand_labels.json.
set -euo pipefail

MAE=$(cd "$(dirname "$0")/../.." && pwd)

PORT="${PORT:-8753}"
FRAMES="${FRAMES:-8}"
COUNT="${COUNT:-34}"          # total labeled datasets to end up with (incl. already-done)

cd "$MAE"

# DATASETS: explicit override, else auto-pick a diverse NEW set (skips already-labeled).
if [[ -z "${DATASETS:-}" ]]; then
  echo "[label] auto-selecting up to COUNT=$COUNT diverse datasets (new ones only) ..."
  DATASETS="$(python -m canonical_action.data.xingzhi_select --count "$COUNT")"
fi
if [[ -z "${DATASETS// }" ]]; then
  echo "[label] nothing new to label (already at COUNT). Raise COUNT= to extend."; exit 0
fi
echo "[label] datasets:"; for d in $DATASETS; do echo "    $d"; done
echo "[label] port=$PORT frames/dataset=$FRAMES"
exec env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m canonical_action.data.xingzhi_label_tool \
  --datasets $DATASETS --frames "$FRAMES" --port "$PORT"
