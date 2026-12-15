#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PROTOCOL=plus exec bash "$PROJECT_ROOT/scripts/eval_libero.sh" "$@"
