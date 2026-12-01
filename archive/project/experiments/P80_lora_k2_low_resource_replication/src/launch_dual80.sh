#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env80.sh"
cd "$P80_HOME"
case "$1" in
  0) export CUDA_VISIBLE_DEVICES=GPU-REDACTED ;;
  6) export CUDA_VISIBLE_DEVICES=GPU-REDACTED ;;
  *) exit 2 ;;
esac
exec "$X76_PY" -u src/lease80_dual.py "$@"
