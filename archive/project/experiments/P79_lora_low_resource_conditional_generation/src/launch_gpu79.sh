#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env79.sh"
case "$1" in
  5) export CUDA_VISIBLE_DEVICES=GPU-REDACTED ;;
  6) export CUDA_VISIBLE_DEVICES=GPU-REDACTED ;;
  *) exit 2 ;;
esac
test -s "$P79_HOME/runtime/cpu_contract.json"
exec "$X76_PY" -u "$P79_HOME/src/lease79.py" "$@"
