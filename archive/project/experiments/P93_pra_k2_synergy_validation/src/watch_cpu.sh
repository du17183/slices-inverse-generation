#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$NEW_HOME"
for seed in 9301 9302 9303; do
  until test -s "runs/$seed/test/analysis/cpu_receipt.json"; do
    if flock -n runtime/dispatch.lock true; then
      echo "GPU orchestration exited before formal seed $seed reached CPU receipt" >&2
      exit 73
    fi
    sleep 15
  done
  "$X76_PY" -u src/diagnostics93.py "$seed"
done
