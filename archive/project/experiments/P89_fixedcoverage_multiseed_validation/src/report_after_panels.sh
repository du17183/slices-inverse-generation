#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env_new.sh"
cd "$NEW_HOME"
end=$((SECONDS+7200))
while ! test -s runtime/c0_complete.json; do
  if flock -n runtime/dispatch.lock true; then
    echo "P89 runner exited before reporting. Check historical failure."
    exit 74
  fi
  test "$SECONDS" -lt "$end"
  sleep 5
done
"$X76_PY" -u src/heldout.py 
"$X76_PY" -u src/results.py
