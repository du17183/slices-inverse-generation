#!/usr/bin/env bash
set -e -o pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env90.sh"
cd "$P90_HOME"
test "$(hostname)" = compute-2
exec 9>runtime/check.lock
flock -n 9
export P90_PY="$X76_PY"
args=("$@")
if test "${#args[@]}" = 0; then
    read -r -a args < <("$X76_PY" -c 'from common90 import ARMS; print(" ".join(ARMS[2:]))')
fi
printf '%s\n' "${args[@]}" | xargs -P 5 -n 1 bash -c '"$P90_PY" -u src/check90.py "$1" > "logs/check_$1.log" 2>&1' --
