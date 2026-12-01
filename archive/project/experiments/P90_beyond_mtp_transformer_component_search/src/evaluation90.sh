#!/usr/bin/env bash
set -e -o pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env90.sh"
cd "$P90_HOME"
test "$(hostname)" = compute-2
exec 9>runtime/evaluation.lock
flock -n 9
for name in protocol data_freeze component_registry components_source evaluation_source; do
    sha256sum -c --quiet "manifests/$name.sha256"
done
stop=$((SECONDS+6500))
read -r -a list < <("$X76_PY" -c 'from common90 import ARMS; print(" ".join(ARMS[2:]))')
for a in "${list[@]}"; do
    while ! test -f "runtime/component_$a.status" && ! test -s "training/$a/done.json"; do
        test "$SECONDS" -lt "$stop"
        sleep 3
    done
done
"$X76_PY" -u src/evaluate90.py
