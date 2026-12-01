#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env87.sh"
cd "$P87_HOME"
test "$(hostname)" = compute-2
exec 9>runtime/train_queue.lock
flock -n 9
printf '%s\n' "$$" > runtime/train.pid
state() { printf '%s %s\n' "$(TZ=Asia/Shanghai date -Is)" "$*" > runtime/stage.partial; mv runtime/stage.partial runtime/stage.txt; }
trap 'rc=$?; if ((rc)); then state STOP "training exit=$rc"; fi' EXIT
sha256sum -c --quiet manifests/protocol.sha256
sha256sum -c --quiet manifests/input_freeze.sha256
run() {
    local card="$1" seed m d rc
    while read -r seed m; do
        d="runs/$seed/training/$m"
        if test -s "$d/done.json"; then continue; fi
        mkdir -p "$d"
        printf '%s TRAINING\n' "$(date -Is)" >"$d/status.txt"
        rc=0
        "$X76_PY" -u src/lease87.py "$card" 800 train "$seed" "$m" >>"runs/$seed/logs/train_$m.log" 2>&1 || rc=$?
        if ((rc)); then
            printf '%s BLOCKED exit=%s\n' "$(date -Is)" "$rc" >"$d/status.txt"
        else
            printf '%s TRAINED\n' "$(date -Is)" >"$d/status.txt"
        fi
    done < <(python3 - "$card" <<'PY'
import json,sys
s=json.load(open("manifests/queue.json"))
for seed,methods in s.items():
 for m,card in methods.items():
  if card==int(sys.argv[1]):
   print(seed,m)
PY
)
}
state TRAINING
run 0 & a=$!
run 6 & b=$!
wait "$a"
wait "$b"
state TRAINING_COMPLETE
date -Is > runtime/training_complete.flag
if test -s src/eval87.sh; then exec bash src/eval87.sh; fi
