#!/usr/bin/env bash
set -e -o pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env87.sh"
cd "$P87_HOME"
test "$(hostname)" = compute-2
exec 9>runtime/eval.lock
flock -n 9

set -u
state() {
    printf '%s %s\n' "$(date -Is)" "$1" > runtime/stage.txt.tmp
    mv runtime/stage.txt.tmp runtime/stage.txt
}
trap 'state "STOP · report recovery"' ERR

sha256sum -c --quiet manifests/protocol.sha256
sha256sum -c --quiet manifests/input_freeze.sha256
sha256sum -c --quiet manifests/evaluation_stage.sha256
for panel in dev test budget c0; do
    test -f "manifests/${panel}_completed.json"
done

run_report() {
    "$X76_PY" -u -c 'import json, runpy; runpy.run_path("src/report87.py", init_globals={"json": json}, run_name="__main__")' "$1"
}

state "STATS MAIN · CPU recovery"
run_report main > logs/report_recovery_003_main.log 2>&1
state "MECHANISM · CPU recovery"
"$X76_PY" - <<'PY'
import json
from pathlib import Path

receipt = json.loads(Path("manifests/preliminary_decision.json").read_text())
assert not any(receipt[k].get("mechanism_admitted") for k in ("AdaMTP", "SATFormer")), "Review GPU admission using the frozen remaining-budget checks."
PY
"$X76_PY" -u src/mechanism87.py > logs/mechanism.log 2>&1
run_report final > logs/report_final.log 2>&1
state "COMPLETE"
"$X76_PY" -u src/seal87.py > logs/seal.log 2>&1
