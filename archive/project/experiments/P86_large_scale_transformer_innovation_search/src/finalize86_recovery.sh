#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env86.sh"
cd "$P86_HOME"
test "$(hostname)" = compute-2
test -z "$CUDA_VISIBLE_DEVICES"
exec 9>runtime/evaluation.lock
flock -n 9
state() { printf '%s %s\n' "$(TZ=Asia/Shanghai date -Is)" "$*" > runtime/eval_status.partial; mv runtime/eval_status.partial runtime/evaluation_status.txt; }
trap 'rc=$?; if ((rc)); then state STOP "report recovery exit=$rc"; fi' EXIT
sha256sum -c --quiet manifests/compute_freeze.sha256
sha256sum -c --quiet manifests/evaluation_contract.sha256
for phase in dev test c0 diag; do
    test -s "$phase/analysis/cpu_receipt.json"
    sha256sum -c --quiet "manifests/${phase}_freeze.sha256"
done
python3 - <<'PY'
import json
with open("logs/gpu_budget.json") as f:
    q=json.load(f)
assert all(x["status"] is not None for x in q)
PY
state REPORT_CPU_RECOVERY
"$X76_PY" -u src/report86.py final >>logs/report_recovery.log 2>&1
state COMPLETE
"$X76_PY" -u src/seal86.py >>logs/seal.log 2>&1
