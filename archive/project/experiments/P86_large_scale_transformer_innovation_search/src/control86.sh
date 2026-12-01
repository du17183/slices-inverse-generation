#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env86.sh"
cd "$P86_HOME"
test "$(hostname)" = compute-2
exec 9>runtime/controls.lock
flock -n 9
printf '%s\n' "$$" > runtime/control.pid
state() { printf '%s %s\n' "$(TZ=Asia/Shanghai date -Is)" "$*" > runtime/control_status.txt; }
trap 'rc=$?; if (( rc )); then state STOP "$rc"; fi' EXIT
sha256sum -c --quiet manifests/user_protocol.sha256
state CPU
"$X76_PY" -u src/prepare86.py >>logs/preparation.log 2>&1
"$X76_PY" -u src/validation86.py MLE K2 >>logs/control_cpu.log 2>&1
for arm in MLE K2; do grep -q '"status": "PASS"' "manifests/cpu_check_$arm.json"; done
state GPU_PROBE
"$X76_PY" -u src/lease86.py 0 160 train86.py benchmark MLE >>logs/control_bench0.log 2>&1 & j0=$!
"$X76_PY" -u src/lease86.py 6 160 train86.py benchmark K2 >>logs/control_bench6.log 2>&1 & j6=$!
rc=0
wait "$j0" || rc=$?
wait "$j6" || rc=$?
(( rc == 0 ))
for key in gpu0_MLE gpu6_K2; do grep -q '"status": "PASS"' "manifests/benchmark_$key.json"; done
state TRAIN
"$X76_PY" -u src/lease86.py 0 610 train86.py train MLE >>logs/train_MLE.log 2>&1 & j0=$!
"$X76_PY" -u src/lease86.py 6 610 train86.py train K2 >>logs/train_K2.log 2>&1 & j6=$!
wait "$j0" || rc=$?
wait "$j6" || rc=$?
(( rc == 0 ))
state COMPLETE
