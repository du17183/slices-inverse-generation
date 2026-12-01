#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env83.sh"
cd "$P83_HOME"
test "$(hostname)" = compute-2
exec 9>runtime/driver.lock
flock -n 9
export PYTHONUNBUFFERED=1
state() { printf '%s %s\n' "$(TZ=Asia/Shanghai date -Is)" "$*" > runtime/background_status.txt.tmp; mv runtime/background_status.txt.tmp runtime/background_status.txt; }
trap 'rc=$?; if (( rc )); then state STOP "exit=$rc line=$LINENO"; fi' EXIT
printf '%s\n' "$$" > runtime/background.pid
if ! test -s manifests/identity_audit.json; then
  state AUDIT
  "$X76_PY" -u src/prepare83.py prepare >> logs/checkpoint_audit.log 2>&1
fi
pair() {
  local phase="$1" cap0="$2" cap6="$3" a b rc=0
  "$X76_PY" -u src/lease83.py 0 "$cap0" generate83.py "$phase" >> "logs/${phase}_gpu0.log" 2>&1 & a=$!
  "$X76_PY" -u src/lease83.py 6 "$cap6" generate83.py "$phase" >> "logs/${phase}_gpu6.log" 2>&1 & b=$!
  wait "$a" || rc=$?
  wait "$b" || rc=$?
  return "$rc"
}
if ! test -s manifests/formal_freeze.sha256; then
  state BENCHMARK
  pair benchmark 210 210
  "$X76_PY" -u src/prepare83.py plan >> logs/budget_plan.log 2>&1
fi
sha256sum -c --quiet manifests/formal_freeze.sha256
read -r cap0 cap6 panels <<< "$(python3 - <<'PY'
import json
x=json.load(open("configs/compute_lock.json"))
print(x["launch_caps_s"]["0"],x["launch_caps_s"]["6"]," ".join(x["phases"]))
PY
)"
for phase in $panels; do
  if test -s "$phase/analysis/cpu_receipt.json"; then continue; fi
  state RUN "$phase"
  "$X76_PY" -u src/cpu83.py reconstruction "$phase" >> "logs/${phase}_reconstruction.log" 2>&1 & rec=$!
  "$ALIGNN_PY" -u src/cpu83.py alignn "$phase" >> "logs/${phase}_alignn.log" 2>&1 & align=$!
  rc=0
  if ! test -s "$phase/generation/complete.txt"; then
    pair "$phase" "$cap0" "$cap6" || rc=$?
    if (( rc )); then
      kill "$rec" "$align" 2>/dev/null || true
      wait "$rec" "$align" 2>/dev/null || true
      exit "$rc"
    fi
    date -Is > "$phase/generation/complete.txt"
  fi
  state CPU "$phase"
  wait "$rec" || rc=$?
  wait "$align" || rc=$?
  (( rc == 0 ))
  state STATISTICS "$phase"
  "$X76_PY" -u src/stats83.py "$phase" >> "logs/${phase}_statistics.log" 2>&1
done
state REPORTS
"$X76_PY" -u src/report83.py >> logs/reports.log 2>&1
state COMPLETE
