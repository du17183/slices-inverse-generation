#!/usr/bin/env bash
set -euo pipefail
export P112_RUNTIME="$PWD/src/runtime.sh"
source "$P112_RUNTIME"
for ((i=0;i<1260;i++)); do
  if [[ -s data/test/D4_decision.json ]]; then break; fi
  if [[ -s manifests/combination_test_lease.json ]] && ! grep -q '"status": "PASS"' manifests/combination_test_lease.json; then exit 5; fi
  for f in logs/h2_{p96,p0,alignn,metrics,analysis}.log; do
    if [[ -f "$f" ]] && grep -q 'Traceback (most recent call last)' "$f"; then exit 6; fi
  done
  sleep 4
done
test -s manifests/REVA_schedule_CPU_gate.json
sha256sum -c manifests/reva_scope.sha256
sha256sum -c manifests/reva_sources.sha256
bash src/h3_h4_pipeline.sh
