#!/usr/bin/env bash
set -euo pipefail
export P112_RUNTIME="$PWD/src/runtime.sh"
source "$P112_RUNTIME"
for ((i=0;i<1800;i++)); do
  if [[ -s data/reva/REVA_decision.json ]]; then break; fi
  if [[ -s logs/h3_h4_pipeline.exit ]] && ! grep -q '^0$' logs/h3_h4_pipeline.exit; then exit 4; fi
  for f in logs/reva_{pilot,train_11201,train_11202,train_11203,generate}_gpu.log logs/h4_{p96,p0,alignn,metrics,analysis}.log; do
    if [[ -f "$f" ]] && grep -q 'Traceback (most recent call last)' "$f"; then exit 6; fi
  done
  sleep 4
done
test -s data/reva/REVA_decision.json
"$PY112" -B -u src/reports112.py
"$PY112" -B -u src/verify112.py >logs/verification.log 2>&1
"$PY112" -B -u src/archive112.py >logs/archive.log 2>&1
sha256sum -c --quiet SHA256SUMS
