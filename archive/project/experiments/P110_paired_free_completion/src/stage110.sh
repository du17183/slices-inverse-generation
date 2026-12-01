#!/usr/bin/env bash
set -euo pipefail
export P110_RUNTIME="$PWD/src/runtime.sh"
source "$P110_RUNTIME"
stage="$1"
if [[ "$stage" == "pilot" ]]; then
  while [[ ! -s manifests/pilot_gpu.json ]]; do sleep 3; done
fi
"$PY110" -c "import json; assert json.load(open('manifests/${stage}_gpu.json'))['status']=='PASS'"
"$PY110" -u src/geometry110.py "$stage" >"logs/${stage}_p96.log" 2>&1
"$ALIGNN_PY" -u src/properties110.py "$stage" >"logs/${stage}_alignn.log" 2>&1
