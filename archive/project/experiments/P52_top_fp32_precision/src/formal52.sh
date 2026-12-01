#!/bin/bash
set -euo pipefail
cd "$(dirname "$(realpath "${BASH_SOURCE[0]}")")/.."
source src/env.sh
export CUDA_VISIBLE_DEVICES=""
[ "$(hostname)" = compute-2 ]
"$P52_PY" -u src/gpu52.py train
"$P52_PY" -u src/estimate52.py after_train
"$P52_PY" -u src/evaluate52.py > logs/cpu_reconstruction.log 2>&1 &
cpu_pid=$!
set +e
"$P52_PY" -u src/gpu52.py sample
sample_rc=$?
if [ "$sample_rc" -eq 0 ]; then
  "$P52_PY" -u src/estimate52.py before_controls && "$P52_PY" -u src/gpu52.py controls
  control_rc=$?
else
  control_rc=125
fi
printf '{"sample_rc":%s,"controls_rc":%s}\n' "$sample_rc" "$control_rc" > data/gpu_driver_done.json
wait "$cpu_pid"
