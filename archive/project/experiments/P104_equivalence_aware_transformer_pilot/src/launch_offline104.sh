#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source src/runtime104.sh
export CUDA_VISIBLE_DEVICES=''
export HOME="$p104/logs/home"
mkdir -p "$HOME"
"$PY104" -u src/offline104.py P96 24 >logs/P96.log 2>&1 &
p96=$!
"$ALIGNN_PY" -u src/offline104.py ALIGNN 6 >logs/ALIGNN.log 2>&1 &
alignn=$!
"$PY104" -u src/offline104.py P0 6 >logs/P0.log 2>&1 &
p0=$!
"$PY104" -u src/offline104.py match 6 >logs/matching.log 2>&1 &
matching=$!
code=0
for pid in "$p96" "$alignn" "$p0" "$matching"; do
    wait "$pid" || code=1
done
if [[ "$code" -ne 0 ]]; then exit 1; fi
printf '%s\n' 'EVALUATION_COMPLETE' > manifests/offline_pipeline_complete.txt
