#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
export CUDA_VISIBLE_DEVICES=
stage="$1"
test -s "metrics/${stage}_reconstruction_receipt.json"
mapfile -t panels < <(python -B -c 'from p64 import read; import sys; print("\n".join(sorted({x["panel"] for x in read("manifests/"+sys.argv[1]+"_jobs.json").values()})))' "$stage")
batch=()
for panel in "${panels[@]}"; do
    python -B -u src/analyze64.py "$stage" "$panel" > "logs/analysis_${panel}.log" 2>&1 &
    batch+=("$!")
    if (( ${#batch[@]} == 4 )); then
        for i in "${batch[@]}"; do wait "$i"; done
        batch=()
    fi
done
for i in "${batch[@]}"; do wait "$i"; done
