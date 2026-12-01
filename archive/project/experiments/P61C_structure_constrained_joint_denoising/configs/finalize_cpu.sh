#!/usr/bin/env bash
set -Eeuo pipefail
source "$(dirname "$0")/runtime.sh"
export CUDA_VISIBLE_DEVICES=
test -s metrics/main_receipt.json
test "$(tail -n1 metrics/main_lease.tsv | cut -f6)" = 0
python -B src/evidence61.py
test -s metrics/final_statistics.json
python -B src/report61.py
