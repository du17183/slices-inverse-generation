#!/usr/bin/env bash
set -Eeuo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
export CUDA_VISIBLE_DEVICES=
while [[ ! -s metrics/statistics.json ]]; do
    if [[ -e STOP_ALL ]]; then exit 1; fi
    if [[ -s metrics/gpu_driver_status.json ]] && python -c 'from p66 import read; raise SystemExit(read("metrics/gpu_driver_status.json")["status"]!="FAILED")'; then exit 1; fi
    sleep 15
done
python -u src/reports66.py > logs/delivery.log 2>&1
python -u src/verify66.py >> logs/delivery.log 2>&1
python -u src/hash66.py > .runtime/hash.log 2>&1
sha256sum --check --quiet SHA256SUMS
sha256sum SHA256SUMS > .runtime/verified_manifest_digest.txt
