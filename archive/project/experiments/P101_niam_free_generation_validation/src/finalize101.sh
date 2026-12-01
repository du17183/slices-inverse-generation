#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source src/env.sh
origin=$(date +%s)
while [[ ! -s manifests/formal_resources.json ]]; do
    if (( $(date +%s) - origin > 3600 )); then exit 2; fi
    sleep 15
done
"$PY101" -c 'import json; from pathlib import Path; assert all(r["status"]=="PASS" for r in json.loads(Path("manifests/formal_resources.json").read_bytes())["leases"])'
"$PY101" -u src/post101.py prefix > logs/prefix_audit.log 2>&1
while [[ ! -s manifests/matching_done.json ]]; do
    if (( $(date +%s) - origin > 7200 )); then exit 3; fi
    if grep -q '^Traceback (most recent call last):' logs/{matching,ALIGNN,P0}.log; then exit 4; fi
    sleep 15
done
"$PY101" -u src/post101.py nearest > logs/nearest_geometry.log 2>&1
"$PY101" -u src/report101.py > logs/report.log 2>&1
"$PY101" -u src/seal101.py
