#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source src/env.sh
test "$(hostname -s)" = compute-2
"$PY105" src/compute105.py > logs/compute.log 2>&1
