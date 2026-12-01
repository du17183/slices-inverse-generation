#!/bin/bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source src/env.sh
[ "$(hostname)" = compute-2 ]
date -Is
hostname
nproc
free -h
df -h / @LOCAL_PATH@
test -s "$P50/SHA256SUMS"
"$P51_PY" -u src/run51.py
date -Is
