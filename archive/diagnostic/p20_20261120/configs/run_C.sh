#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
source configs/env.sh
test "$(hostname)" = compute-2
test "$(cat logs/B_exit.txt)" = 0
sha256sum -c --quiet configs/protocol.sha256
trap 'rc=$?; echo "$rc" > logs/C_exit.txt' EXIT
"$PY" -Bu src/constructive_identifiability.py
"$PY" -Bu src/rewrap_check.py
