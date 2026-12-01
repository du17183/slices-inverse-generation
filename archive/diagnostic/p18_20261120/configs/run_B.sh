#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
source configs/env.sh
test "$(hostname)" = compute-2
test "$(cat logs/A_exit.txt)" = 0
sha256sum -c --quiet configs/{protocol,pilot_rounds}.sha256
trap 'rc=$?; echo "$rc" > logs/B_exit.txt' EXIT
"$PY" -Bu src/orbit_initialization.py
