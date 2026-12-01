#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
source configs/env.sh
test "$(hostname)" = compute-2
test "$(cat logs/A_dataset_exit.txt)" = 0
sha256sum -c --quiet configs/protocol.sha256
trap 'rc=$?; echo "$rc" > logs/A_compare_exit.txt' EXIT
"$PY" -Bu src/orbit_identifiability.py
