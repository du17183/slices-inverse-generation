#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
source configs/env.sh
test "$(hostname)" = compute-2
test "$(git -C "$parent/upstream" rev-parse HEAD)" = 94ef8e079b69c37138159805e3c701b8df87a5d7
sha256sum -c --quiet configs/{input,protocol}.sha256
trap 'rc=$?; echo "$rc" > logs/A_dataset_exit.txt' EXIT
"$PY" -Bu src/orbit_dataset.py
