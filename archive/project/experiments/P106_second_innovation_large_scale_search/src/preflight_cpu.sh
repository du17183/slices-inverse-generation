#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source src/env.sh
test "$(hostname -s)" = compute-2
hostname > logs/host.txt
lscpu > logs/lscpu.txt
free -h > logs/ram.txt
df -h . > logs/disk.txt
"$PY106" -V > logs/python.txt
sha256sum -c --quiet manifests/prereg.sha256
