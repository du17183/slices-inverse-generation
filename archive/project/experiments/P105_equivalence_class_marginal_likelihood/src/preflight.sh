#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source src/env.sh
test "$(hostname -s)" = compute-2
hostname > logs/hostname.txt
nvidia-smi > logs/nvidia-smi_readonly.txt
lscpu > logs/lscpu.txt
free -h > logs/free.txt
df -h . > logs/disk.txt
"$PY105" -V > logs/python.txt
sha256sum -c --quiet manifests/protocol.sha256
