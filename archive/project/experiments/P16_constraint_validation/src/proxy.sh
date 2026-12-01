#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$P16"
export CUDA_VISIBLE_DEVICES=''
rc=0
env -u PYTHONPATH "$P14/environment/.alignn/bin/python" src/properties.py > logs/property.log 2>&1 || rc=$?
printf '%s\n' "$rc" > logs/property_status.txt
exit "$rc"
