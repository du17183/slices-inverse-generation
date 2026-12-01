#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source src/env.sh
test "$(hostname -s)" = compute-2
export CUDA_VISIBLE_DEVICES=''
"$PY105" src/mass105.py > logs/mass.log 2>&1
"$PY105" src/enumerate105.py > logs/enumerate.log 2>&1
"$PY105" src/is105.py > logs/is.log 2>&1
