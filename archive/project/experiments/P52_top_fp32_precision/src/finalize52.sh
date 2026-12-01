#!/bin/bash
set -euo pipefail
cd "$(dirname "$(realpath "${BASH_SOURCE[0]}")")/.."
source src/env.sh
export CUDA_VISIBLE_DEVICES=""
[ "$(hostname)" = compute-2 ]
"$P52_PY" -u src/statistics52.py
"$P52_PY" -u src/report52.py
"$P52_PY" -u src/proxy_tail52.py
"$P52_PY" -u src/verify52.py
