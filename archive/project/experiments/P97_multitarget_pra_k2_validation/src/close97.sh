#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source src/env.sh
for stamp in reconstruction_done ALIGNN_done P0_done matching_done condition_swap_done gpu_generation_summary; do
    test -f "manifests/$stamp.json"
done
"$PY97" -u src/statistics97.py > logs/statistics.log 2>&1
"$PY97" -u src/report97.py > logs/report.log 2>&1
"$PY97" -u src/verify97.py > logs/final_verification.log 2>&1
"$PY97" src/readme97.py
{ find README.md manifests src logs reports data -type f ! -path '*/__pycache__/*' ! -name '*.partial' -print0
  find runtime -type f \( -name 'worker.log' -o -name '*dispatch*.pid' \) -print0
} | LC_ALL=C sort -zu | xargs -0 sha256sum > SHA256SUMS
sha256sum -c --quiet SHA256SUMS
