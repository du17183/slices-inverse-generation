#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source src/runtime.sh
test -f logs/raw_pipeline_complete
"$PY113" -B -u src/stats113.py test
"$PY113" -B -u src/report113.py formal
"$PY113" -B -u src/verify113.py
find README.md src reports manifests data logs \
  \( -path logs/cache -o -path logs/tmp -o -path logs/home -o -name '__pycache__' -o -name scratch \) -prune \
  -o -type f -print0 | LC_ALL=C sort -z | xargs -0 -r sha256sum > SHA256SUMS.partial
mv SHA256SUMS.partial SHA256SUMS
sha256sum -c --quiet SHA256SUMS
