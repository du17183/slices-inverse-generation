#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source src/runtime.sh
sha256sum -c manifests/analysis_contract.sha256
"$PY114" -B src/source114.py
"$PY114" -B src/replay114.py
"$PY114" -B src/stats114.py
"$PY114" -B src/cost114.py
"$PY114" -B src/cif114.py
"$PY114" -B src/report114.py
