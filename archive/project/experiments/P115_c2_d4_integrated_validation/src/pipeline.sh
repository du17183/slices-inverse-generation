#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source src/runtime.sh
stage="$1"
sha256sum -c manifests/prereg.sha256
"$PY115" -B -u src/lease115.py "$stage"
