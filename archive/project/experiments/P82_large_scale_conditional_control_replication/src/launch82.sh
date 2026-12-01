#!/usr/bin/env bash
set -eo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env82.sh"
cd "$P82_HOME"
exec "$X76_PY" -u src/lease82.py "$@"
