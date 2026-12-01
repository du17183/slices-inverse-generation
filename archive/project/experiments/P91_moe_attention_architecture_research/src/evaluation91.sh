#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env91.sh"
cd "$P91_HOME"
test "$(hostname)" = compute-2
exec 9>runtime/evaluation.lock
flock -n 9
sha256sum -c --quiet manifests/protocol.sha256 manifests/data_freeze.sha256 manifests/component_registry.sha256 manifests/components_source.sha256 manifests/evaluation_source.sha256
limit=$((SECONDS+5800))
while :; do
  count="$(find runtime -maxdepth 1 -name 'component_*.status' | wc -l)"
  if test "$count" = 7; then break; fi
  test "$SECONDS" -lt "$limit"
  sleep 4
done
"$X76_PY" -u src/evaluate91.py
