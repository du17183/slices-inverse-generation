#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env83.sh"
cd "$P83_HOME"
test "$(hostname)" = compute-2
mkdir -p {B1,B2,B3}/runtime
sha256sum -c --quiet manifests/{formal_freeze,initial_source}.sha256
printf '%s STATISTICS B1 recovered\n' "$(TZ=Asia/Shanghai date -Is)" > runtime/background_status.txt
printf '%s\n' "$$" > runtime/background.pid
trap 'rc=$?; if (( rc )); then printf "%s STOP B1 CPU recovery exit=%s\n" "$(TZ=Asia/Shanghai date -Is)" "$rc" > runtime/background_status.txt; fi' EXIT
if ! test -s B1/analysis/cpu_receipt.json; then
  "$X76_PY" -u src/stats83.py B1 >> logs/B1_statistics.log 2>&1
fi
exec bash src/driver83.sh
