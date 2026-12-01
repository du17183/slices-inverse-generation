#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
source configs/env.sh
test "$(hostname)" = compute-2
test "$(git -C "$parent/upstream" rev-parse HEAD)" = 94ef8e079b69c37138159805e3c701b8df87a5d7
sha256sum --check --quiet configs/protocol.sha256 configs/input.sha256 configs/ablation_contract.sha256 configs/variable_metric_contract.sha256
phase="$1"
case "$phase" in
  A) script=audit ;;
  pilot|scale|variable_matched) script=recover ;;
  mlip|mlip_matched) script=evaluate_mlip ;;
  D) script=multistart ;;
  *) exit 2 ;;
esac
test ! -e "logs/${phase}_exit.txt"
trap 'rc=$?; echo "$rc" > "logs/${phase}_exit.txt"' EXIT
"$PY" -u -B "src/$script.py" "$phase"
