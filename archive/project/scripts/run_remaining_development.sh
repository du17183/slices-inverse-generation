#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/project_env.sh"
cd "$PROJECT_DIR"
test "$(cat logs/baseline_eform_seed42/pipeline_status.txt)" = PASS
"$PROJECT_PY" - <<'PY'
import json
from pathlib import Path
p=Path("experiments/baseline_eform_seed42/evaluation")
e=json.loads((p/"evaluation.json").read_text())
r=json.loads((p/"proxy_formation_energy_per_atom.json").read_text())
assert e["reasonable"]>0 and r["eligible_predictions"]>0
PY
batch() {
    local gpu="$1"
    shift
    for item in "$@"; do
        local obj="${item%:*}" seed="${item#*:}" run
        run="experiments/baseline_${obj}_seed${seed}"
        bash scripts/gpu_run.sh "$gpu" --out "$run" --objective "$obj" --seed "$seed" || return $?
        bash scripts/cpu_evaluation.sh "$run" 6 || return $?
    done
}
batch 3 eform:43 bandgap:42 bandgap:44 joint:43 &
task3=$!
batch 4 eform:44 bandgap:43 joint:42 joint:44 &
task4=$!
rc=0
wait "$task3" || rc=$?
wait "$task4" || rc=$?
exit "$rc"
