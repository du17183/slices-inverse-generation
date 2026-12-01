#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/project_env.sh"
cd "$PROJECT_DIR"
run=experiments/smoke_eform_seed42_v2
"$PROJECT_PY" - "$run" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1])
a=json.loads((p/"overfit.json").read_text())
b=json.loads((p/"evaluation/evaluation.json").read_text())
assert a["passed"] and b["requests"]==100 and b["reasonable"]>0
PY
bash scripts/gpu_run.sh 3 --out experiments/baseline_eform_seed42 --objective eform --seed 42
bash scripts/cpu_evaluation.sh experiments/baseline_eform_seed42 8
