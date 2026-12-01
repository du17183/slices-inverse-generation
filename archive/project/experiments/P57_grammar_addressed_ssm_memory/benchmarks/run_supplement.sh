#!/usr/bin/env bash
set -euo pipefail
source src/env.sh
test "$(hostname)" = compute-2
sha256sum --check --quiet manifests/cpu_input_lock.sha256
sha256sum --check --quiet manifests/supplement_lock.sha256
selection="$("$P57_PY" - <<'PY'
import json
from pathlib import Path
p=Path("benchmarks")
read=lambda f:json.loads(f.read_text())
assert read(p/"correctness.json")["status"] == read(p/"performance_gate.json")["status"] == "PASS"
assert not (p/"supplemental").exists()
prior=read(p/"launch_receipt.json")
assert prior["exit_code"]==0 and prior["physical"] in (0,5)
assert sum(read(f)["conservative_hold_wall_s"] for f in p.glob("attempt_*/launch_receipt.json"))+prior["conservative_hold_wall_s"]+400 < 3600
assert prior["uuid"].startswith("GPU-") and all(c in "GPU-0123456789abcdefABCDEF" for c in prior["uuid"])
print(f'export P57_PHYSICAL={prior["physical"]} CUDA_VISIBLE_DEVICES={prior["uuid"]}')
PY
)"
eval "$selection"
loc=benchmarks/supplemental
mkdir "$loc"
export TRITON_CACHE_DIR="$P57/runtime/cache/triton_supplement_cold"
mkdir "$TRITON_CACHE_DIR"
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory,process_name --format=csv > "$loc/processes_before.csv"
t0="$(date +%s.%N)"
set +e
timeout -k 10s 360s "$P57_PY" benchmarks/supplement.py
rc=$?
set -e
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory,process_name --format=csv > "$loc/processes_after.csv"
"$P57_PY" - "$t0" "$rc" <<'PY'
import json
import os
from pathlib import Path
import sys
import time
n=time.time()-float(sys.argv[1])
Path('benchmarks/supplemental/launch_receipt.json').write_text(json.dumps(
    dict(conservative_hold_wall_s=n,counted_gpu_hours=n/3600,exit_code=int(sys.argv[2]),
         uuid=os.environ['CUDA_VISIBLE_DEVICES'],physical=int(os.environ['P57_PHYSICAL'])),indent=2)+'\n')
PY
exit "$rc"
