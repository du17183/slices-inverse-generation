#!/usr/bin/env bash
set -euo pipefail
source src/env.sh
test "$(hostname)" = compute-2
sha256sum -c --quiet manifests/design.sha256
sha256sum -c --quiet manifests/launch.sha256
test ! -e logs/gpu_invocation.json
nvidia-smi --query-gpu=index,uuid,name,memory.free,utilization.gpu --format=csv,noheader,nounits > logs/cards_start.csv
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory,process_name --format=csv > logs/processes_start.csv
selection="$("$P57B_PY" - <<'PY'
from pathlib import Path
import csv,json
assert json.loads(Path('data/cpu_qa.json').read_text())['status']=='PASS'
assert json.loads(Path('config/locked.json').read_text())['gpu_max_seconds']==2700
with open('logs/cards_start.csv') as f:
    eligible=[(int(free),-int(load),idx,uuid) for idx,uuid,name,free,load in (list(map(str.strip,row)) for row in csv.reader(f)) if
              idx in ('0','5') and name=='NVIDIA H20' and int(load)<85 and int(free)>=10240]
if not eligible:
    raise SystemExit("No shared authorized GPU fits the preset availability floor")
_,_,idx,uuid=max(eligible)
assert len(uuid)==40 and uuid.startswith('GPU-') and all(c in 'GPU-abcdefghABCDEF0123456789' for c in uuid)
print(f'export CUDA_VISIBLE_DEVICES={uuid} P57B_GPU_IDX={idx}')
PY
)"
eval "$selection"
P57B_GPU_START=$(date +%s.%N)
export P57B_GPU_START
set +e
timeout -k 8s 2680s "$P57B_PY" src/gpu_pilot.py
code=$?
set -e
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory,process_name --format=csv > logs/processes_end.csv
"$P57B_PY" - "$code" <<'PY'
import json,os,sys,time
from pathlib import Path
t=float(os.environ['P57B_GPU_START'])
wall=time.time()-t
Path("logs/gpu_invocation.json").write_text(json.dumps(
    dict(start=t,seconds=wall,gpu_hours=wall/3600,exit_code=int(sys.argv[1]),
         physical=int(os.environ['P57B_GPU_IDX']),uuid=os.environ['CUDA_VISIBLE_DEVICES']),
    indent=2)+'\n')
PY
exit "$code"
