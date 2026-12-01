#!/usr/bin/env bash
set -euo pipefail
source src/env.sh
test "$(hostname)" = compute-2
sha256sum -c --quiet manifests/launch.sha256
sha256sum -c --quiet manifests/timing.sha256
if test -e logs/timing_invocation.json; then exit 1; fi
selection="$("$P57B_PY" - <<'PY'
import json,subprocess,time
from pathlib import Path
main=json.loads(Path('logs/gpu_invocation.json').read_text())
assert not main['exit_code'] and main['physical'] in (0,5)
assert main['seconds']+185<2700
i,uuid=main['physical'],main['uuid']
vals=[c.strip() for c in subprocess.check_output(
    ['nvidia-smi','-i',str(i),'--query-gpu=uuid,name,memory.free,utilization.gpu','--format=csv,noheader,nounits'],
    text=True).strip().split(',')]
assert vals[:2]==[uuid,'NVIDIA H20'] and int(vals[2])>=10240 and int(vals[3])<85
assert uuid.startswith('GPU-') and all(c in 'GPU-abcdefABCDEF0123456789' for c in uuid)
print(f'export CUDA_VISIBLE_DEVICES={uuid} P57B_GPU_IDX={i} P57B_GPU_START={time.time()-main["seconds"]}')
PY
)"
eval "$selection"
start="$(date +%s.%N)"
set +e
timeout -k 8s 165s "$P57B_PY" src/timing_trained.py
code=$?
set -e
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory,process_name --format=csv > logs/processes_timing_end.csv
"$P57B_PY" - "$start" "$code" <<'PY'
from pathlib import Path
import time,sys,os,json
time_s=time.time()-float(sys.argv[1])
Path('logs/timing_invocation.json').write_text(json.dumps(dict(
    seconds=time_s,gpu_hours=time_s/3600,exit_code=int(sys.argv[2]),physical=int(os.environ['P57B_GPU_IDX']),
    uuid=os.environ['CUDA_VISIBLE_DEVICES']),indent=2)+'\n')
PY
exit "$code"
