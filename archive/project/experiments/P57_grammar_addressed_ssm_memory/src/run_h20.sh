#!/usr/bin/env bash
set -euo pipefail
source src/env.sh
test "$(hostname)" = compute-2
sha256sum --check --quiet manifests/cpu_input_lock.sha256
test -s data/cpu_tests.json
if test -e benchmarks/launch_receipt.json; then
    echo 'P57-A already attempted' >&2
    exit 1
fi
nvidia-smi --query-gpu=index,uuid,name,memory.free,utilization.gpu --format=csv,noheader,nounits > benchmarks/resources_before.csv
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory,process_name --format=csv > benchmarks/processes_before.csv
selection="$("$P57_PY" - <<'PY'
import csv
import json
with open('configs/contract.json') as stream:
    conf=json.load(stream)
with open('benchmarks/resources_before.csv') as stream:
    possible=[(int(free), -int(use), i, uuid) for i,uuid,name,free,use in
              (list(map(str.strip,r)) for r in csv.reader(stream))
              if i in {'0','5'} and 'H20' in name and int(free)>=conf['min_free_mib']
              and int(use)<conf['max_shared_utilization_pct']]
if not possible:
    raise SystemExit('No authorized card meets shared resource budget')
_,_,i,uuid=max(possible)
assert uuid.startswith('GPU-') and all(ch in 'GPU-0123456789abcdefABCDEF' for ch in uuid)
# Include previously released contexts in the authorized 1 GPU-hour cap.
from pathlib import Path
receipts=sorted(Path('benchmarks').glob('attempt_*/launch_receipt.json'))
old=[json.loads(p.read_text()) for p in receipts]
assert all(a['physical']==int(i) and a['uuid']==uuid for a in old), 'Resume requires the original card'
assert sum(a['conservative_hold_wall_s'] for a in old)+conf['gpu_process_hard_seconds']+20 <= conf['gpu_total_hours']*3600
print(f'export P57_PHYSICAL={i} CUDA_VISIBLE_DEVICES={uuid}')
PY
)"
eval "$selection"
t0="$(date +%s.%N)"
set +e
timeout -k 10s 3300s "$P57_PY" benchmarks/run_gpu.py
rc=$?
set -e
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory,process_name --format=csv > benchmarks/processes_after.csv
nvidia-smi --query-gpu=index,uuid,name,memory.free,utilization.gpu --format=csv,noheader,nounits > benchmarks/resources_after.csv
"$P57_PY" - "$t0" "$rc" <<'PY'
import json
import os
from pathlib import Path
import sys
import time
start=float(sys.argv[1])
wall=time.time()-start
Path('benchmarks/launch_receipt.json').write_text(json.dumps(dict(exit_code=int(sys.argv[2]),
    start_unix=start, conservative_hold_wall_s=wall, counted_gpu_hours=wall/3600,
    physical=int(os.environ['P57_PHYSICAL']),uuid=os.environ['CUDA_VISIBLE_DEVICES'],
    scope='selected-card Python start to post-exit process snapshot, one H20'),indent=2)+'\n')
PY
exit "$rc"
