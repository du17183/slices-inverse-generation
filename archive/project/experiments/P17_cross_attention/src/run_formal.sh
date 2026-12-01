#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$P17"
sha256sum -c --quiet configs/design.sha256
test "$(cat logs/pilot_gpu_status.txt)" = 0
sha256sum src/{sample.py,kv.py,campaign.sh,run_formal.sh} > configs/sample_source.sha256
bash src/campaign.sh 3 > logs/formal_gpu3.log 2>&1 &
pid3=$!
pid4=
nvidia-smi -i 4 --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv > logs/formal_gpu4_availability.csv
nvidia-smi -i 4 --query-compute-apps=gpu_uuid,pid,used_memory --format=csv > logs/formal_gpu4_availability_processes.csv
if [ "$(wc -l < logs/formal_gpu4_availability_processes.csv)" -eq 1 ] &&
   awk -F, 'NR==2 {if ($3+0!=0 || $4+0!=0) exit 1}' logs/formal_gpu4_availability.csv; then
  bash src/campaign.sh 4 > logs/formal_gpu4.log 2>&1 &
  pid4=$!
fi
rc3=0
rc4=0
wait "$pid3" || rc3=$?
if [[ -n "$pid4" ]]; then wait "$pid4" || rc4=$?; fi
printf '%s %s\n' "$rc3" "$rc4" > logs/formal_exit.txt
[[ "$rc3" == 0 && "$rc4" == 0 ]]
