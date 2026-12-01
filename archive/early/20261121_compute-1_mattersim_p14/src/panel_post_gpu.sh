#!/usr/bin/env bash
set -eu
source src/environment.sh
export CUDA_VISIBLE_DEVICES=''
sha256sum -c audit/panel_lock.sha256 > audit/post_gpu_lock_verify.log
sha256sum -c audit/formal_source_lock.sha256 >> audit/post_gpu_lock_verify.log
date --iso-8601=ns > audit/nequip_start.txt
bash src/parallel_cpu.sh nequip_single src/run_nequip_worker.py single
bash src/parallel_cpu.sh nequip_relax src/run_nequip_worker.py relax
"$P14_PY" src/benchmark_batch.py --cpu-pbe-only > audit/nequip_pbe.log 2>&1
date --iso-8601=ns > audit/nequip_end.txt
