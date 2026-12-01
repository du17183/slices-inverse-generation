#!/bin/bash
# Finalize the scientific output on the original CPU host after GPU handoff.
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$P47"
export CUDA_VISIBLE_DEVICES=''
exec 8>runtime/compute-2_cpu_finish.lock
flock -n 8
test -s data/gpu_receipt.json
"$P47_PY" -u src/eval47_readiness.py > logs/reconstruction_compute-2_resume.log 2>&1
test -s data/cpu_receipt.json
"$P47_PY" -u src/stats47.py > logs/stats.log 2>&1
"$P47_PY" -u src/publish47.py --complete > logs/publish.log 2>&1
"$P47_PY" - <<'PY'
from study47 import DATA, HERE, data

g = data(DATA / 'gpu_receipt.json')
resume = HERE / 'runtime/compute-2_gpu0_resume_001'
parity = data(resume / 'token_parity.json')
endpoint = data(resume / 'endpoint_identity.json')
report = HERE / 'reports/P47_compute_efficiency.md'
body = report.read_text().replace('CPU 固定 24 个物理核，单个已暖进程池', 'CPU 固定 24 个物理核，按连续的运行段复用进程池')
report.write_text(body + f'''
## 跨主机用量与续跑

compute-1 的 GPU0 和 GPU3 分别使用 {g['gpu0_elapsed_s']/60:.2f} 和 {g['gpu3_parallel_elapsed_s']/60:.2f} 分钟。compute-2 的 GPU0 接续使用 {g['compute-2_gpu0_recovery_elapsed_s']/60:.2f} 分钟，合计 {g['elapsed_s']/3600:.5f} GPU·h。compute-2 以最终 A6 权重回放 C0、C2 各 {parity['C0']['n']} 条工程请求，在完整词元序列逐位一致后接续。工程回放不进入正式结果。

A6 C2 的早期 140 条来自 compute-1。由于 GPU0 停止时未产生完整计时文件，这部分采用 C0 文件至最后一批 C2 文件写出的 {endpoint['a6_c2_prior_mtime_estimate_s']:.2f} 秒区间，包含部分调度与文件开销。余下 360 条和 A4 的 1,000 条来自 compute-2。时间比较受设备负载和调度影响。

[跨主机回执](../data/compute-2_gpu0_resume_receipt.json) · [跨主机逐位检查](../runtime/compute-2_gpu0_resume_001/token_parity.json) · [完整台账](../data/gpu_receipt.json)。
''')
readme = HERE / 'README.md'
readme.write_text(readme.read_text().replace('工程 64 请求', f"工程 {g['coverage']['engineering_requests']} 请求"))
PY
"$P47_PY" -u src/check47.py > logs/verification.log 2>&1
{
  printf 'README.md\0'
  find config src data reports runs logs -type f -print0
  printf '%s\0' runtime/compute-2_gpu0_resume_001/{token_parity,endpoint_identity}.json
} | LC_ALL=C sort -z | xargs -0 sha256sum > SHA256SUMS.pending
mv SHA256SUMS.pending SHA256SUMS
sha256sum --quiet -c SHA256SUMS
sha256sum SHA256SUMS > runtime/final_archive_sha256.txt
