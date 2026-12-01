#!/usr/bin/env bash
# Copy manifests/, src/, eos_replay/P74C_eos_reserve_patch/,
# and reports/P74_statistical_protocol.md to a fresh sibling under experiments/.
source "$(dirname "${BASH_SOURCE[0]}")/cpu_env.sh"
if [[ -e SHA256SUMS ]]; then
    echo "The sealed delivery is read-only. Replay in a fresh sibling directory." >&2
    exit 1
fi
sha256sum --quiet -c manifests/{user_protocol,statistical_protocol,analysis_code}.sha256
mkdir -p source_audit periodic_graph connectivity matrices nullspace synthetic_tests reconstruction eos_replay graph_validation statistics figures logs reports
{ hostname; lscpu; free -h; df -h .; nproc; cat /proc/loadavg; date -Iseconds; } > logs/cpu_preflight.txt
for p in ../P{71,72,73}_*/SHA256SUMS; do
    (cd "$(dirname "$p")" && sha256sum --quiet -c SHA256SUMS && wc -l SHA256SUMS)
done > logs/historical_integrity.log
python src/history74.py | tee logs/history.log
python src/synthetic74.py | tee logs/synthetic.log
timeout 120s python src/synthetic74.py --upstream-only 2>&1 | tee logs/three_upstream_full_trace.log
python src/components74.py | tee logs/components.log
python src/validators74.py | tee logs/validators.log
python src/verify74.py --native | tee logs/native_recheck.log
python src/reports74.py
python src/verify74.py | tee logs/delivery_validation.log
