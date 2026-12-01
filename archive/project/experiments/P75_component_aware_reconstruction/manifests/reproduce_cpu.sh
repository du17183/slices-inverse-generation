#!/usr/bin/env bash
# Copy manifests/, src/, gfnff_patch/guarded_targets.py and the isolated EOS patch
# into a fresh sibling under experiments/. The completed directory remains read-only.
source "$(dirname "${BASH_SOURCE[0]}")/cpu_env.sh"
if [[ -e SHA256SUMS ]]; then
    echo "Use a fresh sibling directory for CPU reproduction." >&2
    exit 1
fi
sha256sum --quiet -c manifests/{protocol,analysis_code}.sha256
mkdir -p source_audit graph_components matrices nullspace component_geometry parameterized_structures synthetic_tests eos_patch gfnff_patch regression statistics figures logs reports
{ hostname; lscpu; free -h; df -h .; nproc; cat /proc/loadavg; date -Iseconds; } > logs/cpu_preflight.txt
for p in ../P{71,72,73,74}_*/SHA256SUMS; do
    (cd "$(dirname "$p")" && sha256sum --quiet -c SHA256SUMS && wc -l SHA256SUMS)
done > logs/historical_integrity.log
python src/history75.py 2>&1 | tee logs/history.log
python src/gfnff75.py 2>&1 | tee logs/gfnff.log
python src/regression75.py 2>&1 | tee logs/regression.log
python src/equivalence75.py
python src/eos75.py 2>&1 | tee logs/eos_final.log
python src/reports75.py
python src/verify75.py
