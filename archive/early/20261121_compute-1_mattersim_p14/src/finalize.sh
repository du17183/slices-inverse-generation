#!/usr/bin/env bash
set -euo pipefail
source src/environment.sh
export CUDA_VISIBLE_DEVICES=''
if [[ ! -f audit/analysis_summary.json ]]; then
    "$P14_PY" src/analysis.py > audit/analysis.log 2>&1
fi
"$P14_PY" src/render_reports.py > audit/reports.log 2>&1
"$P14_PY" src/verify_delivery.py > audit/delivery_checks.log 2>&1
"$P14_PY" - <<'PY'
from pathlib import Path
import shutil
for model in ('mattersim_1m','mattersim_5m','nequip'):
    for src in Path('relaxation',model).glob('*/*/after.*'):
        structure,mode=src.parent.parent.name,src.parent.name
        folder=Path('structures',model,structure)
        folder.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(src,folder/(mode+src.suffix))
PY
find . -path './runtime' -prune -o -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > runtime/tmp/SHA256SUMS.final
mv -n runtime/tmp/SHA256SUMS.final SHA256SUMS
sha256sum -c --quiet SHA256SUMS
cat audit/reports.log
wc -l SHA256SUMS
