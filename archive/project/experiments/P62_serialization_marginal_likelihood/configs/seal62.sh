#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
export CUDA_VISIBLE_DEVICES=
sha256sum -c --quiet configs/frozen.sha256
sha256sum -c --quiet configs/generation.sha256
python -B src/audit_evidence62.py
sha256sum -c --quiet manifests/external_inputs.sha256
python -B src/report_results62.py
python -B - <<'PY'
import re
from pathlib import Path
protocol=Path('configs/user_protocol.md').read_text().split('核心报告：',1)[1].split('保存全部',1)[0]
names=re.findall(r'`(P62[^ `]+)`',protocol)
assert len(set(names))==27
assert all((Path('reports')/x).stat().st_size for x in names)
for part in ('README.md',*('reports/'+x for x in names if x.endswith('.md'))):
    p=Path(part)
    for dest in re.findall(r'\]\(([^)]+)\)',p.read_text()):
        name=dest.rsplit(':',1)[0] if dest.rsplit(':',1)[-1].isdigit() else dest
        if '://' not in name and not name.startswith('#') and name!='SHA256SUMS':
            assert (p.parent/name).exists(),(str(p),name)
print('27 required reports and local links PASS')
PY
python -B src/hash_tree62.py
