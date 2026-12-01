#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source src/runtime.sh
sha256sum -c manifests/{prereg,resource_addendum,cpu_backend_addendum,cpu_parallelism_addendum}.sha256
"$PY115" -B -u src/prefix_parity115.py test
"$PY115" -B -u src/prefix_violation115.py test
"$PY115" -B -u src/report115.py
python3 -B - <<'PY'
import re
from pathlib import Path
docs=[Path("README.md"),*Path("reports").glob("P115_*.md")]
assert len(docs)==12
for p in docs:
    for url in re.findall(r'\]\(([^)]+)\)',p.read_text()):
        f=url.split("#",1)[0]
        if f!="SHA256SUMS": assert (p.parent/f).exists(),(p,f)
print("All 11 requested report links verified")
PY
find README.md src reports manifests data logs \( -path logs/cache -o -path logs/tmp -o -name '__pycache__' -o -name scratch \) -prune \
 -o -type f -print0 | LC_ALL=C sort -z | xargs -0 -r sha256sum > SHA256SUMS.partial
mv SHA256SUMS.partial SHA256SUMS
sha256sum -c --quiet SHA256SUMS
