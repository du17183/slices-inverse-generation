#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")/.."
sha256sum -c --quiet configs/engineering.sha256
sha256sum -c --quiet configs/formal.sha256
sha256sum -c --quiet manifests/external_assets_post_run.sha256
python3 -B - <<'PY'
import hashlib
import json
from pathlib import Path
import re

p=Path('.')
contract=(p/'configs/user_protocol.md').read_text().split('核心报告：',1)[1].split('保存全部',1)[0]
expected=re.findall(r'`(P61C_[^ `]+)`',contract)
assert len(set(expected))==29
for filename in expected:
    item=p/'reports'/filename
    assert item.is_file() and item.stat().st_size>0, item
log=(p/'logs/gpu_dev_and_main.log').read_text()
pid=re.findall(r"'stage': 'main', 'pid': (\d+)",log)[-1]
released=(p/'logs/main_release.txt').read_text()
assert not re.search(rf',\s*{pid}\s*,',released)
for file,d in json.loads((p/'manifests/input_lock.json').read_text()).items():
    assert hashlib.sha256(Path(file).read_bytes()).hexdigest()==d,file
print(f'29 requested reports present. Main GPU worker {pid} absent from release snapshot.')
PY
find . \( -name .git -o -name .runtime -o -name __pycache__ -o -name .pytest_cache -o -name scratch \) -prune -o -type f ! -name SHA256SUMS ! -name SHA256SUMS.pending -print0 \
  | LC_ALL=C sort -z | xargs -0 -r sha256sum > SHA256SUMS.pending
mv SHA256SUMS.pending SHA256SUMS
sha256sum -c --quiet SHA256SUMS
wc -l SHA256SUMS
