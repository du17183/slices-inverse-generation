import csv
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
EXP = HERE.parent
PROJECT = EXP.parent
REPORT = HERE / "reports"
MANIFEST = HERE / "manifests"
LOG = HERE / "logs"

def stage(n):
    (p,) = sorted(EXP.glob(f"P{n}_*"))
    return p

def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()

def sha(path):
    with Path(path).open("rb") as file:
        return file_sha(file)

def file_sha(file):
    h = hashlib.sha256()
    for chunk in iter(lambda: file.read(1 << 20), b""):
        h.update(chunk)
    return h.hexdigest()

def read(path):
    return json.loads(Path(path).read_text())

def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    tmp.replace(path)

def emit(path, rows):
    records = list(rows)
    if not records:
        raise ValueError(path)
    cols = list(dict.fromkeys(k for r in records for k in r))
    with Path(path).open("w", newline="") as file:
        w = csv.DictWriter(file, cols, lineterminator="\n")
        w.writeheader()
        for r in records:
            w.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict, tuple)) else v
                        for k, v in r.items()})

