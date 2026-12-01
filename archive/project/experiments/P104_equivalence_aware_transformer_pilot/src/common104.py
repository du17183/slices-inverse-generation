"""Read-only references to frozen experiment assets and P104 scoped writers."""
from pathlib import Path
import csv
import hashlib
import json
import re
from functools import lru_cache

H = Path(__file__).resolve().parents[1]
EXP = H.parent
ROOT = EXP.parent
M, R, D = (H / name for name in ("manifests", "reports", "data"))

def stage(number):
    hits = tuple(EXP.glob(f"P{number}_*"))
    assert len(hits) == 1, hits
    return hits[0]

def canonical(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)

def sha(path):
    with Path(path).open("rb") as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
        return h.hexdigest()

def th(text):
    return hashlib.sha256(text.encode()).hexdigest()

def load(path):
    return json.loads(path.read_text())

def save(path, obj):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)

def rows(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))

def emit(path, vals, fields=None):
    vals = list(vals)
    if fields is None:
        fields = list(dict.fromkeys(k for row in vals for k in row))
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", newline="") as handle:
        w = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for row in vals:
            w.writerow({k: canonical(v) if isinstance(v, (dict, list, tuple)) else v for k, v in row.items()})
    tmp.replace(path)

@lru_cache(maxsize=None)
def index(number):
    return {name.removeprefix("./"): value for value, name in
            (line.split("  ", 1) for line in (stage(number)/"SHA256SUMS").read_text().splitlines())}

def asset(number, rel):
    path = stage(number)/rel
    assert sha(path) == index(number)[rel], path
    return path
