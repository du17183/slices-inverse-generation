"""Paths and identity checks for the P85 benchmark pipeline."""
import hashlib
import json
from pathlib import Path
from functools import cache

OUT = Path(__file__).resolve().parents[1]
EXP = OUT.parent
P82 = EXP / "P82_large_scale_conditional_control_replication"
SEED = 8501
METHODS = ("MLE","K2","ResFormer","Canon","DenseFormer","GatedAttention")
PHASES = ("dev","test","matched","c0","diag")
BOOT, BOOT_SEED = 4000, 850041

def read(p):
    return json.loads(p.read_text())

def dump(p, data):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".partial")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(p)

def sha(p):
    digest = hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()

def uid(*keys):
    message = ":".join(("P85-20261128-v1", *map(str, keys)))
    return int.from_bytes(hashlib.sha256(message.encode()).digest()[:8], "big")

AUTH = read(OUT / "configs/authorization.json")

@cache
def manifest(phase):
    path = OUT / phase / "configs/cases.json"
    assert sha(path) == read(path.with_name("execution_lock.json"))["cases_sha256"]
    return read(path)

@cache
def roster(phase):
    p = OUT / "manifests" / f"{phase}_requests.json"
    lock = read(OUT / phase / "configs/execution_lock.json")
    assert sha(p) == lock["roster_sha256"]
    q = read(p)
    assert len(q) == lock["requests_per_case"]
    return q


