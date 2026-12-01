"""P52 paths, atomic evidence and frozen input identities."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
EXP = HERE.parent
ROOT = EXP.parent
P50 = EXP / "P50_mtp_future_supervision_research"
P51 = EXP / "P51_mtp_forensic_audit"
P46 = EXP / "P46_mtp_k2_replication"
P48 = EXP / "P48_mtp_auxiliary_task_optimization"
DATA = HERE / "data"
REPORT = HERE / "reports"
RUNS = HERE / "runs"

def load(path):
    return json.loads(path.read_text())

def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    tmp.replace(path)

def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(2**22), b""):
            h.update(chunk)
    return h.hexdigest()

def derived(*parts):
    salt = DESIGN["request_salt"]
    return int.from_bytes(hashlib.sha256(":".join(map(str,(salt,*parts))).encode()).digest()[:8], "big")

DESIGN = load(HERE / "config/design.json")
PLAN = load(P50 / "config/plan.json")
