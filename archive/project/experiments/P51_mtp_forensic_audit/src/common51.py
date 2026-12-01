"""Read-only provenance tracking and report I/O."""
from hashlib import sha256
from pathlib import Path
import csv
import json
import os

HERE=Path(__file__).resolve().parents[1]
EXP=HERE.parent
ROOT=EXP.parent
P50=EXP/"P50_mtp_future_supervision_research"
P46=EXP/"P46_mtp_k2_replication"
P48=EXP/"P48_mtp_auxiliary_task_optimization"
DATA=HERE/"data"
REPORT=HERE/"reports"
SEEN=set()
assert not os.environ.get("CUDA_VISIBLE_DEVICES"), "P51 CPU only"


def digest(p):
    h=sha256()
    with Path(p).open("rb") as f:
        for s in iter(lambda:f.read(4*1024**2),b""):
            h.update(s)
    return h.hexdigest()


def read(p):
    p=Path(p)
    SEEN.add(p)
    return p.read_text()


def load(p):
    return json.loads(read(p))


def dump(name,value):
    (DATA/name).write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2)+"\n")


def table(path,rows):
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def provenance(tag):
    expected={line.split("  ",1)[1]:line.split()[0] for line in read(P50/"SHA256SUMS").splitlines()}
    # The P50 seal itself and the all-consumed-input ledger have separate entries.
    rows=[]
    for p in sorted(SEEN):
        value=digest(p)
        rel=p.relative_to(ROOT).as_posix() if p.is_relative_to(ROOT) else str(p)
        old=expected.get(p.relative_to(P50).as_posix()) if p.is_relative_to(P50) else None
        if old is not None:
            assert old==value, p
        rows.append(dict(path=rel,sha256=value,p50_manifest_sha=old or "",
                         status="P50_SEAL_MATCH" if old else "HASH_RECORDED"))
    table(DATA/f"inputs_{tag}.csv",rows)


def fmt_ci(ci,scale=1):
    return "["+", ".join(f"{scale*x:+.4f}" for x in ci)+"]" if ci else "NA"
