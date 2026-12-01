"""P95 filesystem, identity and CSV utilities."""
from pathlib import Path
from hashlib import sha256
import csv
import json
import os

HOME=Path(__file__).resolve().parents[1]
EXP=HOME.parent
ROOT=EXP.parent
P={n:next(EXP.glob(f"P{n}_*")) for n in (73,74,75,82,92,93,94)}
P["76R"]=next(EXP.glob("P76R_*"))
CORE=ROOT/"repositories/SLICES-v4.0.2/src/slices"
ARMS=("MLE","K2","PRA-MLE","PRA-K2")
SEEDS=(9301,9302,9303)
NA="NOT AVAILABLE"


def read(path):
    return json.loads(Path(path).read_bytes())


def rows(path):
    with Path(path).open(newline="") as f:
        return list(csv.DictReader(f))


def digest(p):
    h=sha256()
    with Path(p).open("rb") as f:
        for chunk in iter(lambda:f.read(1<<22),b""):
            h.update(chunk)
    return h.hexdigest()


def js(x):
    return json.dumps(x,allow_nan=False,sort_keys=True,ensure_ascii=False,separators=(",",":"))


def ident(x):
    return sha256(js(x).encode()).hexdigest()


def dump(p,obj):
    p=Path(p)
    tmp=p.with_suffix(".partial")
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+"\n")
    tmp.replace(p)


def emit(p,data):
    data=list(data)
    assert data,p
    p=Path(p)
    k=list(dict.fromkeys(f for r in data for f in r))
    temp=p.with_suffix(".partial")
    with temp.open("w",newline="") as f:
        w=csv.DictWriter(f,k)
        w.writeheader()
        for r in data:
            w.writerow({key:js(v) if isinstance(v,(dict,list,tuple)) else v for key,v in r.items()})
    temp.replace(p)


def cpu():
    assert os.environ.get("CUDA_VISIBLE_DEVICES")==""


def archive(n):
    return {rel:sha for sha,rel in (s.split("  ",1) for s in (P[n]/"SHA256SUMS").read_text().splitlines())}
