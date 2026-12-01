import csv
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parents[1]
EXP=HERE.parent
PROJECT=EXP.parent
M=HERE/"manifests"
R=HERE/"reports"
D=HERE/"data"
L=HERE/"logs"

def stage(n):
    (p,)=sorted(EXP.glob(f"P{n}_*"))
    return p

def read(p):
    return json.loads(Path(p).read_text())

def rows(p):
    with Path(p).open(newline="") as h:return list(csv.DictReader(h))

def stable(x):
    return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False)

def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()

def sha(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for block in iter(lambda:f.read(1<<21),b""):h.update(block)
    return h.hexdigest()

def save(p,value):
    Path(p).write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+"\n")

def emit(p,data,fields=None):
    data=list(data)
    fields=fields or list(dict.fromkeys(k for r in data for k in r))
    with Path(p).open("w",newline="") as h:
        w=csv.DictWriter(h,fields,lineterminator="\n")
        w.writeheader()
        for r in data:w.writerow({k:stable(v) if isinstance(v,(dict,list,tuple)) else v for k,v in r.items()})

def sealed(stage_num,relative):
    q=stage(stage_num)
    hashpath=q/"SHA256SUMS"
    hashes={p.removeprefix("./"):h for h,p in (l.split("  ",1) for l in hashpath.read_text().splitlines())}
    p=q/relative
    v=sha(p)
    if hashes[relative]!=v:raise ValueError(f"Frozen SHA mismatch: {p}")
    return p,v

