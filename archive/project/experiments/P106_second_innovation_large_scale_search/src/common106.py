import csv
import hashlib
import json
from pathlib import Path

OUT=Path(__file__).resolve().parents[1]
EXP=OUT.parent
ROOT=EXP.parent
R=OUT/"reports"
M=OUT/"manifests"
D=OUT/"data"

def stage(n):
    matches=sorted(EXP.glob(f"P{n}_*"))
    assert len(matches)==1,matches
    return matches[0]

def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for x in iter(lambda:f.read(1<<20),b""):h.update(x)
    return h.hexdigest()

def read(p):
    return json.loads(p.read_text())

def rows(p):
    with p.open(newline="") as f:return list(csv.DictReader(f))

def dump(p,v):
    p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+"\n")

def emit(p,data):
    data=list(data)
    fields=list(dict.fromkeys(k for r in data for k in r))
    with p.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields,lineterminator="\n")
        w.writeheader()
        for r in data:w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict,tuple)) else v for k,v in r.items()})
