from pathlib import Path
from functools import lru_cache
import csv
import hashlib
import json
import gzip

H=Path(__file__).resolve().parents[1]
EXP=H.parent
PROJ=EXP.parent
M=H/"manifests"
R=H/"reports"
D=H/"data"
P={i:next(EXP.glob(f"P{i}_*")) for i in (20,26,27,29,30,32,37,53,62,63,65,66,67,73,75,81,82,83,85,86,93,96,100,101,102)}
P10=PROJ.parent/"experiments/20261121_compute-1_mattergpt_p10"

def sha(path):
    with Path(path).open("rb") as f:
        h=hashlib.sha256()
        for chunk in iter(lambda:f.read(1<<20),b""):h.update(chunk)
    return h.hexdigest()

def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()

def stable(x):
    return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False)

def read(p):
    return json.loads(Path(p).read_bytes())

def write(p,a):
    Path(p).write_text(json.dumps(a,ensure_ascii=False,indent=2,allow_nan=False)+"\n")

def stream(p):
    opener=gzip.open if p.suffix==".gz" else open
    with opener(p,"rt") as f:
        for l in f:yield json.loads(l)

def rows(p):
    with Path(p).open(newline="") as f:
        return list(csv.DictReader(f))

def csvout(p,a):
    a=list(a)
    keys=list(dict.fromkeys(k for r in a for k in r))
    with Path(p).open("w",newline="") as f:
        w=csv.DictWriter(f,keys)
        w.writeheader()
        w.writerows({k:stable(v) if isinstance(v,(list,dict,tuple)) else v for k,v in r.items()} for r in a)

@lru_cache(maxsize=None)
def index(root):
    return {k.removeprefix("./"):sha for sha,k in (s.split("  ",1) for s in (root/"SHA256SUMS").read_text().splitlines())}

def auth(i,rel):
    base=P[i]
    f=base/rel
    assert sha(f)==index(base)[str(f.relative_to(base))],f
    return f

def truth(x):
    if isinstance(x,bool):return x
    return {"True":True,"False":False,"":None,None:None}[x]
