from pathlib import Path
from functools import lru_cache
import csv
import hashlib
import json

H=Path(__file__).resolve().parents[1]
E=H.parent
R=H/"reports"
M=H/"manifests"
D=H/"data"
P={n:next(E.glob(f"P{n}_*")) for n in (30,73,74,75,81,92,93,96,100,101)}
ROOT=E.parent

def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.sha256(f.read()).hexdigest()

def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()

def read(p):
    return json.loads(Path(p).read_bytes())

def rows(p):
    with Path(p).open(newline="") as f:
        return list(csv.DictReader(f))

def write(p,a):
    Path(p).write_text(json.dumps(a,ensure_ascii=False,indent=2,allow_nan=False)+"\n")

def csvout(p,a):
    a=list(a)
    keys=list(dict.fromkeys(k for row in a for k in row))
    with Path(p).open("w",newline="") as f:
        w=csv.DictWriter(f,keys)
        w.writeheader()
        w.writerows({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict,tuple)) else v for k,v in r.items()} for r in a)

@lru_cache(maxsize=None)
def index(n):
    j={}
    for line in (P[n]/"SHA256SUMS").read_text().splitlines():
        key,val=line.split("  ",1)
        j[val.removeprefix("./")]=key
    return j

def auth(n,p):
    p=P[n]/p
    expected=index(n)[str(p.relative_to(P[n]))]
    assert sha(p)==expected,p
    return p

def truth(a):
    if isinstance(a,bool) or a is None:return a
    return {"True":True,"False":False,"":None,"None":None}[a]
