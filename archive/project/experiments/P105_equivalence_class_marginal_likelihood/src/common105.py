"""Read sealed P103/104 data and write only to the P105 tree."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
from functools import lru_cache

H=Path(__file__).resolve().parents[1]
EXP=H.parent
D,R,M=(H/x for x in ("data","reports","manifests"))
SEEDS=(10401,10402,10403)
ARMS=("MLE","REVA")

def stage(n):
    roots=sorted(EXP.glob(f"P{n}_*"))
    if len(roots)!=1: raise ValueError(roots)
    return roots[0]

def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for section in iter(lambda:f.read(1<<20),b""):
            h.update(section)
    return h.hexdigest()

def hash_text(s):
    return hashlib.sha256(s.encode()).hexdigest()

def canonical(x):
    return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False)

def load(path):
    return json.loads(Path(path).read_text())

def rows(path):
    with Path(path).open(newline="") as f:
        return list(csv.DictReader(f))

def data_rows(path):
    with Path(path).open(newline="") as f:
        yield from csv.DictReader(f)

@lru_cache(maxsize=None)
def registry(n):
    result={}
    for line in (stage(n)/"SHA256SUMS").read_text().splitlines():
        a,b=line.split("  ",1)
        result[b.removeprefix("./")]=a
    return result

def asset(n,rel):
    p=stage(n)/rel
    actual=sha(p)
    expected=registry(n)[str(rel)]
    assert actual==expected,(n,rel,expected,actual)
    return p

def save(p,x):
    t=p.with_name(p.name+".partial")
    t.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    t.replace(p)

def emit(p,xs):
    xs=list(xs)
    fields=list(dict.fromkeys(k for x in xs for k in x))
    t=p.with_name(p.name+".partial")
    with t.open("w",newline="") as f:
        w=csv.DictWriter(f,fields,lineterminator="\n")
        w.writeheader()
        for x in xs:
            w.writerow({k:canonical(v) if isinstance(v,(list,dict,tuple)) else v for k,v in x.items()})
    t.replace(p)
