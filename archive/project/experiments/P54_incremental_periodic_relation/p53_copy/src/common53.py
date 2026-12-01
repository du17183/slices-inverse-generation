import csv
import gzip
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parents[1]
EXP=HERE.parents[1]
ROOT=EXP.parent
DATA=HERE/"data"
REPORT=HERE/"reports"

def experiment(n):
    return next(EXP.glob(f"P{n}_*"))

def load(p):
    return json.loads(p.read_text())

def dump(p,obj):
    p.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2)+"\n")

def digest(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(2**20),b""):
            h.update(b)
    return h.hexdigest()

def textsha(s):
    return hashlib.sha256(s.encode()).hexdigest()

def csvrows(p):
    with p.open() as f:
        return list(csv.DictReader(f))

def table(p,rows,keys=None):
    with p.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=keys or list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def readlines(p):
    op=gzip.open if p.suffix==".gz" else open
    with op(p,"rt") as f:
        for line in f:
            yield json.loads(line)

def writer(p):
    return gzip.open(p,"wt",compresslevel=3)
