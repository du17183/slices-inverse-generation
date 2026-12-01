import json,csv,hashlib,os
from pathlib import Path
H=Path(__file__).resolve().parents[1]
E=H.parent
P=E.parent
M=H/"manifests"
D=H/"data"
R=H/"reports"
Q=E/"P109_frozen_same_state_prediction"
W=E/"P108_b2_grouped_prefix_drift"
V=E/"P104_equivalence_aware_transformer_pilot"
def read(p):return json.loads(Path(p).read_text())
def digest(x):return hashlib.sha256(x.encode()).hexdigest()
def sha(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for v in iter(lambda:f.read(1<<20),b""):h.update(v)
    return h.hexdigest()
def save(p,v):
    p=Path(p)
    p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix(p.suffix+".tmp")
    t.write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False)+"\n")
    os.replace(t,p)
def rows(p):
    with Path(p).open(newline="") as f:return list(csv.DictReader(f))
def emit(p,v):
    v=list(v)
    if not v:raise ValueError(str(p))
    with Path(p).open("w",newline="") as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for x in v for k in x)))
        w.writeheader()
        for x in v:w.writerow({k:json.dumps(y,ensure_ascii=False) if isinstance(y,(list,dict,tuple)) else y for k,y in x.items()})
def protocol():
    x,y=(M/"protocol.sha256").read_text().strip().split("  ",1)
    assert sha(H/y)==x
    return x
