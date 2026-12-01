import csv,json,hashlib,os
from pathlib import Path
H=Path(__file__).resolve().parents[1]; E=H.parent; P=E.parent
M=H/"manifests"; D=H/"data"; R=H/"reports"; L=H/"logs"
Q=E/"P110_paired_free_completion"; W=E/"P108_b2_grouped_prefix_drift"; V=E/"P104_equivalence_aware_transformer_pilot"
def read(p):return json.loads(Path(p).read_text())
def text_sha(x):return hashlib.sha256(x.encode()).hexdigest()
def key(*v):return text_sha("P111|"+"|".join(map(str,v)))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for z in iter(lambda:f.read(1<<20),b""):h.update(z)
    return h.hexdigest()
def save(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+".tmp")
    tmp.write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False)+"\n");os.replace(tmp,p)
def rows(p):
    with Path(p).open(newline="") as f:return list(csv.DictReader(f))
def emit(p,lines):
    lines=list(lines)
    if not lines:raise ValueError(p)
    fields=list(dict.fromkeys(k for r in lines for k in r))
    with Path(p).open("w",newline="") as f:
        w=csv.DictWriter(f,fields,lineterminator="\n")
        w.writeheader()
        for r in lines:w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict,tuple)) else v for k,v in r.items()})
def protocol():
    z={}
    for l in (M/"prereg.sha256").read_text().splitlines():
        h,fp=l.split("  ",1)
        assert sha(H/fp)==h
        z[fp]=h
    return z
