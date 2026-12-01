from pathlib import Path
import csv
import hashlib
import json
import os

HERE=Path(__file__).resolve().parents[1]
EXP=HERE.parent
P104=EXP/"P104_equivalence_aware_transformer_pilot"
P108=EXP/"P108_b2_grouped_prefix_drift"
P107=EXP/"P107_c2_aware_active_row_scheduling"
P38=EXP/"P38_token_level_diversity_attribution"
M=HERE/"manifests"
D=HERE/"data"
B=HERE/"b2"
R=HERE/"reports"
L=HERE/"logs"

def read(path):
    return json.loads(Path(path).read_text())

def save(path,value):
    path=Path(path)
    tmp=path.with_suffix(path.suffix+".tmp")
    with tmp.open("w") as f:
        json.dump(value,f,ensure_ascii=False,allow_nan=False,indent=2)
        f.write("\n")
    os.replace(tmp,path)

def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()

def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(1<<20),b""):h.update(block)
    return h.hexdigest()

def rows(path):
    with Path(path).open(newline="") as f:return list(csv.DictReader(f))

def emit(path,items):
    items=list(items)
    if not items:raise ValueError("Empty CSV: "+str(path))
    with Path(path).open("w",newline="") as f:
        fields=list(dict.fromkeys(k for x in items for k in x))
        w=csv.DictWriter(f,fields,lineterminator="\n")
        w.writeheader()
        for x in items:w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict,tuple)) else v for k,v in x.items()})

def check_protocol():
    h,p=(M/"protocol.sha256").read_text().strip().split("  ",1)
    if sha(HERE/p)!=h:raise ValueError("Preregistered protocol changed")
    return h
