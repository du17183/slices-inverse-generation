"""Read-only source paths and atomic P55 artifacts."""
import csv
import gzip
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parents[1]
ROOT=HERE.parents[1]
EXP=HERE.parent
P46=EXP/"P46_mtp_k2_replication"
DATA=HERE/"data"
SEEDS=(42,43,44)
ARMS=("M1","M3")
DECODERS=("C0","C2")
ROLES=("HEADER","NODE","U","V","PERIOD","EOS","UNKNOWN")
PHASES=("header","atoms","edge","second","image","unknown","ended")
RULES=("lexical","node_reference","endpoint","periodic_label","coverage","closure_budget","eos")

def load(p):
    return json.loads(p.read_text())

def dump(p,value):
    stage=p.with_name(p.name+".partial")
    stage.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2)+"\n")
    stage.replace(p)

def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda:f.read(2**22),b""): h.update(block)
    return h.hexdigest()

def cell(seed,arm):
    return P46/"runs"/f"seed_{seed}"/arm

def iterrows(path):
    with gzip.open(path,"rt") as f:
        for row in f:
            yield json.loads(row)

def write_rows(path,rows):
    stage=path.with_name(path.name+".partial")
    with gzip.open(stage,"wt",compresslevel=2) as f:
        for row in rows:
            f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+"\n")
    stage.replace(path)

def table(path,rows):
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
