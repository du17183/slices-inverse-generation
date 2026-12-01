import csv
import hashlib
import json
from pathlib import Path

HOME=Path(__file__).resolve().parents[1]
EXP=HOME.parent
ROOT=EXP.parent
M=HOME/"manifests"
D=HOME/"data"
R=HOME/"reports"
P={i:next(EXP.glob(f"P{i}_*")) for i in (17,27,45,79,81,82,92,93,96,97,98,99)}
CFG=json.loads((M/"analysis_config.json").read_text())
ARMS=("MLE","K2","PRA","PRA-K2")
SEEDS=(9301,9302,9303)

def sha(p):
    with Path(p).open("rb") as f:
        digest=hashlib.sha256()
        for chunk in iter(lambda:f.read(4<<20),b""):
            digest.update(chunk)
    return digest.hexdigest()

def uid(text):
    return hashlib.sha256(text.encode()).hexdigest()

def read(path):
    return json.loads(Path(path).read_text())

def dump(path,obj):
    path=Path(path)
    tmp=path.with_name(path.name+".partial")
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+"\n")
    tmp.replace(path)

def rows(path):
    with Path(path).open(newline="") as f:
        return list(csv.DictReader(f))

def csvout(path,rr):
    rr=list(rr)
    path=Path(path)
    temp=path.with_name(path.name+".partial")
    with temp.open("w",newline="") as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for r in rr for k in r)))
        w.writeheader()
        w.writerows(rr)
    temp.replace(path)
