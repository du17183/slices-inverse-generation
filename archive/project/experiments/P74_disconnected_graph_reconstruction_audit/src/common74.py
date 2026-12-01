"""CPU paths, frozen parser imports and atomic P74 evidence IO."""
import csv
import gzip
import hashlib
import json
import os
import socket
from pathlib import Path
import sys

H=Path(__file__).resolve().parents[1]
E=H.parent
ROOT=E.parent
P73=E/"P73_c2_failure_mechanism_audit"
P72=E/"P72_fixed_budget_topology_coverage"
P71=E/"P71_composition_topology_geometry_diagnosis"
P53=E/"P53_periodic_graph_relation_prediction"
CORE=ROOT/"repositories/SLICES-v4.0.2/src/slices/core.py"
NET=CORE.with_name("tobascco_net.py")
sys.path.extend([str(P53/"src"),str(P73/"src")])
NA="NOT AVAILABLE"


def host():
    assert socket.gethostname().split(".")[0]=="compute-1"
    assert os.environ.get("CUDA_VISIBLE_DEVICES")==""


def read(path):
    return json.loads(path.read_text())


def write(path,value):
    f=H/path
    f.parent.mkdir(parents=True,exist_ok=True)
    temp=f.with_suffix(".pending")
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    temp.replace(f)


def csvout(path,rows):
    f=H/path
    f.parent.mkdir(parents=True,exist_ok=True)
    temp=f.with_suffix(".pending")
    with temp.open("w",newline="") as fd:
        wr=csv.DictWriter(fd,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        wr.writeheader()
        wr.writerows(rows)
    temp.replace(f)


def stream(path):
    with gzip.open(path,"rt") as f:
        for line in f:yield json.loads(line)


def sha(p):
    d=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):d.update(b)
    return d.hexdigest()


def ident(p):
    return dict(path=str(p),sha256=sha(p),bytes=p.stat().st_size)
