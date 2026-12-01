"""Read-only historical paths and P75 receipts."""
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import socket
import sys

H=Path(__file__).resolve().parents[1]
E=H.parent
ROOT=E.parent
P74=E/"P74_disconnected_graph_reconstruction_audit"
P73=E/"P73_c2_failure_mechanism_audit"
P72=E/"P72_fixed_budget_topology_coverage"
P71=E/"P71_composition_topology_geometry_diagnosis"
P53=E/"P53_periodic_graph_relation_prediction"
CORE=ROOT/"repositories/SLICES-v4.0.2/src/slices/core.py"
NET=CORE.with_name("tobascco_net.py")
sys.path.extend(str(p/"src") for p in (P74,P73,P53))


def host():
    if socket.gethostname().split(".")[0]!="compute-1" or os.environ.get("CUDA_VISIBLE_DEVICES")!="":
        raise RuntimeError("P75 requires compute-1 and empty CUDA visibility")


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,allow_nan=False,separators=(",",":")).encode()).hexdigest()


def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):h.update(b)
    return h.hexdigest()


def read(p):return json.loads(p.read_text())


def write(filename,data):
    p=H/filename
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(".pending")
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    tmp.replace(p)


def csvout(filename,rows):
    with (H/filename).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def stream(path):
    with gzip.open(path,"rt") as f:
        for l in f:yield json.loads(l)


def audit_receipt(id,input,old,new,seconds,new_impl="src/component_reconstructor.py"):
    return dict(id=id,input_sha256=digest(input),old_implementation=sha(CORE),
                new_implementation=sha(H/new_impl),
                old_status=old,new_status=new.get("status"),error=new.get("error"),
                seconds=seconds,output_sha256=digest(new))
