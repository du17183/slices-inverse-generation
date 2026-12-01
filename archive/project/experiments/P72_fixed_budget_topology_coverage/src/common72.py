"""Shared CPU paths and deterministic IO for P72."""
from pathlib import Path
import csv
import hashlib
import json
import os
import socket

H=Path(__file__).resolve().parents[1]
E=H.parent
ROOT=E.parent
P71=E/'P71_composition_topology_geometry_diagnosis'
P70=E/'P70_structural_diversity_root_cause'
P69=E/'P69_constraint_aware_diverse_decoding'
P65=E/'P65_evaluation_reliability_audit'
P10=ROOT.parent/'experiments/20261121_compute-1_mattergpt_p10/src/voltage_graph.py'
ARMS=('C0','C2')
SEED=72720001
N=2000
BUDGETS=(100,200,300,400,492)

def cpu():
    assert socket.gethostname().split('.')[0]=='compute-1'
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''

def read(p):
    return json.loads((H/p).read_text())

def write(p,x):
    f=H/p
    f.parent.mkdir(exist_ok=True,parents=True)
    t=f.with_suffix(f'.{os.getpid()}.pending')
    with t.open('w') as q:
        json.dump(x,q,allow_nan=False,ensure_ascii=False,separators=(',',':'))
        q.write('\n')
    t.replace(f)

def rows(p):
    with (H/p).open() as f:return list(csv.DictReader(f))

def table(p,data):
    data=list(data)
    assert data,p
    fields=list(dict.fromkeys(k for r in data for k in r))
    with (H/p).open('w') as f:
        w=csv.DictWriter(f,fieldnames=fields)
        w.writeheader()
        w.writerows(data)

def sha(p):
    h=hashlib.sha256()
    with (H/p).open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()

def identity(p):
    p=(H/p).resolve()
    return dict(path=str(p),sha256=sha(p),bytes=p.stat().st_size)

def groupkey(q):
    return (q['task'],json.dumps(q['condition'],sort_keys=True,separators=(',',':')),q['system'])

def rng_for(*args):
    import numpy as np
    msg=json.dumps((SEED,*args),separators=(',',':')).encode()
    return np.random.default_rng(int(hashlib.sha256(msg).hexdigest()[:16],16))
