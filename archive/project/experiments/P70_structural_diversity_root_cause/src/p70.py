"""Read-only audit paths and deterministic I/O."""
from pathlib import Path
from collections import Counter,defaultdict
import csv
import hashlib
import json
import os
import socket
import time

H=Path(__file__).resolve().parents[1]
E=H.parent
ROOT=E.parent
P16=E/'P16_constraint_validation'
P26=E/'P26_dataset_reconstruction'
P30=E/'P30_constrained_curriculum'
A=E/'P30_constrained_decoding'
P65=E/'P65_evaluation_reliability_audit'
P66=E/'P66_tls_multiseed_replication'
P68=E/'P68_conditional_transformer_vae'
P69=E/'P69_constraint_aware_diverse_decoding'
P10=ROOT.parent/'experiments/20261121_compute-1_mattergpt_p10/src/voltage_graph.py'
B=2000
MATCH=dict(ltol=.2,stol=.3,angle_tol=5,primitive_cell=True,scale=True,attempt_supercell=False)
PHYS = ['syntax_valid','parse_ok','native_graph_ok','full_reconstruction','reasonable']

def sid(*args):
    return int(hashlib.sha256(repr(('P70-audit-v1',args)).encode()).hexdigest()[:16],16)

def cpu():
    assert socket.gethostname().split('.')[0]=='compute-1'
    assert os.environ['CUDA_VISIBLE_DEVICES']==''

def read(p):
    return json.loads((H/p).read_text())

def write(p,y):
    dest=H/p
    dest.parent.mkdir(exist_ok=True,parents=True)
    tmp=dest.with_suffix('.pending')
    with tmp.open('w') as f:
        json.dump(y,f,allow_nan=False,ensure_ascii=False);f.write('\n')
    tmp.replace(dest)

def sha(p):
    h=hashlib.sha256()
    with (H/p).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''): h.update(block)
    return h.hexdigest()

def rows(p):
    with (H/p).open() as f:return list(csv.DictReader(f))

def table(p,data):
    if not data:return
    with (H/p).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in data for k in row)))
        w.writeheader();w.writerows(data)
