"""P71 local receipts, fixed inputs and immutable job locks."""
from pathlib import Path
import csv
import hashlib
import json
import os
import socket

H=Path(__file__).resolve().parents[1]
E=H.parent
ROOT=E.parent
P70=E/'P70_structural_diversity_root_cause'
P30=E/'P30_constrained_curriculum'
P69=E/'P69_constraint_aware_diverse_decoding'
P26=E/'P26_dataset_reconstruction'
CAP=14400
WINDOW=415
CARDS={'0':'GPU-REDACTED','1':'GPU-REDACTED',
       '2':'GPU-REDACTED','3':'GPU-REDACTED'}
ARMS=('C0','C2')
MATCH=dict(ltol=.2,stol=.3,angle_tol=5,primitive_cell=True,scale=True,attempt_supercell=False)

def host():
    if socket.gethostname().split('.')[0]!='compute-1':
        raise RuntimeError('Only compute-1 is authorized')

def stop():
    host()
    if (H/'STOP').exists():raise RuntimeError('P71 user stop marker')

def read(p):return json.loads((H/p).read_text())
def sha(p):
    h=hashlib.sha256()
    with (H/p).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):
            h.update(block)
    return h.hexdigest()

def write(p,val):
    f=H/p
    f.parent.mkdir(exist_ok=True,parents=True)
    t=f.with_suffix(f'.{os.getpid()}.pending')
    with t.open('w') as q:
        json.dump(val,q,allow_nan=False,ensure_ascii=False)
        q.write('\n')
    t.replace(f)

def rows(p):
    with (H/p).open() as f:return list(csv.DictReader(f))

def table(p,data):
    data=list(data)
    f=H/p
    fields=list(dict.fromkeys(k for row in data for k in row))
    with f.open('w') as q:
        w=csv.DictWriter(q,fieldnames=fields)
        w.writeheader()
        w.writerows(data)

def identity(p):
    p=(H/p).resolve()
    return dict(path=str(p),sha256=sha(p),bytes=p.stat().st_size)
