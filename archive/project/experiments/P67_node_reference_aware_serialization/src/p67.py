"""Paths and atomic evidence output confined to P67."""
from pathlib import Path
import csv
import hashlib
import json
import os
import socket

H=Path(__file__).resolve().parents[1]
E=H.parent
ROOT=E.parent
P43=E/'P43_structured_sequence_research'
P62=E/'P62_serialization_marginal_likelihood'
P65=E/'P65_evaluation_reliability_audit'
P66=E/'P66_tls_multiseed_replication'
COUNTS={'train':1847,'val':238,'test':238}
METHODS=('B0','B1','B2','B3','B4','B5','Random','DegreeSpan','Spectral')
NAMES=dict(zip(METHODS,('原序','BFS','TLS','Degree','RCM','NRLS','随机节点','Degree/Span','谱排序')))
LIMITS=dict(ltol=.2,stol=.3,angle_tol=5,primitive_cell=True,scale=True,attempt_supercell=False)

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as fd:
        for b in iter(lambda:fd.read(2**20),b''):
            h.update(b)
    return h.hexdigest()

def read(path):
    return json.loads((H/path).read_text())

def write(path,data):
    out=H/path
    tmp=out.with_suffix('.pending'+out.suffix)
    with tmp.open('w') as f:
        json.dump(data,f,allow_nan=False,ensure_ascii=False)
        f.write('\n')
    tmp.replace(out)

def rows(path):
    with (H/path).open() as f:
        return list(csv.DictReader(f))

def table(path,data):
    with (H/path).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for d in data for k in d)))
        w.writeheader()
        w.writerows(data)

def seed(*args):
    a=':'.join(map(str,('P67-NRLS-v1',*args)))
    return int(hashlib.sha256(a.encode()).hexdigest()[:16],16)%(2**63)

def cpu():
    assert socket.gethostname().split('.')[0]=='compute-1'
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
