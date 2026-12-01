"""P66 experiment identities and atomic artefact writing."""
from pathlib import Path
from collections import Counter
import csv
import hashlib
import json
import os
import socket
import time

H=Path(__file__).resolve().parents[1]
E=H.parent
ROOT=E.parent
P62=E/'P62_serialization_marginal_likelihood'
P65=E/'P65_evaluation_reliability_audit'
P64=E/'P64_distribution_preserving_finetuning'
ARMS=('A0','A1','A2','A3')
DECS=('C0','C2')
SEEDS=(201,202,203)
CARDS={'0':'GPU-REDACTED','5':'GPU-REDACTED'}
NAMES={'A0':'原序 MLE','A1':'随机等价视图 MLE','A2':'BFS','A3':'TLS',
     'F':'Frozen','T12':'Frozen T1.08','K2':'P46 K2','W3':'P48 W3'}
MILESTONES=(0,250,500,1000,1500,2000)
BATCH=16
GBATCH=20
TARGET=-1.
WIDTH=.35
MAX_GPU_S=14400
THRESHOLD=dict(ltol=.2,stol=.3,angle_tol=5,primitive_cell=True,scale=True,attempt_supercell=False)


def sid(*a):
    return int.from_bytes(hashlib.sha256(':'.join(map(str,('P66-TLS-v1',*a))).encode()).digest()[:8],'big')%(2**63)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for x in iter(lambda:f.read(2**20),b''): h.update(x)
    return h.hexdigest()


def read(path):
    return json.loads((H/path).read_text())


def write(path,obj):
    p=H/path
    p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix('.pending'+p.suffix)
    with t.open('w') as f:
        json.dump(obj,f,allow_nan=False,ensure_ascii=False)
        f.write('\n')
    t.replace(p)


def rows(path):
    with (H/path).open() as f: return list(csv.DictReader(f))


def table(path,r):
    p=H/path; p.parent.mkdir(parents=True,exist_ok=True)
    if not r: raise ValueError(f'empty table {p}')
    with p.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for x in r for k in x)))
        w.writeheader();w.writerows(r)


def host():
    if socket.gethostname().split('.')[0]!='compute-2':
        raise RuntimeError('P66 numerical jobs require compute-2')


def gate():
    host()
    if (H/'STOP_ALL').exists(): raise RuntimeError('P66 manual stop requested')


def gpu_gate():
    gate()
    card=os.environ['P66_CARD']
    assert CARDS[card]==os.environ.get('CUDA_VISIBLE_DEVICES')
    if time.time()>=float(os.environ['P66_GPU_DEADLINE']):
        raise TimeoutError('P66 GPU lease reached its end')
    return card
