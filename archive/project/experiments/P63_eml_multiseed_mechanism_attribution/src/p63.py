"""Research-folder-local artifact identities and stage I/O."""
import hashlib
import json
from pathlib import Path

H=Path(__file__).resolve().parents[1]
E=H.parent
ROOT=E.parent
P62=E/'P62_serialization_marginal_likelihood'
ARMS=('A0','A1','A2','A3','A4','A5','A6')
TRAIN_SEEDS=(101,102,103)
MILESTONES=(0,250,500,1000,1500,2000)
TARGET=-1.0
BATCH=16
GEN_BATCH=20
TIMEOUT=90.
CPU_WORKERS=36


def seed(*x):
    return int.from_bytes(hashlib.sha256(':'.join(map(str,('P63-v1',*x))).encode()).digest()[:8],'big')%(2**63)


def sha(p):
    with Path(p).open('rb') as fp:
        return hashlib.file_digest(fp,'sha256').hexdigest() if hasattr(hashlib,'file_digest') else manual_sha(fp)


def manual_sha(fp):
    h=hashlib.sha256()
    for z in iter(lambda:fp.read(1024*1024),b''):
        h.update(z)
    return h.hexdigest()


def read(p):
    return json.loads((H/p).read_text())


def write(p,v):
    p=H/p
    p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix(p.suffix+'.tmp')
    with t.open('w') as fp:
        json.dump(v,fp,ensure_ascii=False,allow_nan=False)
        fp.write('\n')
    t.replace(p)


def root(s):
    return H/f'runs/{s}'


def ckpt(s,a,step):
    return H/f'checkpoints/{s}/{a}/step_{step:04d}'
