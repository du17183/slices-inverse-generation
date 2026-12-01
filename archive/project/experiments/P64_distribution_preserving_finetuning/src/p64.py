from pathlib import Path
import hashlib
import json

H=Path(__file__).resolve().parents[1]
E=H.parent
ROOT=E.parent
P63=E/'P63_eml_multiseed_mechanism_attribution'
P62=E/'P62_serialization_marginal_likelihood'
SEEDS=(101,102,103)
BATCH=20
TARGET=-1.
WIDTH=.35
MILESTONES=(0,250,500,1000,1500,2000)
WORKERS=36
TIMEOUT=90.
LIMIT=7200


def seed(*args):
    return int.from_bytes(hashlib.sha256(':'.join(map(str,('P64-DPFT-v1',*args))).encode()).digest()[:8],'big')%(2**63)


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):
            h.update(b)
    return h.hexdigest()


def read(p):
    return json.loads((H/p).read_text())


def write(p,value):
    p=H/p
    p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix(p.suffix+'.tmp')
    with t.open('w') as f:
        json.dump(value,f,ensure_ascii=False,allow_nan=False)
        f.write('\n')
    t.replace(p)


def seal(p,paths):
    with (H/p).open('x') as f:
        for x in sorted(set(Path(q).resolve() for q in paths)):
            f.write(f'{sha(x)}  {x}\n')


def root(panel):
    return H/f'runs/{panel}'
