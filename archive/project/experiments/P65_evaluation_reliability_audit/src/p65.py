from pathlib import Path
import csv
import json
import hashlib

H=Path(__file__).resolve().parents[1]
E=H.parent
ROOT=E.parent
P64=E/'P64_distribution_preserving_finetuning'
P63=E/'P63_eml_multiseed_mechanism_attribution'
P62=E/'P62_serialization_marginal_likelihood'
P60=E/'P60_structure_aware_discrete_diffusion'
P42=E/'P42_composition_residual_identifiability'
P28=E/'P28_fudge_mbr'
P27=E/'P27_pretrain_transfer'
P26=E/'P26_dataset_reconstruction'
CA=P26/'reports/P26_dataset_A_manifest.csv'
CB=P26/'reports/P26_dataset_B_manifest.csv'
EXTERNAL=ROOT/'repositories/SLICES/data/mp20'
SEEDS=(101,102,103)
ARMS=tuple(f'A{i}' for i in range(6))
DECS=('C0','C2')
WINDOW=.35
TARGET=-1.
THRESHOLD=dict(ltol=.2,stol=.3,angle_tol=5,primitive_cell=True,scale=True,attempt_supercell=False)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):
            h.update(b)
    return h.hexdigest()


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def seed(*a):
    return int(digest(':'.join(map(str,('P65',*a))))[:16],16)%(2**63)


def read(path):
    return json.loads((H/path).read_text())


def write(path,v):
    p=H/path
    t=p.with_suffix(p.suffix+'.tmp')
    p.parent.mkdir(parents=True,exist_ok=True)
    with t.open('w') as f:
        json.dump(v,f,ensure_ascii=False,allow_nan=False)
        f.write('\n')
    t.replace(p)


def rows(path):
    with (H/path).open() as f:
        return list(csv.DictReader(f))


def table(path,data):
    p=H/path
    p.parent.mkdir(parents=True,exist_ok=True)
    if not data:
        raise ValueError(f'No rows {p}')
    with p.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for a in data for k in a)))
        w.writeheader()
        w.writerows(data)


def cpu():
    import os
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
