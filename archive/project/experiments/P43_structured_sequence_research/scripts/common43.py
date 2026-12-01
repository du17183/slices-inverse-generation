"""Run-local paths, hashing, and streaming artifact I/O."""
from collections import Counter
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parents[1]
ROOT=HERE.parents[1]
EXP=ROOT/"experiments"
P26=EXP/"P26_dataset_reconstruction"
P27=EXP/"P27_pretrain_transfer"
P40=EXP/"P40_condition_hierarchical_generation"
M=HERE/"manifests"
PROC=HERE/"processed"
SEED=43017
TYPES=("HEADER","NODE","EDGE","EOS")


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for p in iter(lambda:f.read(1<<20),b""): h.update(p)
    return h.hexdigest()


def data(path):
    return json.loads(Path(path).read_text())


def write(path, v):
    Path(path).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+"\n")


def csvrows(path):
    with Path(path).open(newline="") as handle:return list(csv.DictReader(handle))


def tab(path,rows,fields=None):
    names=fields or list(dict.fromkeys(k for x in rows for k in x))
    with Path(path).open("w",newline="") as h:
        out=csv.DictWriter(h,fieldnames=names)
        out.writeheader()
        out.writerows(rows)


def stream(path):
    with gzip.open(path,"rt",encoding="utf-8") as f:
        for r in f:yield json.loads(r)


def emit(f,r):
    f.write(json.dumps(r,separators=(",",":"),ensure_ascii=False,allow_nan=False)+"\n")


def seed(name,*xs):
    return int.from_bytes(hashlib.sha256(":".join((str(SEED),name,*map(str,xs))).encode()).digest()[:8],"big")


def splitpath(split):
    return PROC/"event_sequences"/f"{split}.jsonl.gz"


def source_path(name):
    return P27/"data_manifest"/(name+".csv")


def interval(x):
    return np.quantile(x,[.025,.975]).tolist() if len(x) else None


def grouped_sample(vals,n=4000):
    vals=np.asarray(vals,float)
    good=np.isfinite(vals)
    if not good.any():return dict(n=0,value=None,ci=None)
    x=vals[good]
    ix=np.random.default_rng(SEED).integers(len(x),size=(n,len(x)))
    return dict(n=len(x),value=float(x.mean()),ci=interval(x[ix].mean(1)))
