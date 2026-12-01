"""Immutable dataset, RNG, checkpoint, and request contracts for P82."""
from functools import cache
from pathlib import Path
import hashlib
import math
import re

import numpy as np
from common81 import P79,P80,PLAN,STEPS,TOKEN_CAP,fields,save_csv,sha,read,dump

OUT=Path(__file__).resolve().parents[1]
EXP=OUT.parent
P81=EXP/"P81_supervised_data_scaling"
SEEDS=(821,822,823)
MODES=("A2","A3","A4")
SIZES={"A2":1847,"A3":20000,"A4":20000}
BOOT=4000
BOOT_SEED=820041
NLL_SEED=823391
BATCH=32
CLOCK=60.
TOL=.05
AUTH=read(OUT/"configs/authorization.json")
MATCHED_N=100
DEV_N=100
TEST_N=500
MULTI_N=160
TARGETS=(-2.,-1.5,-1.,-.5)
SWAP={-2.:-1.,-1.5:-.5,-1.:-2.,-.5:-1.5}
ANCHORS=tuple(s for s in TARGETS if s!=-1.)
PHASES=("dev","test","matched",*(f"energy{i}" for i in range(len(ANCHORS))))


def uid(*keys):
    tag="P82-20261127-v1:"+":".join(map(str,keys))
    return int.from_bytes(hashlib.sha256(tag.encode()).digest()[:8],"big")


def arms():
    return tuple(f"{m}-{seed}" for seed in SEEDS for m in MODES)


def seed_of(a):
    b=re.fullmatch(r"(A[234])-(82[123])",a)
    assert b,a
    return int(b[2])


def arm_size(a):
    return SIZES[a[:2]]


@cache
def rows(n):
    assert n in SIZES.values()
    p=P81/"manifests"/f"D{n}_rows.json"
    q=read(p)
    assert len(q)==n and len({r["group"] for r in q})==n
    return q


@cache
def tape(n,seed):
    if seed==0:
        stem=P81/"manifests"/f"D{n}"
    else:
        stem=OUT/"manifests"/f"D{n}_seed{seed}"
    p=stem.parent/(stem.name+"_tape.npy")
    c=read(stem.parent/(stem.name+"_training_lock.json"))
    t=np.load(p,allow_pickle=False)
    assert t.shape==(STEPS[-1],BATCH) and 0<=t.min()<=t.max()<n and sha(p)==c["tape_sha256"]
    assert sha(P81/"manifests"/f"D{n}_rows.json")==c["rows_sha256"]
    return t,c


def balance(n,seed):
    values=np.asarray([len(r["ids"])-1 for r in rows(n)],dtype=int)
    rng=np.random.default_rng(uid("tape",n,seed))
    samples=STEPS[-1]*BATCH
    order=np.concatenate([rng.permutation(n) for _ in range(math.ceil(samples/n))])[:samples].astype(np.int32)
    cumulative=np.cumsum(values[order].reshape(-1,BATCH).sum(1))
    step=int(np.argmin(abs(cumulative-TOKEN_CAP)))+1
    edge=step*BATCH
    delta=TOKEN_CAP-int(cumulative[step-1])
    width=4*BATCH
    swaps=[]
    for _ in range(160):
        if delta==0:
            break
        z=values[order[edge:edge+width]][None,:]-values[order[edge-width:edge]][:,None]
        a,b=np.unravel_index(np.argmin(abs(delta-z)),z.shape)
        change=int(z[a,b])
        if abs(delta-change)>=abs(delta):
            raise ValueError((n,seed,delta))
        x,y=int(edge-width+a),int(edge+b)
        order[x],order[y]=order[y],order[x]
        swaps.append((x,y,change))
        delta-=change
    assert delta==0 and int(values[order[:edge]].sum())==TOKEN_CAP
    p=OUT/"manifests"/f"D{n}_seed{seed}_tape.npy"
    np.save(p,order.reshape(-1,BATCH),allow_pickle=False)
    dump(p.with_name(p.name.replace("_tape.npy","_training_lock.json")),dict(step=step,tokens=TOKEN_CAP,
         draws=BATCH*step,seed=seed,schedule_rng=uid("tape",n,seed),swaps=swaps,tape_sha256=sha(p),
         rows_sha256=sha(P81/"manifests"/f"D{n}_rows.json")))


def seal(dest,paths):
    t=dest.with_suffix(".partial")
    t.write_text("".join(f"{sha(p)}  {p.relative_to(OUT)}\n" for p in paths))
    t.replace(dest)


def verify(dest):
    for line in dest.read_text().splitlines():
        hd,f=line.split("  ",1)
        assert sha(OUT/f)==hd,f
