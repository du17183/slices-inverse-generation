from pathlib import Path
import csv
import hashlib
import math

import numpy as np

from common79 import OUT as P79, OLD, P78, P77, sha, read, dump

OUT=Path(__file__).resolve().parents[1]
ROOT=OUT.parents[1]
EXP=OUT.parent
P26=EXP/"P26_dataset_reconstruction"
P27=EXP/"P27_pretrain_transfer"
P65=EXP/"P65_evaluation_reliability_audit"
P76=EXP/"P76R_bsp_evaluation_and_training"
P80=EXP/"P80_lora_k2_low_resource_replication"
MP=ROOT/"repositories/SLICES/data/mp20"
GPU="GPU-REDACTED"
PLAN=read(P79/"configs/execution_lock.json")
SEED=45042
BOOT=4000
BOOT_SEED=811410
SAMPLE=810025
SIZES=(1847,5000,10000,20000)
STEPS=(0,250,500,1000,2000)
TOKEN_CAP=2_000_000
LETTERS="ABCD"


def uid(*keys):
    b="P81-20261127-v1:"+":".join(map(str,keys))
    return int.from_bytes(hashlib.sha256(b.encode()).digest()[:8],"big")


def textsha(value):
    return hashlib.sha256(value.encode()).hexdigest()


def fields(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def save_csv(p,records):
    tmp=p.with_suffix(".partial")
    names=list(dict.fromkeys(k for row in records for k in row))
    with tmp.open("w",newline="") as f:
        w=csv.DictWriter(f,names)
        w.writeheader()
        w.writerows(records)
    tmp.replace(p)


def sizes():
    return tuple(map(int,read(OUT/"manifests/P81_nested_splits.json")["sizes"]))


def arm_size(a):
    return sizes()[LETTERS.index(a[0])]


def arms():
    return tuple(x+y for x in LETTERS[:len(sizes())] for y in ("1","2"))


def data(n):
    rows=read(OUT/"manifests"/f"D{n}_rows.json")
    order=np.load(OUT/"manifests"/f"D{n}_tape.npy",allow_pickle=False)
    snap=read(OUT/"manifests"/f"D{n}_training_lock.json")
    assert len(rows)==n and order.shape==(STEPS[-1],PLAN["batch"])
    assert order.min()>=0 and order.max()<n
    return rows,order,snap


def make_tape(rows,n):
    rng=np.random.default_rng(uid("tape",n))
    samples=STEPS[-1]*PLAN["batch"]
    tape=np.concatenate([rng.permutation(n) for _ in range(math.ceil(samples/n))])[:samples].astype(np.int32)
    target_lengths=np.asarray([len(r["ids"])-1 for r in rows],dtype=int)
    cum=np.cumsum(target_lengths[tape].reshape(-1,PLAN["batch"]).sum(axis=1))
    step=int(np.argmin(abs(cum-TOKEN_CAP)))+1
    dist=TOKEN_CAP-int(cum[step-1])
    edge=step*PLAN["batch"]
    limit=PLAN["batch"]*4
    swaps=[]
    for _ in range(160):
        if dist==0:
            break
        old=tape[edge-limit:edge]
        new=tape[edge:edge+limit]
        changes=target_lengths[new][None,:]-target_lengths[old][:,None]
        closest=np.abs(dist-changes)
        p,r=np.unravel_index(np.argmin(closest),closest.shape)
        if abs(dist)<=closest[p,r]:
            raise ValueError(f"No exact token balance for D{n}, residual {dist}")
        a,b=int(edge-limit+p),int(edge+r)
        diff=int(changes[p,r])
        swaps.append(dict(position_a=a,position_b=b,delta_tokens=diff))
        tape[a],tape[b]=tape[b],tape[a]
        dist-=diff
    assert dist==0 and int(target_lengths[tape[:edge]].sum())==TOKEN_CAP
    return tape.reshape(-1,PLAN["batch"]),dict(step=step,effective_tokens=TOKEN_CAP,swaps=swaps,seed=uid("tape",n))
