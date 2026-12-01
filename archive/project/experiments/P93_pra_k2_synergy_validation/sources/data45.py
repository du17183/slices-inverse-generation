"""Frozen supervised split, request plans and causal target coordinates."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from common43 import ROOT, EXP, P27, P26, data, sha, csvrows, splitpath, stream
from io27 import STOI, VOCAB, BOS, EOS, WINDOW, SYSTEMS, dump

HERE=EXP/"P45_advanced_sequence_architecture"
D=HERE/"data"
PLAN=data(HERE/"config/pilot.json")
START=EXP/"P17_cross_attention/runs/eform/42/M1/model.pt"
START_SHA="ec952a4de9e207b4686e3ae16f195243f64dc3b0f88ebe1108aa63aaa8f5230e"
LOCK=data(P27/"data_manifest/data_lock.json")
ROLES=("HEADER","NODE","U","V","PERIOD","EOS")


def seed(*items):
    return int.from_bytes(hashlib.sha256(":".join(map(str,(PLAN["seed"],*items))).encode()).digest()[:8],"big")


def get(split):
    originals={r["Group_ID"]:r for r in csvrows(P27/"data_manifest"/f"{split}.csv")}
    rows=[]
    for item in stream(splitpath(split)):
        orig=originals[item["group"]]
        ids=item["ids"]
        assert ids==[BOS,*[STOI[w] for w in orig["SLICES"].split()],EOS]
        labels=[]
        swap=[]
        for event in item["events"]:
            if event[1]=="EDGE":
                labels.extend((2,3,4))
                if event[2]>0:
                    swap.append(event[2]-1)
            else:
                labels.append(ROLES.index(event[1]))
        assert len(labels)==len(ids)-1
        rows.append(dict(group=item["group"],ids=ids,roles=labels,swap=swap,energy=float(orig["Energy"]),system=orig["Crystal_System"]))
    assert {r["group"] for r in rows}==set(originals)
    return rows


def batch(rows):
    lens=[len(r["ids"])-1 for r in rows]
    n=max(lens)
    ids=torch.tensor([r["ids"][:-1]+[EOS]*(n-l) for r,l in zip(rows,lens,strict=True)],dtype=torch.long)
    labels=torch.tensor([r["ids"][1:]+[-100]*(n-l) for r,l in zip(rows,lens,strict=True)],dtype=torch.long)
    roles=torch.tensor([r["roles"]+[-1]*(n-l) for r,l in zip(rows,lens,strict=True)])
    p=torch.tensor([[r["energy"]] for r in rows],dtype=torch.float32)
    s=torch.eye(7)[[SYSTEMS.index(r["system"]) for r in rows]]
    swap=torch.zeros_like(labels,dtype=torch.bool)
    for i,r in enumerate(rows):
        swap[i,r["swap"]]=True
    return ids,labels,roles,p,s,swap


def aux_targets(y,swap,ea=False):
    y2=torch.full_like(y,-100)
    y3=torch.full_like(y,-100)
    y2[:,:-1]=y[:,1:]
    y3[:,:-2]=y[:,2:]
    if ea:
        flip=swap & y2.ne(-100)&y3.ne(-100)
        return torch.where(flip,y3,y2),torch.where(flip,y2,y3)
    return y2,y3


def schedule(n,max_updates):
    random=np.random.default_rng(seed("train-order"))
    q=[]
    k=PLAN["batch"]*max_updates
    for _ in range((k+n-1)//n):
        q.extend(random.permutation(n).tolist())
    return np.array(q[:k],dtype=np.int32).reshape(max_updates,-1)


def roster():
    choices=[r for r in get("A_val") if abs(r["energy"]-PLAN["target"])<=PLAN["proxy_half_window"]]
    choices=sorted(choices,key=lambda r:seed("roster",r["group"]))[:30]
    assert len(choices)==30
    out=[]
    # 30 independent condition groups, 10 paired draws per group.
    for i,r in enumerate(choices):
        for j in range(10):
            k=len(out)
            out.append(dict(candidate_id=k,request_id=f"P45-{k:03d}",crystal_group=r["group"],repeat=j,
                      batch_id=k//PLAN["gen_batch"],rng=seed("sampling",k//PLAN["gen_batch"])%(2**32),
                      condition={"formation_energy_per_atom":PLAN["target"]},target_system=r["system"]))
    return out
