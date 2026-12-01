"""Immutable P43 packing and matched three-arm batches."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from common43 import ROOT, EXP, P26, P27, data, sha, csvrows, stream, splitpath
from denoise_probe43 import chunks
from compat43 import pack
from io27 import BOS, EOS, STOI, VOCAB, WINDOW, SYSTEMS, dump
from model27 import batch_pack

HERE=EXP/"P44_grammar_aware_event_denoising"
PLAN=data(HERE/"config/pilot.json")
D=HERE/"data"
LOCK=data(P27/"data_manifest/data_lock.json")
INIT_LOCK=data(P27/"data_manifest/initialization_lock.json")
INIT=P27/INIT_LOCK["pristine_checkpoint"]
P43=EXP/"P43_structured_sequence_research"
ARMS=tuple(PLAN["arms"])
TASKS=("M0","M1","M2")
MODE={"M1":"D2","M2":"D3"}
SEED=PLAN["train_seed"]


def derived(*parts):
    return int.from_bytes(sha256(":".join(map(str,(SEED,*parts))).encode()).digest()[:8],"big")


@dataclass
class External:
    group: str
    ids: list
    arms: dict
    full_edges: list

    @property
    def k(self):
        return self.arms["M1"]["target_count"]


def external(split):
    for e,cor in chunks(split):
        assert e["group"]==cor["group"]
        found={v["method"]:v for v in cor["arms"]}
        yield External(e["group"],e["ids"],{m:found[a] for m,a in MODE.items()},
                       [[q[2],q[3]] for q in e["events"] if q[1]=="EDGE"])


def view(row,arm,epoch=0,full=False):
    if arm=="M0":
        x=row.ids[:-1]
        labels=row.ids[1:].copy()
        if not full:
            rng=np.random.default_rng(derived("mle-label",row.group,epoch))
            selected=set(rng.choice(len(labels),size=row.k,replace=False).tolist())
            labels=[v if i in selected else -100 for i,v in enumerate(labels)]
        edges=[[lo-1,hi-1] for lo,hi in row.full_edges] if full else []
        return x,labels,edges
    tr=row.arms[arm]
    x,y,positions,_,cutoff=pack(row.ids,tr["positions"],WINDOW)
    offset={p:i for i,p in enumerate(positions) if p>=0}
    edges=[[offset[lo],offset[hi-1]+1] for lo,hi in tr["edge_spans"]]
    assert x[cutoff-1]==EOS
    return x,y,edges


def batch(rows,arm,epoch,full=False):
    result=[view(r,arm,epoch,full) for r in rows]
    height=max(len(x) for x,_,_ in result)
    x=torch.tensor([xx+[EOS]*(height-len(xx)) for xx,_,_ in result],dtype=torch.long)
    y=torch.tensor([yy+[-100]*(height-len(yy)) for _,yy,_ in result],dtype=torch.long)
    assert x.shape==y.shape
    return (x,y,torch.zeros((len(rows),1)),torch.zeros((len(rows),7)),
            [len(xx) for xx,_,_ in result],[rr for _,_,rr in result])


def conditional(rows):
    x,y,p,s,k,length=batch_pack(rows,LOCK["normalization"])
    y.masked_fill_(~k,-100)
    return x,y,p,s,length.tolist(),[]


def condition_data(split):
    return csvrows(P27/"data_manifest"/f"{split}.csv")


def shuffled(items,phase,epoch):
    indices=np.random.default_rng(derived("batches",phase,epoch)).permutation(len(items))
    for i in range(0,len(items),PLAN["batch"]):
        yield [items[j] for j in indices[i:i+PLAN["batch"]]]


def roster():
    choices=[r for r in condition_data("A_val") if abs(float(r["Energy"])-PLAN["target"])<=PLAN["proxy_hit_half_width"]]
    choices=sorted(choices,key=lambda r:(derived("evaluation-crystal",r["Group_ID"]),r["Group_ID"]))
    count=PLAN["validation_groups"]
    assert len(choices)>=count
    records=[]
    for i,row in enumerate(choices[:count]):
        for j in range(PLAN["requests_per_group"]):
            n=len(records)
            seed=derived("evaluation-batch",n//PLAN["sampling_batch"])%(2**32)
            records.append(dict(candidate_id=n,request_id=f"P44-{n:03d}",batch_id=n//PLAN["sampling_batch"],
                sampling_seed=seed,crystal_group=row["Group_ID"],repeat=j,target_system=row["Crystal_System"],
                condition={"formation_energy_per_atom":PLAN["target"]}))
    return records
