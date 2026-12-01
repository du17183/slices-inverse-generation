"""Align structural predictions to original P43 token coordinates and group identities."""
import argparse
from collections import defaultdict
from contextlib import nullcontext
import os

import torch
from torch.nn import functional as F

from arch46 import Replica
from data45 import ROLES,batch
from model27 import read_weight
from resources49 import device,guard
from sequential49 import SequentialMTP,alignment
from study49 import ARMS, DATA, PLAN, active_arms, data, dump, edge_distances, get, sha, weight


def model_for(arm,dev,cpu_probe=False):
    if arm in ("M3","M3T","M4"):
        mode="M4" if arm=="M4" else "M3"
        net=SequentialMTP(mode)
    else:
        net=Replica("M1" if arm in ("M0","M1") else "M3",42)
    if arm!="M0" and not cpu_probe:
        p,h,_=weight(arm)
        assert sha(p)==h
        net.load_state_dict(read_weight(p),strict=True)
    return net.to(dev).eval()


def selected_masks(row, cuts):
    d=edge_distances(row)
    k=row["roles"]
    masks={"all":list(range(len(k))), **{label:[i for i,r in enumerate(k) if r==j] for j,label in enumerate(ROLES)},
           "long_sequence":list(range(len(k))) if len(k)>=PLAN["long_tokens"] else []}
    for name,keep in (("ref_short",lambda n:n<=cuts[0]),("ref_middle",lambda n:cuts[0]<n<=cuts[1]),
                      ("ref_long",lambda n:n>cuts[1])):
        masks[name]=[i for i,x in d.items() if keep(x)]
    return masks


def role_scores(row, losses, right, top5, valid, head, cuts):
    shift=head-1
    scores={}
    for label,positions in selected_masks(row,cuts).items():
        ids=[i-shift for i in positions if i>=shift and bool(valid[i-shift])]
        scores[label]=[len(ids),float(losses[ids].sum()),int(right[ids].sum()),int(top5[ids].sum())] if ids else [0,0.,0,0]
    edges=[]
    for i,role in enumerate(row["roles"]):
        if role!=2:
            continue
        assert row["roles"][i:i+3]==[2,3,4]
        at=i-shift
        if at>=0 and bool(valid[at:at+3].all()):
            edges.append(bool(right[at:at+3].all()))
    return dict(metrics=scores,edge_exact=[len(edges),sum(edges)])


@torch.inference_mode()
def panel(net,arm,rows,dev,cuts):
    x,y,_,p,s,_=(u.to(dev) for u in batch(rows))
    teacher,y2=alignment(y)
    context=torch.autocast("cuda",dtype=torch.bfloat16) if dev.type=="cuda" else nullcontext()
    with context:
        if arm in ("M0","M1"):
            h1=net(x,p,s)
            predictions=((h1,y),)
        elif arm in ("M3","M3T","M4"):
            h1,h2,_=net(x,p,s,teacher)
            predictions=((h1,y),(h2,y2))
        else:
            h1,(h2,),_=net(x,p,s,aux=True)
            predictions=((h1,y),(h2,y2))
    result=[dict(group=r["group"]) for r in rows]
    for head,(z,target) in enumerate(predictions,1):
        z=z.float()
        losses=F.cross_entropy(z.transpose(1,2),target,reduction="none",ignore_index=-100).cpu()
        assert torch.isfinite(losses).all()
        rank=z.topk(5,dim=-1).indices
        is_right=rank[...,0].eq(target).cpu()
        is_top5=rank.eq(target[...,None]).any(dim=-1).cpu()
        valid=target.ne(-100).cpu()
        for r,o,n,a,b,v in zip(rows,result,losses,is_right,is_top5,valid,strict=True):
            o[f"H{head}"]=role_scores(r,n,a,b,v,head,cuts)
    return result


def main(probe=False):
    dev=torch.device("cpu") if probe else device()
    if probe:
        assert os.environ["CUDA_VISIBLE_DEVICES"]==""
        torch.set_num_threads(8)
    rows=get("A_val")
    bins=data(DATA/"identity_lock.json")["reference_distances"]
    cuts=[bins["short_max"],bins["middle_max"]]
    arms=ARMS if probe else active_arms()
    if probe:
        rows=rows[:3]
    for arm in arms:
        if not probe:
            guard()
        net=model_for(arm,dev,cpu_probe=probe)
        records=[]
        for offset in range(0,len(rows),PLAN["batch"]):
            records.extend(panel(net,arm,rows[offset:offset+PLAN["batch"]],dev,cuts))
        assert len(records)==len(rows)
        if arm not in ("M0","M1"):
            assert sum(r["H2"]["metrics"]["all"][0] for r in records)==sum(len(r["ids"])-2 for r in rows)
        dump(DATA/f"{'probe_' if probe else ''}validation_{arm}.json",records)
        print(arm,len(records),flush=True)
        del net


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--cpu-probe",action="store_true")
    main(p.parse_args().cpu_probe)
