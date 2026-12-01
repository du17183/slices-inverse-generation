"""Train on the inherited schedule and preserve both equal-exposure and active-clock snapshots."""
import argparse
from collections import Counter
import math
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from data45 import VOCAB, batch
from factories50 import network
from resources50 import device, guard, sync
from study50 import DATA, PLAN, RUNS, SCHEDULE, START_SHA, data, dump, get, sha
from top50 import listnet, pad_targets, proximities
from train45 import flops, optimizer, record, store


def split_batch(rows, dev):
    return [v.to(dev) for v in batch(rows)]


def cache(rows):
    return [proximities(row["ids"][1:],len(VOCAB),PLAN["top_window"]) for row in rows]


@torch.inference_mode()
def validate(net, val, targets, dev):
    floor=Counter()
    net.eval()
    for i in range(0,len(val),PLAN["batch"]):
        rows=val[i:i+PLAN["batch"]]
        x,y,roles,p,s,_=split_batch(rows,dev)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            z,q=net(x,p,s)
        truth=pad_targets(targets[i:i+len(rows)],y.shape[1]).to(dev)
        valid=y.ne(-100)
        floor["n"]+=int(valid.sum())
        floor["h1_loss"]+=float(F.cross_entropy(z.float().transpose(1,2),y,ignore_index=-100,reduction="sum"))
        floor["listnet"]+=float(listnet(q,truth,reduction="none").sum())
        present=truth.isfinite()
        guesses=q.topk(5,dim=-1).indices
        floor["future_recall_numerator"]+=int(present.gather(-1,guesses).sum())
        floor["future_recall_denominator"]+=int(present.sum())
        floor["first_correct"]+=int(((guesses[...,0]==y)&valid).sum())
        for i_role,name in enumerate(("header","node","u","v","period","eos")):
            mask=roles.eq(i_role)
            floor[f"{name}_n"]+=int(mask.sum())
            floor[f"{name}_top1"]+=int(((guesses[...,0]==y)&mask).sum())
        # Rank association within occurring tokens (including equal proximity values from fp16).
        ranks=q.float().argsort(-1).argsort(-1).float()
        trank=truth.float().argsort(-1,stable=True).argsort(-1,stable=True).float()
        # Use actual target scores for ties and use predicted ranks restricted to future-present tokens.
        shifted=truth.float()-truth.amax(-1,keepdim=True)
        a=shifted.masked_fill(~present,0)
        ranks=q.float().masked_fill(~present,-torch.inf).argsort(-1).argsort(-1).float()
        count=present.sum(-1,keepdim=True).clamp_min(1)
        a=(a-a.sum(-1,keepdim=True)/count).masked_fill(~present,0)
        b=(ranks-(ranks*present).sum(-1,keepdim=True)/count).masked_fill(~present,0)
        den=(a.square().sum(-1)*b.square().sum(-1)).sqrt()
        keep=den.gt(0)
        floor["rank_cov"]+=float((a*b).sum(-1)[keep].div(den[keep]).sum())
        floor["rank_n"]+=int(keep.sum())
    net.train()
    return dict(counts=dict(floor),h1_nll=floor["h1_loss"]/floor["n"],
                aux_loss=floor["listnet"]/floor["n"],first_top1=floor["first_correct"]/floor["n"],
                recall5=floor["future_recall_numerator"]/floor["future_recall_denominator"],
                target_proximity_rank_corr=floor["rank_cov"]/max(1,floor["rank_n"]))


def run(arm, smoke=False):
    dev=device()
    seed=PLAN["training_seed"]
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    started=time.monotonic()
    net=network(arm).to(dev)
    opt=optimizer(net)
    train,val=get("A_train"),get("A_val")
    is_top=arm=="T4"
    if is_top:
        ts,vs=cache(train),cache(val)
    else:
        from mutor50 import validate as register_validate
    schedule=np.load(SCHEDULE,allow_pickle=False)
    assert sha(SCHEDULE)==data(DATA/"identity_lock.json")["schedule_sha"]
    order=schedule[:PLAN["smoke_updates"]] if smoke else schedule
    out=RUNS/(f"smoke_{arm}" if smoke else arm)
    out.mkdir(parents=True)
    clock=data(DATA/"identity_lock.json")["reused"]["M2"]["training_active_s"]
    counters,curve=Counter(),{}
    match=None
    torch.cuda.reset_peak_memory_stats()

    def save(step):
        p=out/f"step_{step}"
        p.mkdir()
        v=validate(net,val,vs,dev) if is_top else register_validate(net,val,dev)
        curve[str(step)]=v
        dump(p/"validation.json",v)
        if step:
            store(net,opt,p)
        print(arm,step,{k:v for k,v in v.items() if k!="counts"},flush=True)

    if not smoke:
        save(0)
    with (out/"updates.jsonl").open("x",buffering=1) as stream:
        for step,ids in enumerate(order,1):
            if (step-1)%25==0:
                guard()
            begin=sync()
            rows=[train[int(i)] for i in ids]
            bx=batch(rows)
            n=int(bx[1].ne(-100).sum())
            x,y,_,p,s,_=(v.to(dev) for v in bx)
            if is_top:
                target=pad_targets([ts[i] for i in ids], y.shape[1]).to(dev)
            opt.zero_grad(set_to_none=True)
            p0=sync()
            with torch.autocast("cuda",dtype=torch.bfloat16):
                if is_top:
                    z,q=net(x,p,s)
                    h1=F.cross_entropy(z.float().transpose(1,2),y,ignore_index=-100)
                    aux=listnet(q,target)
                    loss=h1+aux
                    n_aux=n
                    extra=6*y.numel()*512*len(VOCAB)
                    entries=int(np.isfinite(target.cpu().numpy()).sum()) if step==1 else None
                else:
                    loss,h1,aux,n_aux,extra=net.objective(x,y,p,s)
                    entries=None
            p1=sync()
            loss.backward()
            p2=sync()
            g=torch.nn.utils.clip_grad_norm_(net.parameters(),PLAN["gradient_clip"],error_if_nonfinite=True)
            opt.step()
            p3=sync()
            b,width=y.shape
            rec=dict(input_tokens=n,next_labels=n,future_labels=n_aux,estimated_train_flops=flops("M1",width,b)+extra,
                     setup_s=p0-begin,forward_s=p1-p0,backward_s=p2-p1,optimizer_s=p3-p2,step_s=p3-begin)
            counters.update(rec)
            record(stream,dict(step=step,main_nll=float(h1.detach()),aux_loss=float(aux.detach()),
                        joint=float(loss.detach()),grad_norm=float(g),first_step_finite_target_entries=entries,**rec))
            is_clock=not smoke and match is None and (counters["step_s"]>=clock or step==len(order))
            if is_clock:
                active=counters["step_s"]
                match=dict(step=step,active_s=active,target_s=clock,ratio=active/clock,
                           approximate=abs(active/clock-1)<=PLAN["clock_match_tolerance"])
            if step==len(order) or (not smoke and (step in PLAN["milestones"] or is_clock)):
                save(step)
    guard()
    if not smoke:
        assert counters["input_tokens"]==counters["next_labels"]==9266069
    dump(out/"receipt.json",dict(arm=arm,smoke=smoke,seed=42,updates=len(order),init_sha=START_SHA,
         schedule_sha=sha(SCHEDULE),counts=dict(counters),validation=curve,time_match=match,
         train_params=sum(p.numel() for p in net.parameters()),tokens_per_s=counters["input_tokens"]/counters["step_s"],
         wall_s=time.monotonic()-started,peak_allocated=torch.cuda.max_memory_allocated(),
         peak_reserved=torch.cuda.max_memory_reserved()))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("arm")
    p.add_argument("--smoke",action="store_true")
    args=p.parse_args()
    run(args.arm,args.smoke)
