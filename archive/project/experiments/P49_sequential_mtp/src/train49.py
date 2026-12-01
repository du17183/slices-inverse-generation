"""Equal-exposure Seq/Parallel training with a separate active-clock checkpoint."""
import argparse
from collections import Counter
import random
import time

import numpy as np
import torch
from torch.nn import functional as F

from data45 import ROLES, batch
from resources49 import device, guard, sync
from sequential49 import SequentialMTP, alignment, objective
from study49 import DATA, PLAN, RUNS, SCHEDULE, START_SHA, data, dump, get, sha
from train45 import flops, optimizer, record, store


@torch.inference_mode()
def validate(model, val, dev):
    model.eval()
    scalars=Counter()
    counts=Counter()
    for start in range(0,len(val),PLAN["batch"]):
        x,y,roles,p,s,_=[v.to(dev) for v in batch(val[start:start+PLAN["batch"]])]
        teacher,y2=alignment(y)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            raw,future,_=model(x,p,s,teacher)
        n=F.cross_entropy(raw.float().transpose(1,2),y,ignore_index=-100,reduction="none")
        n2=F.cross_entropy(future.float().transpose(1,2),y2,ignore_index=-100,reduction="none")
        valid=y.ne(-100)
        masks={"H1":valid,"long":valid&(valid.sum(1,keepdim=True)>=PLAN["long_tokens"]),
               **{name:roles==i for i,name in enumerate(ROLES)}}
        for field,m in masks.items():
            scalars[field]+=float(n[m].sum())
            counts[field]+=int(m.sum())
        scalars["H2"]+=float(n2.sum())
        counts["H2"]+=int(y2.ne(-100).sum())
    model.train()
    return dict(counts=dict(counts),nll={k:scalars[k]/v if v else None for k,v in counts.items()})


def run(arm,smoke):
    dev=device()
    seed=PLAN["training_seed"]
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    started=time.monotonic()
    model=SequentialMTP(arm).to(dev)
    opt=optimizer(model)
    train=get("A_train")
    val=get("A_val")
    schedule=np.load(SCHEDULE,allow_pickle=False)
    assert sha(SCHEDULE)==data(DATA/"identity_lock.json")["schedule_sha"]
    order=schedule[:PLAN["smoke_updates"]] if smoke else schedule
    out=RUNS/(f"smoke_{arm}" if smoke else arm)
    out.mkdir()
    curve={}
    counters=Counter()
    match=None
    target=data(DATA/"identity_lock.json")["reused"]["M2"]["training_active_s"]
    torch.cuda.reset_peak_memory_stats()

    def save(step):
        folder=out/f"step_{step}"
        folder.mkdir()
        curve[str(step)]=validate(model,val,dev)
        dump(folder/"validation.json",curve[str(step)])
        if step:
            store(model,opt,folder)
        print(arm,step,curve[str(step)]["nll"],flush=True)

    if not smoke:
        save(0)
    with (out/"updates.jsonl").open("x",buffering=1) as stream:
        for step,ids in enumerate(order,1):
            if (step-1)%25==0:
                guard()
            t=sync()
            bx=batch([train[int(i)] for i in ids])
            n=int(bx[1].ne(-100).sum())
            n2=int(bx[1][:,1:].ne(-100).sum())
            x,y,_,p,s,_=[v.to(dev) for v in bx]
            opt.zero_grad(set_to_none=True)
            p0=sync()
            with torch.autocast("cuda",dtype=torch.bfloat16):
                total,h1,h2=objective(model,x,y,p,s)
            p1=sync()
            total.backward()
            p2=sync()
            g=torch.nn.utils.clip_grad_norm_(model.parameters(),PLAN["gradient_clip"],error_if_nonfinite=True)
            opt.step()
            p3=sync()
            b,l=y.shape
            entry=dict(input_tokens=n,next_labels=n,future_labels=n2,estimated_train_flops=flops("M3K2",l,b)+12*b*l*512**2,
                       setup_s=p0-t,forward_s=p1-p0,backward_s=p2-p1,optimizer_s=p3-p2,step_s=p3-t)
            counters.update(entry)
            record(stream,dict(step=step,main_nll=float(h1.detach()),future_nll=float(h2.detach()),
                       joint=float(total.detach()),grad_norm=float(g),**entry))
            if not smoke and arm=="M3" and match is None and (counters["step_s"]>=target or step==len(order)):
                active=counters["step_s"]
                match=dict(step=step,active_s=active,target_s=target,ratio=active/target,
                           approximate=bool(abs(active/target-1)<=PLAN["clock_match_tolerance"]))
                clock=True
            else:
                clock=False
            if step==len(order) or (not smoke and (step in PLAN["milestones"] or clock)):
                save(step)
    guard()
    if not smoke:
        assert counters["input_tokens"]==9266069 and counters["future_labels"]==9202069
    dump(out/"receipt.json",dict(arm=arm,smoke=smoke,seed=42,updates=len(order),init_sha=START_SHA,
         schedule_sha=sha(SCHEDULE),counts=dict(counters),validation=curve,time_match=match,
         params=sum(p.numel() for p in model.parameters()),tokens_per_s=counters["input_tokens"]/counters["step_s"],
         wall_s=time.monotonic()-started,peak_allocated=torch.cuda.max_memory_allocated(),
         peak_reserved=torch.cuda.max_memory_reserved()))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("arm",choices=("M3","M4"))
    ap.add_argument("--smoke",action="store_true")
    arg=ap.parse_args()
    run(arg.arm,arg.smoke)
