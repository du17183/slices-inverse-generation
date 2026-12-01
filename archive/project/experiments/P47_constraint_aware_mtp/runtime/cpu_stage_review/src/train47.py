"""Joint fine-tuning of the original K=2 topology with frozen auxiliary weights."""
import argparse
from collections import Counter, defaultdict
import math
import os
import random
import time

import numpy as np
import torch

from arch46 import Replica
from data45 import batch
from resources47 import device, guard, sync
from study47 import DATA, PLAN, P46, START_SHA, PHASES, data, dump, get, root, sha, v46
from train45 import flops, optimizer, record, store, validation
from weights47 import WeightTable, objective


def update(m,opt,rows,wtable,indices,arm,step,d):
    now=sync(d)
    x,y,roles,p,s,sw=batch(rows)
    n_orig=int(y.ne(-100).sum())
    n_h2=int(y[:,1:].ne(-100).sum())
    weight=None
    summary=None
    if arm in ("A4","A5","A6"):
        w,stage,valid=wtable.for_batch(arm,indices,y.shape[1],step)
        valid_y=(y.ne(-100).numpy())
        assert int(valid.sum())==n_h2 and np.array_equal(valid[:,:-1],valid_y[:,1:]) and not valid[:,-1].any()
        weight=torch.as_tensor(w,device=d).detach()
        vals=w[valid]
        summary=dict(mean=float(vals.mean()),std=float(vals.std()),min=float(vals.min()),max=float(vals.max()),
              by_phase={PHASES[i]:[float(w[valid&(stage==i)].sum()),int((valid&(stage==i)).sum())] for i in range(len(PHASES))})
    x,y,p,s,sw=(a.to(d) for a in (x,y,p,s,sw))
    opt.zero_grad(set_to_none=True)
    pre=sync(d)
    with torch.autocast("cuda",dtype=torch.bfloat16):
        loss,main,aux,used=objective(m,x,y,p,s,sw,arm,weight)
    if not bool(torch.isfinite(loss)):
        raise FloatingPointError("Nonfinite P47 joint loss")
    f=sync(d)
    loss.backward()
    b=sync(d)
    grad=torch.nn.utils.clip_grad_norm_(m.parameters(),PLAN["gradient_clip"],error_if_nonfinite=True)
    opt.step()
    end=sync(d)
    return dict(loss=float(loss.detach()),next_nll=float(main.detach()),future_nll=float(aux.detach()),
        used_future_nll=float(used.detach()),gradient_norm=float(grad),input_tokens=n_orig,next_labels=n_orig,
        future_labels=n_h2,total_labels=n_orig+n_h2,padded_input_tokens=y.numel(),
        train_flops=flops("M3K2",y.shape[1],len(rows))+ (5*y.numel() if summary else 0),
        prepare_s=pre-now,forward_s=f-pre,backward_s=b-f,optimizer_s=end-b,step_s=end-now,weights=summary)


def preparation_seconds():
    ref=data(DATA/"reference_receipt.json")["recurring_train_aux_setup_s"]
    # Source hashing and optional analysis do not enter the reusable feature-build cost.
    # File commit times bracket the observed training-parser build, conservatively including its I/O.
    parser=max(0.,(DATA/"A_train_conflicts.json").stat().st_mtime-(DATA/"source_lock.json").stat().st_mtime)
    return float(ref+parser),float(parser)


def run(arm,smoke=False):
    d=device()
    started=time.monotonic()
    assert d.type=="cuda"
    random.seed(45042)
    np.random.seed(45042)
    torch.manual_seed(45042)
    torch.cuda.manual_seed(45042)
    m=Replica("M3",42).to(d)
    opt=optimizer(m)
    table=WeightTable()
    torch.cuda.reset_peak_memory_stats()
    train=get("A_train")
    val=get("A_val")
    seq=P46/"data/schedule_42.npy"
    schedule=np.load(seq,allow_pickle=False)
    if smoke:
        schedule=schedule[:PLAN["smoke_updates"]]
    target=root("engineering_smoke" if smoke else arm)
    target.mkdir()
    milestones={PLAN["smoke_updates"]} if smoke else set(PLAN["milestones"])
    counts=Counter()
    vals={}
    clock_receipt=None
    setup,parser=preparation_seconds()
    baseline=data(v46("A2")/"receipt.json")["counts"]["step_s"]
    match_target=max(1.,baseline-setup)
    clock=arm=="A6" and not smoke
    def save(step,check):
        p=target/f"step_{step}"
        p.mkdir()
        vals[str(step)]=validation(m,val,p)
        if check:
            store(m,opt,p)
        dump(p/"counts.json",dict(counts))
        print(arm,step,vals[str(step)]["nll"],flush=True)

    save(0,False)
    weighted=Counter()
    phase_totals=defaultdict(lambda:[0.,0])
    steps=[]
    with (target/"updates.jsonl").open("x",buffering=1) as stream:
        for step,ix in enumerate(schedule,1):
            if (step-1)%25==0:
                hardware=guard()
            trace=update(m,opt,[train[i] for i in ix],table,ix,arm,step,d)
            counts.update({k:v for k,v in trace.items() if k.endswith("_s") or k.endswith("tokens") or
                           k.endswith("labels") or k=="train_flops"})
            if trace["weights"] is not None:
                w=trace["weights"]
                steps.append(w)
                for phase,(sn,n) in w["by_phase"].items():
                    phase_totals[phase][0]+=sn
                    phase_totals[phase][1]+=n
            met=clock and clock_receipt is None and (counts["step_s"]>=match_target or step==len(schedule))
            if met or step in milestones:
                save(step,True)
            if met:
                current=counts["step_s"]+setup
                clock_receipt=dict(step=step,baseline_active_s=baseline,ca_active_s=counts["step_s"],
                     active_plus_feature_wall_s=current,setup_s=setup,gap_ratio=current/baseline-1,
                     approximate=abs(current/baseline-1)<=.05)
            record(stream,dict(step=step,hardware=hardware,lr=opt.param_groups[0]["lr"],
                              mem=torch.cuda.max_memory_allocated(),**trace))
    guard()
    dump(target/"receipt.json",dict(arm=arm,seed=42,initial_sha=START_SHA,data_order_sha=sha(seq),
           update_count=len(schedule),counts=dict(counts),validation=vals,wall_s=time.monotonic()-started,
           setup_s=setup,training_parser_setup_s=parser,time_match=clock_receipt,
           params=sum(x.numel() for x in m.parameters()),peak_gpu=torch.cuda.max_memory_allocated(),
           weights=dict(mean=float(np.mean([w["mean"] for w in steps])),std_mean=float(np.mean([w["std"] for w in steps])),
                 min=min(w["min"] for w in steps),max=max(w["max"] for w in steps),phases=dict(phase_totals)) if steps else None))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("arm",choices=PLAN["trained"])
    cli.add_argument("--smoke",action="store_true")
    args=cli.parse_args()
    run(args.arm,args.smoke)
