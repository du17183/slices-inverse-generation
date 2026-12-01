"""Independent Seed42–44 training, P45 updates and active-time matched K=2 snapshot."""
import argparse
from collections import Counter
import os
import random
import time

import numpy as np
import torch

from arch46 import Replica
from study46 import DATA, HERE, PLAN, START_SHA, data, dump, get, head_seed, runpath, seed_value, sha
from train45 import batch_list, one, optimizer, record, store, validation
from gpu46 import bind, guard


def run(mode, seed, arm):
    bind()
    start=time.time()
    torch.manual_seed(seed_value(seed))
    torch.cuda.manual_seed(seed_value(seed))
    np.random.seed(seed_value(seed))
    random.seed(seed_value(seed))
    m=Replica(arm,seed).cuda()
    opt=optimizer(m)
    torch.cuda.reset_peak_memory_stats()
    train=get("A_train")
    val=get("A_val")
    manifest=data(DATA/"design_manifest.json")
    seq=DATA/f"schedule_{seed}.npy"
    assert sha(seq)==manifest["schedules"][str(seed)]["sha"]
    batches=np.load(seq,allow_pickle=False)
    smoke=mode=="smoke"
    if smoke:
        assert (seed,arm)==(42,"M3")
        target=HERE/"runs"/"smoke"
        batches=batches[:PLAN["smoke_updates"]]
    else:
        target=runpath(seed,arm)
    target.mkdir(parents=True)
    active_target=(data(runpath(seed,"M1")/"receipt.json")["counts"]["step_s"]
                   if arm=="M3" and not smoke else None)
    milestone=set(PLAN["milestones"]) if not smoke else {len(batches)}
    counts=Counter()
    vals={}
    saved_clock=None

    def checkpoint(step,weights):
        folder=target/f"step_{step}"
        folder.mkdir()
        vals[str(step)]=validation(m,val,folder)
        if weights:
            store(m,opt,folder)
        dump(folder/"counts.json",dict(counts))
        print(seed,arm,step,"H1 NLL",vals[str(step)]["nll"],flush=True)

    checkpoint(0,False)
    with (target/"updates.jsonl").open("x",buffering=1) as stream:
        for step,row in enumerate(batches,1):
            if (step-1)%25==0:
                hardware=guard()
            current=one(m,opt,batch_list(train,row))
            if arm=="M2":
                # P45 flop meter accounted for two 3074-wide residuals; P46 uses one.
                # Use the same convention and shape inference from the logged padded tokens.
                current["estimated_train_flops"]-=3*2*current["padded_input_tokens"]*2*512*3074
            counts.update({k:v for k,v in current.items() if k.endswith("_s") or k in
               ("input_tokens","next_labels","future_labels","total_labels","padded_input_tokens","estimated_train_flops")})
            record(stream,dict(step=step,**current,lr=opt.param_groups[0]["lr"],
                               memory_bytes=torch.cuda.max_memory_allocated(),hardware=hardware))
            clock_needed=active_target is not None and saved_clock is None and (
                counts["step_s"]>=active_target or step==len(batches))
            if step in milestone or clock_needed:
                checkpoint(step,not smoke)
            if clock_needed:
                saved_clock=dict(step=step,active_s=counts["step_s"],m1_active_s=active_target,
                    gap_ratio=counts["step_s"]/active_target-1,
                    approximation=abs(counts["step_s"]/active_target-1)<=.05)
    guard()
    dump(target/"receipt.json",dict(mode=mode,seed=seed,arm=arm,init_sha=START_SHA,
             data_order_sha=sha(seq),head_rng=head_seed(seed) if arm in ("M2","M3") else None,
             train_rng=seed_value(seed),updates=len(batches),wall_s=time.time()-start,counts=dict(counts),
             validation=vals,active_match=saved_clock,params=sum(p.numel() for p in m.parameters()),
             peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved(),pid=os.getpid()))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("smoke","formal"))
    p.add_argument("seed",type=int,choices=PLAN["seeds"])
    p.add_argument("arm",choices=("M1","M2","M3"))
    a=p.parse_args()
    run(a.mode,a.seed,a.arm)
