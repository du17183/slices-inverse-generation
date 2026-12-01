"""Matched AdamW training with a separate held-time and CUDA-update ledger."""
import argparse
from collections import Counter
from hashlib import sha256
import os
import random
import time

import numpy as np
import torch
from torch.nn import functional as F

import trainx
import lora79 as lora
from common79 import ARMS, NEW, OUT, OPTIONS, SEED, eval_inputs, load_training, new_roster, read, dump
from data45 import START_SHA, STOI, batch
from mtp45 import loss

STEPS=(0,250,500,1000,2000)


def rng():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed(SEED)


def weights_digest(model):
    h=sha256()
    for name,p in model.base.named_parameters():
        if not p.requires_grad:
            h.update(name.encode())
            h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def opt_for(model):
    params=[p for p in model.parameters() if p.requires_grad]
    assert params
    return torch.optim.AdamW([
        {"params":[p for p in params if p.ndim>1],"weight_decay":OPTIONS["weight_decay"]},
        {"params":[p for p in params if p.ndim<=1],"weight_decay":0.},
    ],lr=OPTIONS["lr"],betas=tuple(OPTIONS["betas"]),fused=True)


def unpack(rows):
    x,y,_,p,s,swap=batch(rows)
    return tuple(t.cuda() for t in (x,y,p,s,swap))


def update(model,opt,rows):
    start=time.perf_counter()
    x,y,p,s,swap=unpack(rows)
    opt.zero_grad(set_to_none=True)
    begin,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    begin.record()
    with torch.autocast("cuda",dtype=torch.bfloat16):
        total,parts=loss(model,x,y,p,s,swap)
    if not torch.isfinite(total):
        raise FloatingPointError("Nonfinite training objective")
    total.backward()
    norm=torch.nn.utils.clip_grad_norm_(
        [p for p in model.parameters() if p.requires_grad],OPTIONS["clip"],error_if_nonfinite=True)
    opt.step()
    end.record()
    end.synchronize()
    return dict(total=float(total.detach()),generation=float(parts[0].detach()),
                auxiliary=float(parts[1].detach()) if len(parts)>1 else None,
                gradient_norm=float(norm),gpu_event_s=begin.elapsed_time(end)/1000,
                step_wall_s=time.perf_counter()-start,tokens=int(y.ne(-100).sum()),
                auxiliary_tokens=int(y[:,1:].ne(-100).sum()) if model.k==2 else 0)


@torch.no_grad()
def validation(model,rows):
    model.eval()
    nll=0.
    nt=0
    for i in range(0,len(rows),OPTIONS["batch"]):
        trainx.budget()
        x,y,p,s,_=unpack(rows[i:i+OPTIONS["batch"]])
        with torch.autocast("cuda",dtype=torch.bfloat16):
            z=model.base(x,prop=p,sym=s)[0]
        nll+=float(F.cross_entropy(z.float().transpose(1,2),y,ignore_index=-100,reduction="sum"))
        nt+=int(y.ne(-100).sum())
    model.train()
    return dict(nll=nll/nt,tokens=nt,n=len(rows))


def save(path,model,arm,step,totals,opt=None):
    state=dict(arm=arm,step=step,model=lora.saved_parameters(model,arm),totals=totals,
               source_sha256=START_SHA)
    if opt is not None:
        state.update(optimizer=opt.state_dict(),cpu_rng=torch.get_rng_state(),
                     cuda_rng=torch.cuda.get_rng_state())
    pending=path.with_suffix(".partial")
    torch.save(state,pending)
    pending.replace(path)


def delta_by_group(model,initial):
    groups=Counter()
    for name,p in model.named_parameters():
        if name in initial:
            groups[name.split(".")[0]]+=float((p.detach().cpu().float()-initial[name]).square().sum())
    return {group:value**.5 for group,value in groups.items()}


def smoke(model,rows):
    import genx
    from constraints import Grammar
    from kv import KVDecoder
    from sample30 import decode
    grammar=Grammar(STOI)
    request=dict(candidate_id=0,request_id="P79-BENCH",batch_id=0,rng=90794312,
                 target_system=rows[0]["system"],condition={"formation_energy_per_atom":-1.})
    model.eval()
    with torch.no_grad():
        x,y,p,s,_=unpack(rows[:2])
        before=model.base(x,prop=p,sym=s)[0]
        lora.merge(model)
        after=model.base(x,prop=p,sym=s)[0]
        torch.testing.assert_close(before,after,rtol=1e-5,atol=1e-4)
        kv=genx.kv_check(model.base,grammar,[request])
        result={}
        for name in ("C0","C2"):
            q,detail,meta=decode(KVDecoder(model.base),grammar,[request],request["rng"],name)
            assert len(q)==1
            result[name]=dict(tokens=q[0],detail=detail[0],runtime=meta)
        panel,_=new_roster("benchmark",20)
        perf=genx.generate_block(model.base,grammar,panel,"A4",START_SHA,"benchmark")
    return dict(merge_max_abs=float((before-after).abs().max()),kv_max_abs=kv,decoding=result,
                benchmark_requests=panel,benchmark_20=perf)


def execute(arm,bench,card=None):
    trainx.budget()
    start=time.perf_counter()
    method,task,data=ARMS[arm]
    rows,tape=load_training(data)
    val=eval_inputs()
    dest=OUT/("runtime" if bench else "training")/(f"bench_{card}_{arm}" if bench else arm)
    dest.mkdir(parents=True,exist_ok=True)
    rng()
    model=lora.make(arm)
    frozen_before=weights_digest(model)
    initial={name:p.detach().clone() for name,p in model.named_parameters() if p.requires_grad}
    model=model.cuda().train()
    opt=opt_for(model)
    rng()
    torch.cuda.reset_peak_memory_stats()
    dump(dest/"parameters.json",lora.parameter_manifest(model))
    totals=dict(gpu_event_s=0.,step_wall_s=0.,tokens=0,auxiliary_tokens=0,exposures=0)
    raw=[]
    first=1
    resume=dest/"resume.pt"
    if resume.exists() and not bench:
        last=torch.load(resume,map_location="cpu",weights_only=True)
        assert last["arm"]==arm and last["source_sha256"]==START_SHA
        lora.load_parameters(model,arm,last["model"])
        opt.load_state_dict(last["optimizer"])
        torch.set_rng_state(last["cpu_rng"])
        torch.cuda.set_rng_state(last["cuda_rng"])
        totals=last["totals"].copy()
        first=last["step"]+1
        del last
    elif not bench:
        save(dest/"step_0.pt",model,arm,0,totals)
        dump(dest/"validation_0.json",validation(model,val))
    last_point=12 if bench else STEPS[-1]
    target=0 if bench else read(OUT/"configs/compute_lock.json")["common_event_s"]
    for step in range(first,last_point+1):
        trainx.budget()
        rec=update(model,opt,[rows[int(j)] for j in tape[step-1]])
        for k in ("gpu_event_s","step_wall_s","tokens","auxiliary_tokens"):
            totals[k]+=rec[k]
        totals["exposures"]+=OPTIONS["batch"]
        rec.update(step=step,totals=totals.copy(),peak_allocated=torch.cuda.max_memory_allocated(),
                   peak_reserved=torch.cuda.max_memory_reserved(),process_elapsed_s=time.perf_counter()-start)
        raw.append(rec)
        trainx.line(dest/"updates.jsonl",rec)
        if not bench:
            if step in STEPS:
                save(dest/f"step_{step}.pt",model,arm,step,totals)
                dump(dest/f"validation_{step}.json",validation(model,val))
                dump(dest/f"resources_{step}.json",rec | {"parameter_delta_l2":delta_by_group(model,initial)})
                trainx.sample_gpu(f"{arm}:{step}")
                print("TRAIN",arm,step,round(totals["gpu_event_s"],2),flush=True)
            if not (dest/"equal.pt").exists() and totals["gpu_event_s"]>=target:
                save(dest/"equal.pt",model,arm,step,totals)
                dump(dest/"equal.json",rec)
            if step%250==0:
                save(resume,model,arm,step,totals,opt)
    if frozen_before!=weights_digest(model):
        raise ValueError("Pretrained frozen parameters changed during LoRA")
    details=dict(arm=arm,frozen_backbone_sha256=frozen_before,totals=totals,
                 elapsed_s=time.perf_counter()-start,peak_allocated=torch.cuda.max_memory_allocated(),
                 peak_reserved=torch.cuda.max_memory_reserved())
    if bench:
        details.update(synchronized_steps_s=[q["gpu_event_s"] for q in raw[2:]])
        if arm=="A4" and card==6:
            details.update(smoke=smoke(model,rows))
    dump(dest/"done.json",details)
    del model,opt
    torch.cuda.empty_cache()


def main():
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("benchmark","train"))
    p.add_argument("card",type=int)
    p.add_argument("arms",nargs="+",choices=NEW)
    a=p.parse_args()
    trainx.OUT=OUT
    trainx.bind()
    trainx.sample_gpu(f"{a.action}:{a.card}:start")
    for arm in a.arms:
        if a.action=="train" and (OUT/"training"/arm/"done.json").exists():
            continue
        execute(arm,a.action=="benchmark",a.card)
    trainx.sample_gpu(f"{a.action}:{a.card}:end")


if __name__=="__main__":
    main()
