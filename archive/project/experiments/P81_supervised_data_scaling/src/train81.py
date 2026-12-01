"""Train the original 183-token model under sealed token and time comparisons."""
import argparse
import random
import time

import numpy as np
import torch
from torch.nn import functional as F

from arch46 import Replica
from common81 import OUT,P79,PLAN,SEED,STEPS,TOKEN_CAP,arm_size,arms,data,dump,read,sha
from data45 import START_SHA
import train79
import trainx


def make(arm):
    assert arm in arms()
    return Replica("M3" if arm[1]=="2" else "M1",42)


def seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed(SEED)


def bind(tag):
    trainx.OUT=OUT
    trainx.bind()
    trainx.sample_gpu(f"{tag}:start")


@torch.inference_mode()
def validate(model,valid):
    model.eval()
    total=0
    correct=wrong=0.
    wrong_values=[q["energy"] for q in valid]
    wrong_values=wrong_values[37:]+wrong_values[:37]
    for i in range(0,len(valid),PLAN["batch"]):
        trainx.budget()
        x,y,p,s,_=train79.unpack(valid[i:i+PLAN["batch"]])
        alt=torch.tensor(wrong_values[i:i+len(x)],device=p.device,dtype=p.dtype).view_as(p)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            z=model.base(x,prop=p,sym=s)[0]
            w=model.base(x,prop=alt,sym=s)[0]
        count=int(y.ne(-100).sum())
        total+=count
        correct+=float(F.cross_entropy(z.float().transpose(1,2),y,ignore_index=-100,reduction="sum"))
        wrong+=float(F.cross_entropy(w.float().transpose(1,2),y,ignore_index=-100,reduction="sum"))
    model.train()
    return dict(nll=correct/total,wrong_nll=wrong/total,condition_delta=(wrong-correct)/total,valid_tokens=total)


def save(path,m,arm,step,tot,opt=None):
    output=path.with_suffix(".partial")
    pack=dict(model=m.state_dict(),arm=arm,step=step,totals=tot.copy(),source_sha256=START_SHA,seed=SEED)
    if opt is not None:
        pack.update(optimizer=opt.state_dict(),cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state())
    torch.save(pack,output)
    output.replace(path)


def execute(arm,probe=False):
    started=time.monotonic()
    if not probe:
        bind(arm)
    size=arm_size(arm)
    rows,tape,token=data(size)
    if not probe:
        assert sha(OUT/"manifests"/f"D{size}_rows.json")==token["rows_sha256"]
        assert sha(OUT/"manifests"/f"D{size}_tape.npy")==token["tape_sha256"]
    valid=read(P79/"manifests/validation_rows.json")
    model=make(arm).cuda().train()
    opt=train79.opt_for(model)
    seed()
    torch.cuda.reset_peak_memory_stats()
    if probe:
        return [train79.update(model,opt,[rows[int(j)] for j in tape[i]]) for i in range(12)]
    path=OUT/"training"/arm
    path.mkdir(exist_ok=True)
    clip=read(OUT/"configs/compute_lock.json")["equal_event_s"]
    parameters=sum(q.numel() for q in model.parameters())
    tot=dict(gpu_event_s=0.,step_wall_s=0.,tokens=0,auxiliary_tokens=0,exposures=0)
    first=1
    if (path/"resume.pt").exists():
        b=torch.load(path/"resume.pt",weights_only=True,map_location="cpu")
        assert b["arm"]==arm and b["seed"]==SEED and b["source_sha256"]==START_SHA
        model.load_state_dict(b["model"],strict=True)
        opt.load_state_dict(b["optimizer"])
        torch.set_rng_state(b["cpu_rng"])
        torch.cuda.set_rng_state(b["cuda_rng"])
        tot=b["totals"].copy()
        first=b["step"]+1
        del b
        trainx.line(path/"resume_events.jsonl",dict(step=first-1,time=time.time()))
    if not (path/"resources_0.json").exists():
        save(path/"step_0.pt",model,arm,0,tot)
        dump(path/"resources_0.json",dict(step=0,totals=tot,validation=validate(model,valid),snapshot_wall_s=0.))
    for step in range(first,STEPS[-1]+1):
        trainx.budget()
        batch=[rows[int(j)] for j in tape[step-1]]
        old=tot["gpu_event_s"]
        rec=train79.update(model,opt,batch)
        for name in ("gpu_event_s","step_wall_s","tokens","auxiliary_tokens"):
            tot[name]+=rec[name]
        tot["exposures"]+=PLAN["batch"]
        rec.update(step=step,totals=tot.copy(),peak_allocated=torch.cuda.max_memory_allocated(),
                   peak_reserved=torch.cuda.max_memory_reserved(),snapshot_wall_s=time.monotonic()-started)
        trainx.line(path/"updates.jsonl",rec)
        if step==token["step"]:
            assert tot["tokens"]==TOKEN_CAP
            save(path/"tokens.pt",model,arm,step,tot)
            dump(path/"tokens.json",rec)
        if old<clip<=tot["gpu_event_s"] and not (path/"clock.pt").exists():
            save(path/"clock.pt",model,arm,step,tot)
            dump(path/"clock.json",rec)
        if step in STEPS:
            save(path/f"step_{step}.pt",model,arm,step,tot)
            rec["validation"]=validate(model,valid)
            rec["snapshot_wall_s"]=time.monotonic()-started
            dump(path/f"resources_{step}.json",rec)
            save(path/"resume.pt",model,arm,step,tot,opt=opt)
            trainx.sample_gpu(f"{arm}:{step}")
            print("TRAIN",arm,step,"seconds",round(tot["gpu_event_s"],2),"tokens",tot["tokens"],flush=True)
    assert (path/"tokens.json").exists() and (path/"clock.json").exists()
    dump(path/"done.json",dict(arm=arm,n=size,parameters=parameters,totals=tot,elapsed_s=time.monotonic()-started,
          token_snapshot=read(path/"tokens.json"),clock_snapshot=read(path/"clock.json"),
          peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved()))
    trainx.sample_gpu(arm+":end")


def benchmark():
    import genx
    from constraints import Grammar
    from data45 import STOI
    from panel81 import make_roster
    bind("benchmark")
    results={}
    for arm in arms():
        s=execute(arm,probe=True)
        results[arm]=s[2:]
        torch.cuda.empty_cache()
        print("BENCH",arm,[round(q["gpu_event_s"],4) for q in s[2:]],flush=True)
    model=make(arms()[0]).base.cuda().eval()
    rr=make_roster("benchmark",20)
    g=Grammar(STOI)
    diff=genx.kv_check(model,g,rr)
    stage=genx.generate_block(model,g,rr,"A0",START_SHA,"p81bench")
    dump(OUT/"manifests/benchmark.json",dict(rates=results,C2_batch=stage,
           kv_max_abs=diff,benchmark_rng=rr[0]["rng"]))
    trainx.sample_gpu("benchmark:end")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("arm",choices=("benchmark",*arms()))
    a=p.parse_args()
    if a.arm=="benchmark":
        benchmark()
    else:
        execute(a.arm)
