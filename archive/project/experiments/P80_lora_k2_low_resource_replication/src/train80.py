"""Match the P79 objective and optimizer, with independently seeded K2 initialization."""
import argparse
from collections import Counter
from pathlib import Path
import random
import time

import numpy as np
import torch

from arch46 import Replica
from common80 import ARMS,GPU,OUT,SETTINGS,STEPS,dump,family,getval,method,read,train_seed,training
from data45 import START_SHA, STOI
import lora79
import train79
import trainx


def make(arm):
    assert lora79.OPTIONS["rank"]==SETTINGS["rank"] and lora79.OPTIONS["alpha"]==SETTINGS["alpha"]
    assert lora79.OPTIONS["adapter_dropout"]==SETTINGS["adapter_dropout"]
    model=Replica("M3",train_seed(arm))
    if method(arm)=="LoRA25":
        model.base.requires_grad_(False)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(79_042_800+train_seed(arm))
            for _,parent,k in lora79.adapters(model):
                setattr(parent,k,lora79.LoRALinear(getattr(parent,k)))
    return model


def rng(arm):
    value=train_seed(arm)
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
    torch.cuda.manual_seed(value)


def persist(path,m,arm,step,tot,opt=None):
    temp=path.with_suffix(".partial")
    state=dict(arm=arm,step=step,model=lora79.saved_parameters(m,family(arm)),totals=tot.copy(),
               seed=train_seed(arm),source_sha256=START_SHA)
    if opt is not None:
        state.update(optimizer=opt.state_dict(),cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),
                     python_rng=random.getstate(),numpy_rng_info="Not consumed after frozen indexed tape construction")
    torch.save(state,temp)
    temp.replace(path)


def bind(tag):
    trainx.OUT=OUT
    trainx.bind()
    trainx.sample_gpu(tag+":start")


def bench_smoke(model):
    import genx
    from kv import KVDecoder
    from sample30 import decode
    from constraints import Grammar
    from panel80 import make_roster
    g=Grammar(STOI)
    v=getval()
    x,y,p,s,_=train79.unpack(v[:2])
    with torch.inference_mode():
        model.eval()
        y1=model.base(x[:,:40],prop=p,sym=s)[0]
        lora79.merge(model)
        y2=model.base(x[:,:40],prop=p,sym=s)[0]
        torch.testing.assert_close(y1,y2,rtol=1e-5,atol=1e-4)
        roster=make_roster("benchmark",20)
        delta=genx.kv_check(model.base,g,roster)
        gates={}
        for mode in ("C0","C2"):
            raws,detail,timing=decode(KVDecoder(model.base),g,roster[:1],roster[0]["rng"],mode)
            assert len(raws)==len(detail)==1
            gates[mode]=dict(raw=raws[0],detail=detail[0],timing=timing)
        batch=genx.generate_block(model.base,g,roster,"12",START_SHA,"p80-speed")
    return dict(merge_max_delta=float((y1-y2).abs().max()),kv_max_delta=delta,decoding=gates,
                benchmark_seed=roster[0]["rng"],batch20_timing=batch["timing"])


def benchmark():
    bind("benchmark")
    results={}
    for arm in ("11","13","12"):
        trainx.budget()
        model=make(arm).cuda().train()
        opt=train79.opt_for(model)
        rng(arm)
        torch.cuda.reset_peak_memory_stats()
        rows,tape=training(arm)
        records=[]
        for i in range(12):
            trainx.budget()
            records.append(train79.update(model,opt,[rows[j] for j in tape[i]]))
        results[arm]=dict(records=records,reserved_bytes=torch.cuda.max_memory_reserved(),
                          allocated_bytes=torch.cuda.max_memory_allocated())
        if arm=="12":
            results[arm]["smoke"]=bench_smoke(model)
        del model,opt
        torch.cuda.empty_cache()
        print("BENCH",arm,[round(q["gpu_event_s"],4) for q in records[2:]],flush=True)
    dump(OUT/"manifests/benchmark.json",results)
    trainx.sample_gpu("benchmark:end")


def execute(arm):
    beginning=time.monotonic()
    bind(arm)
    f=OUT/"training"/arm
    f.mkdir(exist_ok=True)
    lock=read(OUT/"configs/compute_lock.json")
    rows,tape=training(arm)
    vals=getval()
    model=make(arm)
    frozen=train79.weights_digest(model)
    params=lora79.parameter_manifest(model)
    dump(f/"parameters.json",params)
    model=model.cuda().train()
    opt=train79.opt_for(model)
    rng(arm)
    torch.cuda.reset_peak_memory_stats()
    totals=dict(gpu_event_s=0.,step_wall_s=0.,tokens=0,auxiliary_tokens=0,exposures=0)
    trainable=sum(v["elements"] for v in params.values() if v["trainable"])
    first=1
    prior_wall=0.
    resumed=f/"resume.pt"
    prev_clock=0.
    if resumed.exists():
        receipt=torch.load(resumed,map_location="cpu",weights_only=True)
        assert receipt["arm"]==arm and receipt["seed"]==train_seed(arm) and receipt["source_sha256"]==START_SHA
        lora79.load_parameters(model,family(arm),receipt["model"])
        opt.load_state_dict(receipt["optimizer"])
        torch.set_rng_state(receipt["cpu_rng"])
        torch.cuda.set_rng_state(receipt["cuda_rng"])
        random.setstate(receipt["python_rng"])
        totals=receipt["totals"].copy()
        first=receipt["step"]+1
        prev_clock=totals["gpu_event_s"]
        prior_wall=read(f/f"resources_{receipt['step']}.json")["wall_to_checkpoint_s"] if (f/f"resources_{receipt['step']}.json").exists() else 0.
        del receipt
        trainx.line(f/"resume_events.jsonl",dict(resume_step=first-1,wall_time=time.time()))
    elif not (f/"resources_0.json").exists():
        persist(f/"step_0.pt",model,arm,0,totals)
        dump(f/"validation_0.json",train79.validation(model,vals))
        dump(f/"resources_0.json",dict(arm=arm,step=0,totals=totals.copy(),wall_to_checkpoint_s=0.,
                                      peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved()))
    clock_names={i:f"clock{i}" for i in range(len(lock["clock_s"]))}
    for step in range(first,STEPS[-1]+1):
        trainx.budget()
        rec=train79.update(model,opt,[rows[j] for j in tape[step-1]])
        prev_clock=totals["gpu_event_s"]
        for key in ("gpu_event_s","step_wall_s","tokens","auxiliary_tokens"):
            totals[key]+=rec[key]
        totals["exposures"]+=SETTINGS["batch"]
        rec.update(arm=arm,step=step,wall_at=time.time(),totals=totals.copy(),
                   wall_to_checkpoint_s=prior_wall+time.monotonic()-beginning,
                   peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved())
        trainx.line(f/"updates.jsonl",rec)
        for i,budget in enumerate(lock["clock_s"]):
            name=clock_names[i]
            path=f/f"{name}.json"
            if prev_clock<budget<=totals["gpu_event_s"]:
                if not path.exists():
                    persist(f/f"{name}.pt",model,arm,step,totals)
                    dump(path,dict(**rec,clock_budget_s=budget,above_budget_s=totals["gpu_event_s"]-budget))
                else:
                    old=read(path)
                    # A saved timing snapshot remains valid across a restart of a later update.
                    assert old["arm"]==arm and old["clock_budget_s"]==budget
        if step in STEPS:
            persist(f/f"step_{step}.pt",model,arm,step,totals)
            dump(f/f"validation_{step}.json",train79.validation(model,vals))
            rec["wall_to_checkpoint_s"]=prior_wall+time.monotonic()-beginning
            dump(f/f"resources_{step}.json",rec)
            trainx.sample_gpu(f"{arm}:{step}")
            print("TRAIN",arm,step,round(totals["gpu_event_s"],3),flush=True)
        if step%250==0:
            persist(resumed,model,arm,step,totals,opt=opt)
    assert frozen==train79.weights_digest(model)
    assert totals["exposures"]==64000
    clocks=[read(f/f"{name}.json") if (f/f"{name}.json").exists() else None for name in clock_names.values()]
    dump(f/"done.json",dict(arm=arm,train_seed=train_seed(arm),frozen_base_sha256=frozen,totals=totals,
          clocks=clocks,elapsed_s=time.monotonic()-beginning,trainable=trainable,
          peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved()))
    trainx.sample_gpu(arm+":end")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("arm",choices=("benchmark",*ARMS))
    a=p.parse_args()
    if a.arm=="benchmark":
        benchmark()
    else:
        execute(a.arm)
