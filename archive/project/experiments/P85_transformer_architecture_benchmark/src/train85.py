"""Train one arm, with exact main-token and first CUDA-clock crossing snapshots."""
import argparse
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from architecture85 import build,extra_names,cache_for,genx
from core85 import *
from data45 import START_SHA,STOI
import core82
import train82
import train79
import trainx
from sample30 import decode

STEPS=(0,250,500,1000,1500,2000)

def arm_seed():
    train82.seed(SEED)
    torch.set_num_threads(1)

def dataset():
    core82.OUT=OUT
    rows=core82.rows(20000)
    tape,lock=core82.tape(20000,SEED)
    return rows,tape,lock

def bind(stage):
    trainx.OUT=OUT
    trainx.bind()
    trainx.sample_gpu(f"{stage}:start")

def benchmark(card,canon_only=False):
    import traceback
    from validation85 import check,differences
    bind("benchmark")
    rows,tape,_=dataset()
    prompt=read(OUT/"manifests/benchmark_source_requests.json")
    g=genx.Grammar(STOI)
    methods=[m for m in METHODS if AUTH["training_cards"][m]==card]
    if card==6:
        methods=["MLE",*methods]
    if canon_only:
        assert card==6
        methods=["Canon"]
    actual={}
    for arm in methods:
        cpu=read(OUT/"manifests"/("cpu_check_Canon_final.json" if canon_only else f"cpu_check_{arm}.json"))
        if cpu["status"]!="PASS":
            actual[arm]=dict(status="ENGINEERING BLOCKED",reason="CPU validation did not pass")
            continue
        try:
            arm_seed()
            s=check(arm,"cuda",None)
            m=build(arm).cuda().train()
            arm_seed()
            opt=train79.opt_for(m)
            torch.cuda.reset_peak_memory_stats()
            results=[]
            for i in range(12):
                trainx.budget()
                results.append(train79.update(m,opt,[rows[int(j)] for j in tape[i]]))
            with torch.inference_mode():
                m.eval()
                decode_times={}
                for mode in ("C2","C0"):
                    trainx.budget()
                    start=time.monotonic()
                    tokens,details,timing=decode(cache_for(m.base),g,prompt,prompt[0]["rng"],mode)
                    assert len(tokens)==20 and all(len(x)==415 for x in tokens)
                    decode_times[mode]=dict(timing=timing,wall_s=time.monotonic()-start)
            peak=torch.cuda.max_memory_allocated()
            del m,opt
            torch.cuda.empty_cache()
            actual[arm]=dict(status="PASS",engineering=s,update_rows=results[4:],first_measured_rows=results[:4],
                 update_wall_p90=float(np.quantile([r["step_wall_s"] for r in results[4:]],.9)),
                 event_p90=float(np.quantile([r["gpu_event_s"] for r in results[4:]],.9)),decode=decode_times,peak_allocated=peak)
        except (AssertionError,RuntimeError,ValueError) as e:
            actual[arm]=dict(status="ENGINEERING BLOCKED",reason=repr(e),trace=traceback.format_exc())
        dump(OUT/"manifests"/("benchmark_Canon_final.json" if canon_only else f"benchmark_gpu{card}.json"),dict(card=card,torch=str(torch.__version__),cuda=torch.version.cuda,arms=actual))
        print("BENCH",card,arm,actual[arm]["status"],actual[arm].get("update_wall_p90"),flush=True)
    trainx.sample_gpu("benchmark:end")

def save(path,model,arm,stats,optimizer=None):
    tmp=path.with_suffix(".partial")
    pack=dict(model=model.state_dict(),arm=arm,step=stats["step"],seed=SEED,source_sha256=START_SHA,statistics=stats)
    if optimizer is not None:
        pack.update(optimizer=optimizer.state_dict(),cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state())
    torch.save(pack,tmp)
    tmp.replace(path)

def status(arm):
    card=AUTH["training_cards"][arm]
    return read(OUT/"manifests"/f"benchmark_gpu{card}.json")["arms"][arm]["status"]

def train(arm):
    bind(arm)
    assert int(os.environ["P85_CARD"])==AUTH["training_cards"][arm]
    plan=read(OUT/"configs/compute_lock.json")
    assert arm in plan["arms"]
    rows,tape,lock=dataset()
    v=read(Path(read(OUT/"manifests/input_identity.json")["validation_path"]))
    r=OUT/"training"/arm
    r.mkdir(parents=True,exist_ok=True)
    if (r/"done.json").exists():
        return
    arm_seed()
    m=build(arm).cuda().train()
    opt=train79.opt_for(m)
    arm_seed()
    torch.cuda.reset_peak_memory_stats()
    names=extra_names(m)
    before={k:p.detach().cpu().clone() for k,p in m.named_parameters() if k in names}
    wall=time.monotonic()
    resume=r/"resume.pt"
    if resume.exists():
        p=torch.load(resume,weights_only=True,map_location="cpu")
        assert (p["arm"],p["seed"],p["source_sha256"])==(arm,SEED,START_SHA)
        m.load_state_dict(p["model"],strict=True)
        opt.load_state_dict(p["optimizer"])
        torch.set_rng_state(p["cpu_rng"])
        torch.cuda.set_rng_state(p["cuda_rng"])
        prefix=p["step"]
        totals=p["statistics"]["totals"].copy()
        del p
        orphan=r/"interrupted"/str(time.time_ns())
        lines=(r/"updates.jsonl").read_text().splitlines()
        if len(lines)>prefix:
            orphan.mkdir(parents=True,exist_ok=True)
            (orphan/"updates_tail.jsonl").write_text("\n".join(lines[prefix:])+"\n")
            (r/"updates.jsonl").write_text("\n".join(lines[:prefix])+("\n" if prefix else ""))
        for stem in ("step_0",*(f"step_{n}" for n in STEPS if n>prefix),"tokens","clock"):
            meta=r/f"{stem}.json"
            if meta.exists() and read(meta)["step"]>prefix:
                orphan.mkdir(parents=True,exist_ok=True)
                for suffix in (".pt",".json"):
                    f=r/f"{stem}{suffix}"
                    f.rename(orphan/f.name)
    else:
        prefix=0
        totals=dict(gpu_event_s=0.,step_wall_s=0.,tokens=0,auxiliary_tokens=0,exposures=0)
        rec=dict(step=0,totals=totals.copy(),validation=train82.validate(m,v),snapshot_wall_s=0.)
        save(r/"step_0.pt",m,arm,rec)
        dump(r/"step_0.json",rec)
        (r/"updates.jsonl").touch()
        save(resume,m,arm,rec,opt)
    for i in range(prefix+1,plan["max_updates"]+1):
        trainx.budget()
        old=totals["gpu_event_s"]
        batch=[rows[int(j)] for j in tape[i-1]]
        record=train79.update(m,opt,batch)
        assert record["tokens"]==sum(len(q["ids"])-1 for q in batch)
        for k in ("gpu_event_s","step_wall_s","tokens","auxiliary_tokens"):
            totals[k]+=record[k]
        totals["exposures"]+=len(batch)
        record.update(step=i,totals=totals.copy(),snapshot_wall_s=time.monotonic()-wall)
        trainx.line(r/"updates.jsonl",record)
        whenever=[]
        if i==lock["step"]:
            assert totals["tokens"]==2_000_000
            whenever.append("tokens")
        if old<plan["clock_s"]<=totals["gpu_event_s"]:
            whenever.append("clock")
        if i in STEPS or i==plan["max_updates"]:
            whenever.append(f"step_{i}")
        if whenever:
            record["validation"]=train82.validate(m,v)
            for stem in whenever:
                save(r/f"{stem}.pt",m,arm,record)
                dump(r/f"{stem}.json",record)
            if i in STEPS:
                save(resume,m,arm,record,opt)
                trainx.sample_gpu(f"{arm}:{i}")
            print("TRAIN",arm,i,whenever,round(totals["gpu_event_s"],3),record["validation"]["nll"],flush=True)
    assert (r/"tokens.pt").exists() and (r/"clock.pt").exists()
    after=dict(m.named_parameters())
    drift={k:float((after[k].detach().cpu()-p).norm()) for k,p in before.items()}
    pcount=sum(p.numel() for p in m.parameters())
    result=dict(method=arm,train_seed=SEED,parameters=pcount,trainable=sum(p.numel() for p in m.parameters() if p.requires_grad),
        new_parameters=sum(after[k].numel() for k in names),added_names=names,delta_norm=drift,totals=totals,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        wall_s=time.monotonic()-wall,step=plan["max_updates"],card=int(os.environ["P85_CARD"]))
    dump(r/"done.json",result)
    trainx.sample_gpu(f"{arm}:end")

def settle():
    assert not (OUT/"configs/compute_lock.json").exists()
    by={i:read(OUT/"manifests"/f"benchmark_gpu{i}.json") for i in (0,6)}
    assert by[0]["torch"]==by[6]["torch"] and by[0]["cuda"]==by[6]["cuda"]
    good={m:by[AUTH["training_cards"][m]]["arms"][m] for m in METHODS}
    arms=[m for m in METHODS if good[m]["status"]=="PASS"]
    assert {"MLE","K2"}<=set(arms),good
    assert by[6]["arms"]["MLE"]["status"]=="PASS"
    stats={m:math.ceil(140+max(.09,1.85*good[m]["update_wall_p90"])*2000) for m in arms}
    held=sum(x["wall_s"] for x in read(OUT/"logs/gpu_budget.json"))
    c2=max(4.5,1.55*max(good[m]["decode"]["C2"]["wall_s"] for m in arms))
    c0=max(4.5,1.55*max(good[m]["decode"]["C0"]["wall_s"] for m in arms))
    dev_n,test_n=100,500
    forecast=lambda count: held+sum(stats.values())+4*140+(1+5*len(arms))*((dev_n//20)*c2+16)+(3*len(arms)+2)*((test_n//20)*c2+16)+((4+1)*((count//20)*c0+16) if count else 0)+300
    sizes=(160,100,0)
    c0_n=next((c for c in sizes if forecast(c)<AUTH["max_gpu_seconds"]-300),None)
    if c0_n is None:
        raise TimeoutError("The measured forecast cannot fit the prioritized C2 comparison")
    plan=dict(arms=arms,engineering_blocked=[m for m in METHODS if m not in arms],max_updates=2000,train_caps_s=stats,
        clock_s=60,main_tokens=2_000_000,c2_batch_reserve_s=c2,c0_batch_reserve_s=c0,dev_n=dev_n,test_n=test_n,
        c0_n=c0_n,max_gpu_seconds=AUTH["max_gpu_seconds"],forecast_gpu_s=forecast(c0_n),benchmark_spent_s=held)
    dump(OUT/"configs/compute_lock.json",plan)
    f=OUT/"manifests/compute_freeze.sha256"
    paths=[OUT/"configs/compute_lock.json",OUT/"configs/authorization.json",OUT/"reports/P85_protocol.md",
           OUT/"manifests/input_identity.json",*(OUT/"manifests"/f"benchmark_gpu{i}.json" for i in (0,6)),
           *(OUT/"manifests"/f"{i}_source_requests.json" for i in ("dev","test","benchmark"))]
    f.write_text("".join(f"{sha(p)}  {p.relative_to(OUT)}\n" for p in paths))
    print(plan,flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("train","benchmark","benchmark_canon","settle"))
    parser.add_argument("arm",nargs="?")
    p=parser.parse_args()
    if p.stage in ("benchmark","benchmark_canon"):
        benchmark(int(os.environ["P85_CARD"]),p.stage=="benchmark_canon")
    elif p.stage=="train":
        train(p.arm)
    else:
        settle()
