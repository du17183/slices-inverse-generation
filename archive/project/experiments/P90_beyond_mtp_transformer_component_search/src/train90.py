"""P90 resumable optimizer steps with actual token, CUDA and held-budget checkpoints."""
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from architecture86 import build as historical, aux_metrics
from common90 import *
from data45 import START_SHA
import core82
import train79
import train82
import trainx

def build(arm):
    if arm in ("MLE","K2"):
        return historical(arm)
    from models90 import build
    return build(arm)

def save(path,data):
    tmp=path.with_suffix(".partial")
    torch.save(data,tmp)
    tmp.replace(path)

def update(m,opt,source):
    if hasattr(m.base,"router_losses"):
        m.base.router_losses.clear()
        m.base.train_metrics.clear()
    start=time.perf_counter()
    x,y,p,s,swap=train79.unpack(source)
    opt.zero_grad(set_to_none=True)
    events=(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True))
    events[0].record()
    with torch.autocast("cuda",dtype=torch.bfloat16):
        loss,parts,auxn=aux_metrics(m,x,y,p,s,swap)
        rates=getattr(m.base,"router_losses",[])
        if rates:
            loss=loss+.01*torch.stack(rates).mean()
    assert torch.isfinite(loss).item()
    loss.backward()
    g=torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True)
    opt.step()
    events[1].record()
    events[1].synchronize()
    metrics=getattr(m.base,"train_metrics",[])
    return dict(tokens=int(y.ne(-100).sum()),aux_tokens=auxn,nll=float(parts[0].detach()),loss=float(loss.detach()),
        gpu_event_s=events[0].elapsed_time(events[1])/1000,update_s=time.perf_counter()-start,grad_norm=float(g),
        route=[{k:v.detach().tolist() for k,v in detail.items()} for detail in metrics])

def run(arm):
    assert arm in ARMS and int(os.environ["P86_CARD"])==CARDS[arm]
    verify(D/"protocol.sha256")
    verify(D/"data_freeze.sha256")
    if arm not in ("MLE","K2"):
        verify(D/"components_source.sha256")
        assert read(D/"cpu"/f"{arm}.json")["status"]=="PASS"
    else:
        assert read(D/"base_architecture_audit.json")["total"]==51370496
    core82.OUT=ROOT
    samples=core82.rows(20000)
    tape,lock=core82.tape(20000,SEED)
    validation=read(Path(read(D/"input_identity.json")["validation_path"]))
    trainx.OUT=ROOT
    trainx.bind()
    trainx.sample_gpu(f"{arm}:start")
    lease_start=float(os.environ["P90_LEASE_START_EPOCH"])
    elapsed=lambda: time.time()-lease_start
    output=ROOT/"training"/arm
    output.mkdir(exist_ok=True,parents=True)
    assert not (output/"done.json").exists()
    track=output/"updates.jsonl"
    resume=output/"resume.pt"
    torch.set_num_threads(1)
    train82.seed(SEED)
    trial=build(arm).cuda().train()
    probe=train79.opt_for(trial)
    train82.seed(SEED)
    trained=[]
    if not resume.exists():
        for idx in range(12):
            trainx.budget()
            records=[samples[int(j)] for j in tape[idx]]
            trained.append(update(trial,probe,records))
        dump(output/"gpu_probe.json",dict(n=12,median_update_cuda_s=float(np.median([v["gpu_event_s"] for v in trained[4:]])),
                                         max_vram_bytes=torch.cuda.max_memory_allocated(),updates=trained))
    del trial,probe
    torch.cuda.empty_cache()
    train82.seed(SEED)
    model=build(arm).cuda().train()
    opt=train79.opt_for(model)
    train82.seed(SEED)
    torch.cuda.reset_peak_memory_stats()
    totals=dict(tokens=0,aux_tokens=0,gpu_event_s=0.,update_s=0.,exposures=0)
    done=0
    def snapshot(stem,record,resumable=False):
        obj=dict(model=model.state_dict(),arm=arm,step=record["step"],seed=SEED,source_sha256=START_SHA,statistics=record)
        save(output/f"{stem}.pt",obj)
        dump(output/f"{stem}.json",record)
        if resumable:
            save(resume,obj|dict(optimizer=opt.state_dict(),cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state()))
    if resume.exists():
        obj=torch.load(resume,weights_only=True,map_location="cpu")
        assert (obj["seed"],obj["arm"],obj["source_sha256"])==(SEED,arm,START_SHA)
        model.load_state_dict(obj["model"],strict=True)
        opt.load_state_dict(obj["optimizer"])
        torch.set_rng_state(obj["cpu_rng"])
        torch.cuda.set_rng_state(obj["cuda_rng"])
        done=obj["step"]
        totals=obj["statistics"]["totals"].copy()
        saved=track.read_text().splitlines() if track.exists() else []
        assert len(saved)>=done
        if len(saved)>done:
            p=output/"interrupted"/str(time.time_ns())
            p.mkdir(parents=True)
            (p/"updates_tail.jsonl").write_text("\n".join(saved[done:])+"\n")
            track.write_text("\n".join(saved[:done])+("\n" if done else ""))
        del obj
    else:
        snapshot("step_0",dict(step=0,totals=totals.copy(),wall_elapsed_s=0.,validation=train82.validate(model,validation)),True)
    run_start=time.monotonic()
    begin=done
    for step in range(done+1,C["max_updates"]+1):
        trainx.budget()
        x=update(model,opt,[samples[int(j)] for j in tape[step-1]])
        old=totals["gpu_event_s"]
        for k in ("tokens","aux_tokens","gpu_event_s","update_s"):
            totals[k]+=x[k]
        totals["exposures"]+=32
        x.update(step=step,totals=totals.copy(),wall_elapsed_s=elapsed())
        trainx.line(track,x)
        current=[]
        if step==lock["step"]:
            assert totals["tokens"]==lock["tokens"]==2_000_000
            current.append("tokens")
        if old<60<=totals["gpu_event_s"]:
            current.append("clock60")
        if begin==0 and 0<=120-x["wall_elapsed_s"]<=3.0 and not (output/"full120.json").exists():
            current.append("full120")
        named=step in C["steps"]
        if current or named:
            payload=dict(x)
            if named:
                payload["validation"]=train82.validate(model,validation)
                current.append(f"step_{step}")
            for key in current:
                meta_path=output/f"{key}.json"
                if meta_path.exists() and read(meta_path)["step"]!=step:
                    old=output/"interrupted"/f"snapshot-{key}-{time.time_ns()}"
                    old.mkdir(parents=True)
                    meta_path.rename(old/meta_path.name)
                    out_pt=output/f"{key}.pt"
                    out_pt.rename(old/out_pt.name)
                snapshot(key,payload,key==f"step_{step}")
            print("TRAIN",arm,step,current,round(totals["gpu_event_s"],3),flush=True)
    assert (output/"tokens.pt").exists()
    total=sum(p.numel() for p in model.parameters())
    active=total
    if hasattr(model.base,"active_parameters"):
        active=model.base.active_parameters(total)
    result=dict(method=arm,seed=SEED,step=C["max_updates"],totals=totals,parameters=total,
          typical_active_parameters=active,max_allocated_bytes=torch.cuda.max_memory_allocated(),
          max_reserved_bytes=torch.cuda.max_memory_reserved(),lease_elapsed_s=elapsed(),
          training_segment_wall_s=time.monotonic()-run_start,resumed_from=begin,physical_card=int(os.environ["P86_CARD"]))
    dump(output/"done.json",result)
    trainx.sample_gpu(f"{arm}:end")

if __name__=="__main__":
    import sys
    run(sys.argv[1])
