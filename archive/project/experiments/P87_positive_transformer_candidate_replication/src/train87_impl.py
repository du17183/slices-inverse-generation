"""Train one arm, with exact main-token and first CUDA-clock crossing snapshots."""
import argparse
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from architecture86 import build,extra_names,cache_for,genx,aux_metrics,training_stage
from core86 import *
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

def benchmark(card,only):
    import traceback
    from validation86 import check,differences,data
    bind("benchmark")
    rows,tape,_=dataset()
    prompt=read(OUT/"manifests/benchmark_source_requests.json")
    g=genx.Grammar(STOI)
    methods=only or [m for m in METHODS if AUTH["training_cards"][m]==card]
    actual={}
    for arm in methods:
        cpu=read(OUT/"manifests"/f"cpu_check_{arm}.json")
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
                training_stage(m,i+1,2000)
                results.append(checked_update(m,opt,[rows[int(j)] for j in tape[i]]))
            with torch.inference_mode():
                m.eval()
                decode_times={}
                for mode in ("C2","C0"):
                    trainx.budget()
                    start=time.monotonic()
                    tokens,details,timing=decode(cache_for(m.base),g,prompt,prompt[0]["rng"],mode)
                    assert len(tokens)==20 and all(len(x)==415 for x in tokens)
                    decode_times[mode]=dict(timing=timing,wall_s=time.monotonic()-start)
            with torch.inference_mode():
                x,_,prop,sym=data("cuda")
                rnd=torch.Generator(device="cuda").manual_seed(867234)
                t=torch.cat((x[:1],torch.randint(len(STOI),(1,394),generator=rnd,device="cuda")),dim=-1)
                long_kv,_=differences(m.base,t,prop[:1],sym[:1])
                assert long_kv<=1e-4,long_kv
            peak=torch.cuda.max_memory_allocated()
            del m,opt
            torch.cuda.empty_cache()
            actual[arm]=dict(status="PASS",engineering=dict(s,full_415_token_kv_max_abs=long_kv),update_rows=results[4:],first_measured_rows=results[:4],
                 update_wall_p90=float(np.quantile([r["step_wall_s"] for r in results[4:]],.9)),
                 event_p90=float(np.quantile([r["gpu_event_s"] for r in results[4:]],.9)),decode=decode_times,peak_allocated=peak)
        except (AssertionError,RuntimeError,ValueError) as e:
            actual[arm]=dict(status="ENGINEERING BLOCKED",reason=repr(e),trace=traceback.format_exc())
        dump(OUT/"manifests"/f"benchmark_gpu{card}_{arm}.json",dict(card=card,torch=str(torch.__version__),cuda=torch.version.cuda,arms=actual))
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
    assert int(os.environ["P86_CARD"])==AUTH["training_cards"][arm]
    plan=read(OUT/"configs/compute_lock.json")
    assert arm in plan["arms"]
    rows,tape,lock=dataset()
    v=read(Path(read(OUT/"manifests/input_identity.json")["validation_path"]))
    adaptive=arm=="AdaMTP"
    from common87 import ROOT,LOCK
    lock_file=read(OUT/"configs"/"train_runs"/f"{arm}.json")
    assert (lock_file["seed"],lock_file["arm"],lock_file["card"],lock_file["tape_sha256"]) == (SEED,arm,int(os.environ["P86_CARD"]),lock["tape_sha256"])
    lease_start=float(os.environ["P87_LEASE_START_EPOCH"])
    calibration=float(LOCK["calibration"]["reference_hold_s"])
    offsets={"full60":60., "full120":120.}
    if adaptive:
        offsets={stem:target-calibration for stem,target in offsets.items()}
        offsets.update({f"amort{t}":t-calibration/LOCK["calibration"]["amortization_seeds"] for t in (60,120)})
        offsets.update({f"shared{t}":float(t) for t in (60,120)})
    elapsed=lambda:time.time()-lease_start
    end_updates=plan["max_updates"]-(50 if adaptive else 0)
    depths=None
    if adaptive:
        p=OUT/"manifests/adam_depths.npy"
        assert sha(p)==read(p.with_name("adam_entropy.json"))["depth_sha256"]
        depths=np.load(p,mmap_mode="r",allow_pickle=False)
        assert depths.shape==(20000,415)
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
        for stem in ("step_0",*(f"step_{n}" for n in STEPS if n>prefix),"tokens","clock","clock120"):
            meta=r/f"{stem}.json"
            if meta.exists() and read(meta)["step"]>prefix:
                orphan.mkdir(parents=True,exist_ok=True)
                for suffix in (".pt",".json"):
                    f=r/f"{stem}{suffix}"
                    f.rename(orphan/f.name)
    else:
        prefix=0
        totals=dict(gpu_event_s=0.,step_wall_s=0.,tokens=0,auxiliary_tokens=0,exposures=0)
        if adaptive:
            m.warm_only=True
            m.eval()
            for j in range(50):
                trainx.budget()
                training_stage(m,j+1,50)
                warm=checked_update(m,opt,[rows[int(k)] for k in tape[j]])
                for label in ("gpu_event_s","step_wall_s","auxiliary_tokens"):
                    totals[label]+=warm[label]
                trainx.line(r/"warmup.jsonl",dict(warm,auxiliary_update=j+1,active_main_tokens=0))
            m.warm_only=False
            m.train()
            assert totals["gpu_event_s"]<60.
        rec=dict(step=0,totals=totals.copy(),validation=train82.validate(m,v),snapshot_wall_s=0.,lease_elapsed_s=elapsed())
        save(r/"step_0.pt",m,arm,rec)
        dump(r/"step_0.json",rec)
        (r/"updates.jsonl").touch()
        save(resume,m,arm,rec,opt)
    for i in range(prefix+1,end_updates+1):
        trainx.budget()
        old=totals["gpu_event_s"]
        batch=[rows[int(j)] for j in tape[i-1]]
        mask=None
        if adaptive:
            width=max(len(v["ids"])-1 for v in batch)
            mask=torch.from_numpy(np.asarray(depths[tape[i-1],:width],dtype=np.int64)).cuda()
        training_stage(m,i,end_updates,mask)
        record=checked_update(m,opt,batch)
        assert record["tokens"]==sum(len(q["ids"])-1 for q in batch)
        for k in ("gpu_event_s","step_wall_s","tokens","auxiliary_tokens"):
            totals[k]+=record[k]
        totals["exposures"]+=len(batch)
        record.update(step=i,totals=totals.copy(),snapshot_wall_s=time.monotonic()-wall,lease_elapsed_s=elapsed())
        trainx.line(r/"updates.jsonl",record)
        whenever=[]
        if i==lock["step"]:
            assert totals["tokens"]==2_000_000
            whenever.append("tokens")
        if old<plan["clock_s"]<=totals["gpu_event_s"]:
            whenever.append("clock")
        if old<2*plan["clock_s"]<=totals["gpu_event_s"]:
            whenever.append("clock120")
        if i in STEPS or i==end_updates:
            whenever.append(f"step_{i}")
        timed=[]
        if prefix==0:
            for stem,bound in offsets.items():
                if 0 <= bound-record["lease_elapsed_s"] <= LOCK["full_clock_tolerance_s"] and not (r/f"{stem}.json").exists():
                    timed.append(stem)
        if whenever or timed:
            if whenever:
                record["validation"]=train82.validate(m,v)
            for stem in (*whenever,*timed):
                save(r/f"{stem}.pt",m,arm,record)
                dump(r/f"{stem}.json",record)
            if i in STEPS:
                save(resume,m,arm,record,opt)
                trainx.sample_gpu(f"{arm}:{i}")
            print("TRAIN",arm,i,whenever+timed,round(totals["gpu_event_s"],3),round(record["lease_elapsed_s"],3),record.get("validation",{}).get("nll"),flush=True)
    assert (r/"tokens.pt").exists()
    if not (r/"clock.pt").exists():
        trainx.line(OUT/"logs/budget_unreached.jsonl",dict(arm=arm,threshold_s=60,actual_s=totals["gpu_event_s"]))
    after=dict(m.named_parameters())
    drift={k:float((after[k].detach().cpu()-p).norm()) for k,p in before.items()}
    pcount=sum(p.numel() for p in m.parameters())
    result=dict(method=arm,train_seed=SEED,parameters=pcount,trainable=sum(p.numel() for p in m.parameters() if p.requires_grad),
        new_parameters=sum(after[k].numel() for k in names),added_names=names,delta_norm=drift,totals=totals,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        wall_s=time.monotonic()-wall,lease_elapsed_s=elapsed(),full_timing_resumed=(prefix>0),full_bounds=offsets,step=end_updates,auxiliary_warmup_updates=50 if adaptive else 0,card=int(os.environ["P86_CARD"]))
    dump(r/"done.json",result)
    trainx.sample_gpu(f"{arm}:end")

def checked_update(m,opt,batch):
    from train79 import unpack
    start=time.perf_counter()
    x,y,p,s,swap=unpack(batch)
    opt.zero_grad(set_to_none=True)
    a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    a.record()
    with torch.autocast("cuda",dtype=torch.bfloat16):
        total,parts,extra=aux_metrics(m,x,y,p,s,swap)
    if not torch.isfinite(total):
        raise FloatingPointError("Nonfinite objective")
    total.backward()
    grad=torch.nn.utils.clip_grad_norm_([v for v in m.parameters() if v.requires_grad],1,error_if_nonfinite=True)
    opt.step()
    b.record()
    b.synchronize()
    return dict(total=float(total.detach()),generation=float(parts[0].detach()),auxiliary=float(parts[1].detach()) if len(parts)>1 else None,
        gradient_norm=float(grad),gpu_event_s=a.elapsed_time(b)/1000,step_wall_s=time.perf_counter()-start,
        tokens=int(y.ne(-100).sum()),auxiliary_tokens=extra,model_calls=1,backward_calls=1)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("train","benchmark"))
    parser.add_argument("arm",nargs="?")
    p=parser.parse_args()
    if p.stage=="benchmark":
        benchmark(int(os.environ["P86_CARD"]),p.arm.split(",") if p.arm else None)
    else:
        train(p.arm)
