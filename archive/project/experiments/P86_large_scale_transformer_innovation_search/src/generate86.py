"""Resume a frozen request panel using current-weight causal KV decoding."""
import argparse
import os
import time

import torch
from architecture86 import build,cache_for,genx
from data45 import START_SHA, STOI
from core86 import *
from sample30 import decode, package
import trainx

@torch.inference_mode()
def model_for(c, disable=False):
    p=Path(c["path"])
    assert sha(p)==c["sha256"]
    m=build("MLE" if c["method"]=="Frozen" else c["method"]).eval()
    if c["method"]!="Frozen":
        obj=torch.load(p,map_location="cpu",weights_only=True)
        assert (obj["arm"],obj["step"],obj["seed"],obj["source_sha256"])==(c["method"],c["step"],SEED,START_SHA)
        m.load_state_dict(obj["model"],strict=True)
    else:
        assert c["sha256"]==START_SHA
    if disable:
        m.base.enabled=False
    return m.base.cuda().eval()

@torch.inference_mode()
def batch(model,grammar,rows,phase,key,c,mode):
    begin,end=(torch.cuda.Event(enable_timing=True) for _ in range(2))
    t0=time.monotonic()
    begin.record()
    cache=cache_for(model)
    with genx.temperature(c["temperature"]):
        ids,detail,timing=decode(cache,grammar,rows,rows[0]["rng"],mode)
    end.record()
    end.synchronize()
    kv=sum(x.numel()*x.element_size() for kv in cache.storage.values() for x in kv)
    local=sum(v.numel()*v.element_size() for s in getattr(cache,"locals",{}).values() for v in s.values())
    local+=sum(v.numel()*v.element_size() for v in getattr(cache,"secondary",{}).values())
    meta=dict(id=f"P86:{phase}:{key}:{rows[0]['batch_id']}",rng=rows[0]["rng"],requests=rows,task="eform",train_seed=c["training_seed"])
    records=list(package(meta,mode,ids,detail,grammar,c["sha256"],f"P86:{phase}:{key}"))
    for r,q in zip(records,rows,strict=True):
        r.update(sample_id=f"P86:{phase}:{key}:{q['candidate_id']:04d}",request_id=q["request_id"],batch_id=q["batch_id"],
            crystal_group=q["crystal_group"],checkpoint_sha=c["sha256"],case=key,temperature=c["temperature"])
    timing.update(gpu_event_s=begin.elapsed_time(end)/1000,held_segment_s=time.monotonic()-t0,kv_bytes=kv,additional_cache_bytes=local)
    return dict(records=records,timing=timing,weight_sha=c["sha256"])

def run(phase):
    from validation86 import differences
    trainx.OUT=OUT
    trainx.bind()
    trainx.sample_gpu(f"{phase}:start")
    card=int(os.environ["P86_CARD"])
    g=genx.Grammar(STOI)
    rs=roster(phase)
    kind=read(OUT/phase/"configs/execution_lock.json")["mode"]
    assert (genx.p16.PLAN["t"],genx.p16.PLAN["k"],genx.p16.PLAN["p"],genx.p16.PLAN["horizon"])==(.9,50,.9,415)
    for name,c in manifest(phase).items():
        if c["card"]!=card:
            continue
        root=OUT/phase/"generation"/name
        stop=root/"done.json"
        if stop.exists():
            assert read(stop)["count"]==len(rs) and read(stop)["weight_sha"]==c["sha256"]
            continue
        trainx.budget()
        wall=time.monotonic()
        model=model_for(c,c.get("disabled",False))
        x,p,s=genx.p16.p15.inputs(rs[:2],g)
        rnd=torch.Generator(device=x.device).manual_seed(850242)
        x=torch.cat((x,torch.randint(len(STOI),(len(x),31),device=x.device,generator=rnd)),1)
        parity,_=differences(model,x,p,s)
        if parity>1e-4:
            raise ArithmeticError(f"{name} has incompatible trained KV max abs {parity}")
        times=[]
        torch.cuda.reset_peak_memory_stats()
        for i in range(0,len(rs),20):
            trainx.budget()
            f=root/f"block_{i:03d}.json"
            part=rs[i:i+20]
            if f.exists():
                d=read(f)
                assert d["weight_sha"]==c["sha256"] and [q["request_id"] for q in d["records"]]==[p["request_id"] for p in part]
            else:
                d=batch(model,g,part,phase,name,c,kind)
                dump(f,d)
            times.append(d["timing"])
            print(phase,name,i+20,len(rs),round(d["timing"]["held_segment_s"],3),flush=True)
        dump(stop,dict(count=len(rs),weight_sha=c["sha256"],times=times,card=card,kv_max_abs=parity,wall_s=time.monotonic()-wall,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved()))
        del model
        torch.cuda.empty_cache()
    trainx.sample_gpu(f"{phase}:end")

if __name__=="__main__":
    import sys
    run(sys.argv[1])
