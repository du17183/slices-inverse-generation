"""Complete read-only timing of individual decode paths and cold JIT compilation."""
import json
import os
from pathlib import Path
import socket
import time

import torch

import run_gpu
from contracts import CASES, conditions, save_json
from memory import Adapter, Event, NodeMemory
from model_cache import Engine, GrammarTrack, conditioned_step, load_model, readout
from recurrence import projection
from triton_core import _scan

BASE = Path(__file__).resolve().parent
OUT = BASE / "supplemental"


def compile_only(adapter):
    cache = Path(os.environ["TRITON_CACHE_DIR"])
    if any(cache.iterdir()):
        raise RuntimeError("Compilation timing requires an empty stage-local cache")
    data=[]
    # First invocation can include driver codegen setup. Kernel invocation is not timed here.
    for name,q in (("FP32",False),("BF16",True)):
        for T in (1,32,64,128,256,415,512):
            h=torch.full((1,T,128),0.125,device="cuda")
            x,a,dt,b,c=projection(adapter.core,h,q)
            start=adapter.initial(h)
            y=torch.empty_like(x,dtype=torch.float32)
            end=torch.empty_like(start)
            torch.cuda.synchronize()
            t0=time.perf_counter()
            _scan.warmup(x,a,dt,b,c,start,y,end,T,4,32,16,512,grid=(4,),enable_fp_fusion=False)
            seconds=time.perf_counter()-t0
            # Compile-only measurement above; run compiled kernel separately below.
            torch.cuda.synchronize()
            t1=time.perf_counter()
            adapter.backend(x,a,dt,b,c,start)
            torch.cuda.synchronize()
            data.append(dict(length=T,input=name,compile_only_s=seconds,first_launch_s=time.perf_counter()-t1))
            save_json(OUT/"jit_compile_only.json",data)


def increment_components(eng):
    a=eng.adapter
    for T in (32,64,128,256,415,512):
        z=torch.full((1,T,128),0.125,device="cuda")
        y,state=a.core_sequence(z,a.initial(z))
        h=torch.full((512,),0.125,device="cuda")
        mem=NodeMemory(z,slots=20)
        for i in range(8):
            mem.write(i,z[0,i],i+1,"Si")
        write=Event("NODE",T,9,8,-1,"Si")
        read=Event("U",T,8,-1,3)
        run_gpu.guard()
        run_gpu.measure(f"component_decode_{T}",{
            "original_lm_head_on_frozen_hidden":lambda:readout(eng.model,h[None]),
            "p56_ssm":lambda:a.incremental(h,read,state,mem,"ssm"),
            "ssm_node_write_no_retrieval":lambda:a.incremental(h,write,state,mem.clone(),"memory"),
            "ssm_grammar_retrieval_on_preseeded_bank":lambda:a.incremental(h,read,state,mem,"retrieval"),
            "complete_at_node":lambda:a.incremental(h,write,state,mem.clone(),"complete"),
            "complete_at_u":lambda:a.incremental(h,read,state,mem,"complete")},
            1, T in (128,512), True)


def real_long_endpoints(eng,off,case):
    x=case["tokens"]
    _,es=eng.tracker.parse(x)
    declared={e.write:e.position for e in es if e.write>=0}
    # Best supported actual U distance is chosen by input coverage only.
    u=max((e for e in es if e.query>=0),key=lambda e:e.position-declared[e.query])
    if u.position-declared[u.query] <= 256:
        raise ValueError("Fixed long-reference fixture lost its >256-token span")
    p,s=conditions(case,"cuda")
    first_node=next(e for e in es if e.write>=0)
    for name,e in (("real_node_declaration",first_node),("real_long_reference_u",u)):
        enabled=eng.prefill("timing",x[:e.position],p,s)[0]
        disabled=off.prefill("timing",x[:e.position],p,s)[0]
        out=run_gpu.measure(name,{"cached_baseline":lambda:off.step(disabled,x[e.position]),
                                  "ga_srm":lambda:eng.step(enabled,x[e.position])},1,True,True)
        save_json(OUT/(name+".json"),dict(id=case["id"],pos=e.position,
             declaration_lag=e.position-declared[e.query] if e.query>=0 else None, node=e.query, stats=out))


def main():
    if socket.gethostname()!="compute-2" or os.environ.get("P57_PHYSICAL") not in ("0","5"):
        raise RuntimeError("Unexpected host or card")
    run_gpu.OUT = OUT
    run_gpu.guard()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(560042)
    a=Adapter("cuda").eval().to("cuda")
    a.alpha.fill_(1.)
    compile_only(a)
    tracker=GrammarTrack()
    eng=Engine(load_model("cuda"),a,tracker)
    off=Engine(eng.model,None,tracker,False)
    cases=json.loads(CASES.read_text())
    increment_components(eng)
    real_long_endpoints(eng,off,cases["long_reference"])
    run_gpu.guard()
    save_json(OUT/"completion.json",dict(status="PASS",exact_profiler_groups="128,512,real U,real node",sampled_tokens=0))


if __name__=="__main__":
    with torch.inference_mode():
        main()
