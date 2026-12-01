"""Repeatable CUDA operator profile on fixed teacher prefixes and selected weights."""
from contextlib import ExitStack
from pathlib import Path
import os
import time
import traceback

import torch
from torch.profiler import profile, ProfilerActivity, record_function

from common91 import ROOT,D,SEED,bind_core,read,dump,sha,core86
from data45 import START_SHA,batch
from models91 import build
import trainx

INTEREST=("MLE","DenseExperts","DenseWide","SwitchMass","SharedResidual","CausalSoft","QKNormLate","TalkPostLate")


def tag(module,name,stack):
    active=[]
    def start(mod,input):
        x=record_function(name)
        x.__enter__()
        active.append(x)
    def end(mod,input,output):
        active.pop().__exit__(None,None,None)
    for handle in (module.register_forward_pre_hook(start),module.register_forward_hook(end)):
        stack.callback(handle.remove)


def one(arm,conf):
    p=Path(conf["path"])
    assert sha(p)==conf["sha256"]
    method=conf["method"]
    m=build("MLE" if method=="Frozen" else method)
    if method!="Frozen":
        state=torch.load(p,weights_only=True,map_location="cpu")
        assert (state["arm"],state["step"],state["seed"],state["source_sha256"])==(method,conf["step"],SEED,START_SHA)
        m.load_state_dict(state["model"],strict=True)
    net=m.base.cuda().eval()
    data=read(Path(read(D/"input_identity.json")["validation_path"]))[:8]
    xx,yy,_,p,s,_=batch(data)
    x,y,p,s=xx[:,:96].cuda(),yy[:,:96].cuda(),p.cuda(),s.cuda()
    with torch.inference_mode(),ExitStack() as hooks:
        for stream,blocks in enumerate(getattr(net,"adapters",())):
            for depth,extra in enumerate(blocks):
                e=getattr(extra,"router",None)
                if e is None:
                    continue
                tag(e,f"P91/{stream}/{depth}/all",hooks)
                tag(e.router,f"P91/{stream}/{depth}/route",hooks)
                for i,expert in enumerate(e.experts):
                    tag(expert,f"P91/{stream}/{depth}/expert{i}",hooks)
                shared=getattr(e,"shared",None)
                if shared is not None:
                    tag(shared,f"P91/{stream}/{depth}/shared",hooks)
        for _ in range(5):
            _=net(x,prop=p,sym=s)[0]
        torch.cuda.synchronize()
        a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(8):
            v=net(x,prop=p,sym=s)[0]
        b.record()
        b.synchronize()
        ms=a.elapsed_time(b)/8
        assert torch.isfinite(v).all()
        with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA],with_flops=True) as prof:
            with record_function("P91/complete_forward"):
                _=net(x,prop=p,sym=s)[0]
            torch.cuda.synchronize()
    rows={}
    for e in prof.key_averages():
        if e.key.startswith("P91/") or e.key in ("aten::mm","aten::bmm","aten::addmm","aten::index_add","aten::index_add_",
                    "aten::index_select","aten::nonzero","aten::scatter_add_","aten::softmax","aten::_softmax","aten::sort","aten::gather"):
            rows[e.key]=dict(calls=e.count,cpu_total_us=e.cpu_time_total,self_cpu_us=e.self_cpu_time_total,
              gpu_total_us=e.device_time_total,self_gpu_us=e.self_device_time_total,nominal_supported_flops=e.flops)
    del net,m
    torch.cuda.empty_cache()
    return dict(timing_mean_ms=ms,sequence=int(x.shape[-1]),batch=int(len(x)),rows=rows,step=conf["step"],
                precision="FP32 causal forward with TF32 disabled, no sampling or updates")

def run():
    bind_core()
    trainx.OUT=ROOT
    trainx.bind()
    trainx.sample_gpu("profile:start")
    owners=read(D/"test_owners.json")
    out={}
    for arm in INTEREST:
        if arm not in owners:
            continue
        trainx.budget()
        try:
            out[arm]=one(arm,core86.manifest("test")[owners[arm]])
        except (RuntimeError,ValueError,KeyError,AttributeError) as exc:
            out[arm]=dict(status="PROFILER BLOCKED",error=repr(exc),trace=traceback.format_exc())
        dump(D/"P91_cuda_profile.json",out)
    trainx.sample_gpu("profile:end")
    print("P91 isolated GPU profiles",len(out),flush=True)
