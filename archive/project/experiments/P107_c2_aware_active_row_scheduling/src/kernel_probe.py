"""Short CUPTI diagnostic separated from formal timing."""
import os
import socket
import sys
from common107 import *

def profile():
    from benchmark import configure, load_model, p16, run_phase
    import torch
    from torch.autograd import DeviceType
    configure()
    model=load_model()
    g=p16.p15.Grammar(read(stage(100)/"manifests/vocabulary.json"))
    dev=[r for r in read(MANIFEST/"requests.json") if r["split"]=="dev"]
    table=[]
    for arm in ("B0","B1","B2","B3"):
        events=0
        captured=[]
        profiler=None

        def hook(_module,_inputs,_out):
            nonlocal events,profiler
            events+=1
            if events==193:
                profiler=torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA])
                profiler.start()
            if events==201:
                profiler.stop()
                captured.extend(profiler.events())
                profiler=None
        h=model.head.register_forward_hook(hook)
        try:
            run_phase(arm,dev,model,g,torch.device("cuda:0"))
        finally:
            h.remove()
            if profiler is not None:profiler.stop()
        result=[e for e in captured if e.device_type==DeviceType.CUDA]
        copies=[e for e in result if any(k in e.name.lower() for k in ("memcpy","memset"))]
        kernel=[e for e in result if e not in copies]
        vals=sorted(((e.name,e.time_range.elapsed_us()) for e in result),key=lambda t:-t[1])
        table.append(dict(arm=arm,head_launches_captured=8,device_event_count=len(result),
             kernel_count=len(kernel),kernel_duration_sum_ms=sum(e.time_range.elapsed_us() for e in kernel)/1000 if kernel else None,
             copy_event_count=len(copies),copy_duration_sum_ms=sum(e.time_range.elapsed_us() for e in copies)/1000 if copies else None,
             largest_events=vals[:5],
             scope="diagnostic 8 vocab-head intervals on dev; condition prefill also invokes head; not formal or matched request timing"))
        print(arm,len(result),flush=True)
    emit(REPORT/"P107_kernel_diagnostic.csv",table)

def guard():
    import subprocess
    import threading
    import time
    import signal
    from gpu_guard import now,query,apps,present,stop
    assert socket.gethostname().split(".")[0]=="compute-2"
    assert read(MANIFEST/"formal_result.json")["status"]=="PASS"
    x=read(MANIFEST/"gpu_ledger.json")
    key=x[0]["uuid"]
    assert all(z["uuid"]==key and z["exit"]==0 and z["released"] for z in x)
    if any(z["stage"]=="kernel_diagnostic" for z in x):raise FileExistsError("diagnostic receipt already exists")
    left=5400-sum(r["gpu_held_s"] for r in x)
    cap=min(180,left-20)
    if cap<30:raise RuntimeError("GPU allowance not available")
    device=next(r for r in query() if r["uuid"]==key)
    assert device["free_mib"]>=8192
    env=os.environ|dict(CUDA_VISIBLE_DEVICES=key,P107_LEASE="authorized")
    start=time.monotonic()
    utc=now()
    with (LOG/"kernel_diagnostic_gpu.log").open("x") as f:
        p=subprocess.Popen([sys.executable,"-u",__file__,"profile"],env=env,stdout=f,stderr=subprocess.STDOUT,
                           cwd=HERE,start_new_session=True)
        try:p.wait(timeout=cap-12)
        except subprocess.TimeoutExpired:stop(p)
        finally:
            if p.poll() is None:stop(p)
    post=apps()
    end=time.monotonic()
    item=dict(stage="kernel_diagnostic",host="compute-2",physical_gpu=device["index"],uuid=key,utc_start=utc,utc_end=now(),
              gpu_held_s=end-start,gpu_h=(end-start)/3600,exit=p.returncode,timed_out=p.returncode in {-signal.SIGTERM,-signal.SIGKILL},
              released=not present(p.pid,post),hard_cap_s=cap,note="optional CUPTI tracing. Excluded from formal timings")
    save(LOG/"kernel_diagnostic_device.json",dict(before=device,after_apps=post,**item))
    x.append(item)
    save(MANIFEST/"gpu_ledger.json",x)
    emit(REPORT/"P107_gpu_resource_ledger.csv",x)
    return p.returncode

if __name__=="__main__":
    if sys.argv[1]=="profile":profile()
    else:raise SystemExit(guard())

