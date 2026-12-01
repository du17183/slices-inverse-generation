"""Hold a single authorized CUDA lease for the independent P108 scheduler check."""
from dataclasses import replace
import gc
import os
import socket
import statistics
import time
import numpy as np
import torch
from benchmark import compare
from inference.locked_entrypoint import load_frozen_inputs
from inference.scheduler_interface import Scheduler
from p109io import *

KEYS=("request_id","token_ids","first_eos","slices","terminal","readout_status","checkpoint_sha")

def same(a,b):
    aa={r["request_id"]:r for r in a}
    bb={r["request_id"]:r for r in b}
    if len(aa)!=len(a) or len(bb)!=len(b) or set(aa)!=set(bb):
        raise ValueError("Request set mismatch")
    return [k for k,r in aa.items() if any(r[f]!=bb[k][f] for f in KEYS)]

def drain(s):
    while s.active or s.waiting:s.schedule_iteration()

def one(label,panel,model,g,config,trace=False,with_resume=False):
    conf=replace(config,scheduler=label)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    service=Scheduler(model,g,conf,"cuda:0",trace=trace)
    for r in panel:service.submit_request(r)
    if with_resume:
        for _ in range(12):service.schedule_iteration()
        partial=dict(service.trace)
        path=B/"B2_midflight_snapshot.pt"
        snapshot=service.checkpoint(path)
        assert len(service.active)>0
        del service
        service=Scheduler.restore(path,snapshot,model,g,conf,"cuda:0",trace=trace)
        service.trace.update(partial)
        save(B/"B2_midflight_snapshot.json",dict(sha256=snapshot,active=len(service.active),completed_positions=len(partial)))
    drain(service)
    torch.cuda.synchronize()
    t=time.perf_counter()-start
    entries=service.collect_metrics()
    health={k:sum(r["terminal"]==k for r in entries["records"]) for k in sorted({r["terminal"] for r in entries["records"]})}
    times=[r["completion_s"] for r in entries["records"]]
    assert len(times)==len(panel) and all(t is not None and np.isfinite(t) for t in times)
    out=entries|dict(trace=service.trace,timing=dict(wall_s=t,terminal=health,p50_s=float(np.median(times)),
        p95_s=float(np.quantile(times,.95)),p99_s=float(np.quantile(times,.99)),requests_s=len(panel)/t,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        cuda_end_allocated_bytes=torch.cuda.memory_allocated(),physical_rows=sum(r["physical_rows"] for r in entries["iterations"])))
    del service
    out["timing"]["cuda_after_scheduler_bytes"]=torch.cuda.memory_allocated()
    return out

def main():
    assert socket.gethostname().split(".")[0]=="compute-2" and os.environ["CUDA_VISIBLE_DEVICES"]==os.environ["P109_LEASE_UUID"]
    lock=read(M/"b2_execution_lock.json")
    assert check_protocol()==lock["protocol_sha256"]
    assert sha(__file__)==lock["runner_sha256"]
    assert sha(P107/"manifests/requests.json")==lock["request_sha256"]
    assert sha(P107/"cif/structural_results.json")==lock["structural_sha256"]
    assert not (B/"B0_smoke.json").exists()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    assert torch.cuda.device_count()==1 and torch.cuda.get_device_capability()==(9,0)
    model,g,config=load_frozen_inputs()
    model=model.cuda()
    torch.cuda.synchronize()
    specs=read(P107/"manifests/requests.json")
    dev=[r for r in specs if r["split"]=="dev"][:20]
    formal=[r for r in specs if r["split"]=="formal"]
    assert len(dev)==20 and len(formal)==240
    ref=one("B0",dev,model,g,config,trace=True)
    save(B/"B0_smoke.json",ref["records"])
    cont=one("B2",dev,model,g,config,trace=True,with_resume=True)
    save(B/"B2_resume_smoke.json",cont["records"])
    comparison=compare(ref,cont,"P109-B2-resume",trace=True)
    emit(B/"smoke_equivalence.csv",comparison)
    if not all(r["equivalent"] for r in comparison):raise ValueError("GPU resume/step parity failed")
    print("SMOKE",len(comparison),"PASS",flush=True)
    del ref,cont
    historical_path=P107/"generated/formal/rep1/B0/requests.json"
    assert sha(historical_path)==lock["historical_endpoints_sha256"]
    historical=read(historical_path)
    times=[]
    for ix,order in enumerate(lock["orders"]):
        ret={}
        for name in order:
            r=one(name,formal,model,g,config)
            save(B/f"formal_rep{ix}_{name}.json",r["records"])
            emit(B/f"formal_rep{ix}_{name}_iterations.csv",r["iterations"])
            ret[name]=r["records"]
            disagreements=same(historical,r["records"])
            times.append(dict(repeat=ix,arm=name,**r["timing"],historical_differences=disagreements))
            emit(B/"formal_timings.csv",times)
            if disagreements:raise ValueError(f"Historical endpoint identity differs: {name} {disagreements[:3]}")
            print("FORMAL",ix,name,r["timing"]["wall_s"],"PASS",flush=True)
        assert not same(ret["B0"],ret["B2"])
    wall=time.perf_counter()
    stress=[]
    while time.perf_counter()-wall<lock["stress_min_s"]:
        x=one("B2",formal,model,g,config)
        discrepancies=same(historical,x["records"])
        stress.append(dict(soak_index=len(stress),from_start_s=time.perf_counter()-wall,**x["timing"],different=discrepancies))
        if len(stress)==1:save(B/"stress_first_endpoints.json",x["records"])
        if discrepancies:save(B/"stress_failure_endpoints.json",x["records"])
        del x
        gc.collect()
        emit(B/"stress_timings.csv",stress)
        if discrepancies:raise ValueError("Stability endpoint mismatch")
        print("STRESS",len(stress),stress[-1]["from_start_s"],flush=True)
    save(B/"device_completion.json",dict(status="PASS",name=torch.cuda.get_device_name(),cuda=torch.version.cuda,
         torch=str(torch.__version__),smoke=len(comparison),formal_checked=240*2*len(lock["orders"]),
         formal_walls={arm:statistics.median(r["wall_s"] for r in times if r["arm"]==arm) for arm in ("B0","B2")},
         stress_batches=len(stress),stress_requests=len(stress)*240,stress_wall_s=time.perf_counter()-wall,
         recorded_max_allocated=max(r["peak_allocated_bytes"] for r in stress),recorded_max_reserved=max(r["peak_reserved_bytes"] for r in stress)))

if __name__=="__main__":main()
