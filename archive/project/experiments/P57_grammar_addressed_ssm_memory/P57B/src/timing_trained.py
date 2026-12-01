"""Fixed trained-model performance probes, with no additional generated requests."""
import os
import statistics
import time

import numpy as np
import torch

from common import DATA,HERE,RUNS,PLAN,dump,read
from gasrm57b import model_for
from model_cache import Engine,GrammarTrack
from prepare import rows_for
from recurrence import make_backend
from io27 import SYSTEMS
from gpu_pilot import guard


def step(call):
    start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    t=time.perf_counter()
    start.record()
    out=call()
    end.record()
    end.synchronize()
    return (time.perf_counter()-t)*1000,start.elapsed_time(end)


def samples(items):
    names=list(items)
    stats={}
    for n,c in items.items():
        stats[n]={"warm_ms":[step(c)[0] for _ in range(5)],"wall_ms":[],"event_ms":[]}
    for i in range(30):
        for n in names[i%len(names):]+names[:i%len(names)]:
            w,e=step(items[n])
            stats[n]["wall_ms"].append(w)
            stats[n]["event_ms"].append(e)
    for n,c in items.items():
        rec=stats[n]
        torch.cuda.synchronize()
        start=torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        out=c()
        torch.cuda.synchronize()
        rec["base_allocated_bytes"]=start
        rec["peak_allocated_bytes"]=torch.cuda.max_memory_allocated()
        rec["p50_p95_p99_ms"]=np.percentile(rec["wall_ms"],[50,95,99]).tolist()
        del out
    return stats


@torch.inference_mode()
def main():
    guard()
    if torch.cuda.device_count()!=1:
        raise RuntimeError("Single mapped H20 required")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32=False
    tr=GrammarTrack()
    data={}
    for arm in ("A0","A1","A2","A3"):
        m=model_for(arm,"cuda",RUNS/arm/"step_2000/model.pt").eval()
        from gasrm57b import decoder, make_route
        # Consume fixed historical prefixes. P46 KV is used by actual end-to-end generation.
        row=next(r for r in rows_for("A_val") if len(r["ids"])>180 and r["query"][127]>=0)
        toks=row["ids"][:128]
        xx=torch.tensor([toks],device="cuda")
        p=torch.tensor([[row["energy"]]],device="cuda")
        s=torch.eye(7,device="cuda")[[SYSTEMS.index(row["system"])]]
        dec=decoder(m,arm)
        for k in range(len(toks)-1):
            dec(xx[:,:k+1],p,s)
        guard()
        if arm=="A0":
            def next_token():
                dec.index=len(toks)-1
                return dec(xx,p,s)[0]
            data[arm]=samples({"full_native_prefill":lambda:m.base(xx,prop=p,sym=s)[0],
                               "incremental":next_token})
            dump(DATA/"trained_timing.json",data)
            del m,dec
            continue
        eng=Engine(m.base,m.adapter,tr)
        cache,_,events=eng.prefill("raw",toks[:-1],p,s,strict=False)
        e=events[-1]
        bank=cache.memory
        h=cache.last_hidden[0]
        a=m.adapter
        z=a.dn(h[None])
        y,ssm=a.core_sequence(z[None],cache.ssm)
        base_clock=cache.ssm
        if arm=="A3":
            # Same state and operator families certified in P57-A.
            full=eng.prefill("raw",toks,p,s,strict=False)[0]
            event=tr.parse(toks,strict=False)[1][-1]
            frozen=eng.snapshot(cache)
            zz=bank.read([0])[0]
            bench={
                "complete_prefill":lambda:eng.prefill("prefill",toks,p,s,strict=False),
                "incremental":lambda:eng.step(cache,toks[-1]),
                "read":lambda:bank.read([0]),
                "write_with_snapshot":lambda:write_snapshot(bank,z[0]),
                "fusion":lambda:a.combine(z,y[0],zz),
                "snapshot":lambda:eng.snapshot(cache),
                "restore":lambda:eng.restore(full,frozen),
                "c2_step_and_rollback":lambda:eng.restore(eng.step(cache,toks[-1])[0],frozen)}
            data[arm]=samples(bench)
        else:
            from gasrm57b import read_slot
            if arm=="A2":
                gt=torch.as_tensor([row["query"][127]],device="cuda")[:,None]
                scoring=lambda:read_slot(bank.bank[None],
                         torch.as_tensor([[x is not None for x in bank.metadata]],device="cuda")[:,None,:],
                         z[None],gt,"A2")
                mode_items={"A2_content":scoring}
            else:
                mode_items={}
            data[arm]=samples({"isolated_ssm":lambda:a.core_sequence(z[None],base_clock),**mode_items})
        del m,eng,dec
        torch.cuda.empty_cache()
        dump(DATA/"trained_timing.json",data)
    guard()


def write_snapshot(bank,h):
    q=bank.clone()
    i=next(iter(j for j,v in enumerate(q.metadata) if v is None),0)
    if q.metadata[i] is not None:
        q.metadata[i]=None
    q.write(i,h,0,"Si")
    return q


if __name__=="__main__":
    main()
