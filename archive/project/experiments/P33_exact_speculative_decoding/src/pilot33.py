"""Gated GPU engineering pilot on a single verified idle device."""
from pathlib import Path
import argparse
import sys
import time

_ROOT=Path(__file__).resolve().parents[3]
for rel in ("repositories/SLICES-v4.0.2/src","experiments/P16_constraint_validation/src"):
    sys.path.insert(0,str(_ROOT/rel))
import slices.core
import generate as p16

import numpy as np
import torch
from analysis30 import Structures,hit
from draft33 import build
from gate33 import conditions,parity,source
from gpu30 import GPU
from io33 import DATA,HERE,D,WINDOW,EOS,SYSTEMS,csv_out,dump,read
from kv import KVDecoder
from model24 import load_m1
from pipeline30 import Pipeline,choose_cpus
from runner33 import decode
from sample30 import decode as historical_decode,package


def requests(n,seed):
    rng=np.random.default_rng(seed)
    systems=tuple(np.resize(SYSTEMS,n)[rng.permutation(n)])
    return [dict(candidate_id=i,condition={"formation_energy_per_atom":D["target"]},target_system=s)
            for i,s in enumerate(systems)]


def timed(model,d,rows,arm,k,nonce,trace=True):
    rng=D["seed"]+nonce+rows[0]["candidate_id"]
    if arm in ("S0","S1-padded"):
        code="C0" if arm=="S0" else "C2"
        z,logs,stat=historical_decode(KVDecoder(model),d.g,rows,rng,code)
        n=sum(s.index(EOS)+1 if EOS in s else WINDOW for s in z)
        stat.update(committed=n,physical_calls=stat["physical_steps"],condition_init_calls=1,
                    acceptance=None,draft=0,accepted=0,rejected=0,extra=0,corrected=0,discarded=0)
        encoded=[]
    else:
        p,s=conditions(rows,"cuda")
        z,encoded,stat=decode(model,d.g,p,s,d,arm,k,[rng+i for i in range(len(rows))],strict=True,retain_trace=trace)
        logs=[dict(dead_step=None,changed_top_choice=None,masked_steps=None,eos_rejected_steps=None) for _ in rows]
    return z,logs,dict(arm=arm,k=k,requests=len(rows),seed=rng,**{a:b for a,b in stat.items() if a!="requests"}),encoded


def measure(model,d,gpu,w,k,bs,dataset,out):
    o=out/f"{w}_B{bs}_K{k}"
    o.mkdir(exist_ok=False)
    tm=[]
    for j in range(0,len(dataset),bs):
        gpu.validate()
        rr,lg,t,tr=timed(model,d,dataset[j:j+bs],w,k,12300+bs,trace=True)
        t.update(batch=bs,starting_request=j)
        tm.append(t)
        dump(o/f"row{j:03d}.json",dict(results=rr,timing=t,cycles=tr))
    return tm


def aggregate(rows):
    stats={}
    for key in ("committed","physical_calls","condition_init_calls","calculated_row_tokens",
                "draft","accepted","rejected","corrected","discarded","extra","wall_s",
                "preparation_s","draft_s","parser_s","target_verification_and_transfer_s","commit_s","kv_settle_s"):
        stats[key]=sum(x.get(key,0) for x in rows)
    stats["tokens_per_forward"]=stats["committed"]/stats["physical_calls"]
    stats["acceptance"]=stats["accepted"]/stats["draft"] if stats["draft"] else None
    stats["tokens_s"]=stats["committed"]/stats["wall_s"]
    return stats


def endpoint(model,d,gpu,pick,k,ident):
    results={}
    ds=requests(D["gpu_endpoint_n_each"],D["seed"]+550)
    p=Pipeline(HERE/"runtime/endpoint",D["gpu_workers"],64,choose_cpus(0,D["gpu_workers"]))
    try:
        for i,arm in enumerate(("S1-active",pick)):
            acc=[]
            leaf=HERE/"runs/endpoint"/arm
            leaf.mkdir(parents=True)
            time0=time.monotonic()
            for j in range(0,len(ds),8):
                gpu.validate()
                portion=ds[j:j+8]
                use=0 if i==0 else k
                raw,track,t,trace=timed(model,d,portion,arm,use,38100)
                acc.append(t)
                block=dict(id=f"pair{j//8}",rng=t["seed"],task="eform",train_seed=D["checkpoint_seed"],requests=portion)
                emitted=list(package(block,"C2",raw,track,d.g,ident["sha256"],f"P33:{arm}:{j}"))
                folder=leaf/block["id"]
                folder.mkdir()
                dump(folder/"raw.json",emitted)
                dump(folder/"cycles.json",trace)
                for e in emitted:
                    p.send(folder/"evaluation",e)
            rows_=p.drain()
            assert len(rows_)==len(ds)
            tmatch=time.monotonic()
            s=Structures(rows_)
            rational=[r for r in rows_ if r["reasonable"]]
            u,novel,comp,geo=s.collect(rational)
            m=time.monotonic()-tmatch
            wall=time.monotonic()-time0
            result=dict(pipeline_wall_s=wall,matcher_wall_s=m,requests=len(rows_),reasonable=len(rational),
                        unique=len(u),unique_ids=u,novel=len(novel),geometry=geo,comp=comp,
                        hits=sum(map(hit,rows_)),cpu_reconstruction_work_s=sum(r["stage_wall"]["reconstruct_s"] for r in rows_ if "stage_wall" in r),
                        cpu_process_s=sum(r["worker_cpu_s"] for r in rows_))
            result.update(aggregate(acc))
            result["unique_minute"]=60*len(u)/wall
            results[arm]=result
            dump(leaf/"outcomes.json",rows_)
            csv_out(leaf/"gpu_batches.csv",acc)
            dump(leaf/"receipt.json",result)
            print("Endpoint",arm,result["unique"],wall,flush=True)
        return dict(results=results,worker_startup_s=p.warm_seconds)
    finally:
        p.close()


@torch.inference_mode()
def run(uuid):
    gate=read(DATA/"cpu_gate.json")
    assert gate["passed"] and gate["resources_admitted"]
    # Build offline tables before acquiring CUDA.
    d,doc=build()
    assert doc==read(DATA/"draft_receipt.json")
    gpu=GPU(uuid,HERE/"logs/gpu_telemetry.csv")
    run=HERE/"runs/micro"
    run.mkdir()
    try:
        model,ident=load_m1("eform",D["checkpoint_seed"])
        assert ident==gate["model"]
        model.eval().cuda()
        e=parity(model,d.g,source()[:4],"cuda")
        dump(DATA/"gpu_parity.json",e)
        print("GPU score support parity",e,flush=True)
        # Warm both the borrowed baseline and block verifier before timing.
        warm=requests(2,D["seed"]+15)
        for arm,k in (("S1-padded",0),("S1-active",0),(gate["target"]["selected"],4)):
            timed(model,d,warm,arm,k,15000,trace=False)
        got={}
        allrows=[]
        for bs in D["gpu_smoke_batch"]:
            ds=requests(D["gpu_smoke_n_each"],D["seed"]+bs)
            chosen=gate["target"]["selected"]
            alternate="D0" if chosen=="D1" else "D1"
            order=[("S1-active",0),("S1-padded",0),("S0",0)]+[(chosen,k) for k in D["horizons"]]+[(alternate,4)]
            i=0
            for arm,k in order:
                v=measure(model,d,gpu,arm,k,bs,ds,run)
                allrows+=v
                got[f"{arm}:B{bs}:K{k}"]=aggregate(v)
                print(f"Micro {arm} B{bs} K{k} {got[f'{arm}:B{bs}:K{k}']['tokens_s']:.1f} tok/s",flush=True)
                i+=1
        csv_out(DATA/"gpu_batch_metrics.csv",allrows)
        reference=got["S1-active:B8:K0"]["tokens_s"]
        which=max((k for k,v in got.items() if k.startswith(("D0:B8","D1:B8"))),key=lambda k:got[k]["tokens_s"])
        lift=got[which]["tokens_s"]/reference
        allow=lift>1.05
        dump(DATA/"gpu_micro.json",dict(metrics=got,best_batched=which,ratio=lift,launch_endpoint=allow))
        en=None
        if allow:
            arm,_,n=which.split(":")
            en=endpoint(model,d,gpu,arm,int(n[1:]),ident)
            dump(DATA/"endpoint.json",en)
        gpu.validate()
        dump(DATA/"gpu_receipt.json",dict(uuid=uuid,held_s=gpu.elapsed(),ckpt=ident,micro_complete=True,endpoint_complete=en is not None))
    finally:
        gpu.finish()


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("uuid")
    run(parser.parse_args().uuid)
