"""Sequential Seed42 training and frozen paired C0/C2 generation."""
import argparse
from collections import Counter
from contextlib import nullcontext
import json
import os
from pathlib import Path
import random
import socket
import subprocess
import time

import numpy as np
import torch

from data45 import batch, START, START_SHA
from constraints import Grammar
from io27 import STOI
from model_cache import GrammarTrack
from sample30 import decode, package, p16
from train45 import meter, one, optimizer, store
from mtp45 import loss
from recurrence import projection, make_backend
from memory import Adapter

from common import ARMS, NEW, DATA, HERE, HIST, P46, PLAN, RUNS, dump, read, state_hash, file_hash
from prepare import rows_for
from gasrm57b import Extended, batch_route, model_for, decoder, differentiable_scan
from metrics import evaluate, summary


def guard():
    expected=os.environ["CUDA_VISIBLE_DEVICES"]
    path=HERE/"logs"/"gpu_guard.jsonl"
    t=time.time()
    if t-float(os.environ["P57B_GPU_START"])>=PLAN["gpu_max_seconds"]:
        raise TimeoutError("P57B cumulative GPU budget")
    cmd=["nvidia-smi","-i",expected,"--query-gpu=index,uuid,name,memory.free,utilization.gpu",
         "--format=csv,noheader,nounits"]
    raw=subprocess.check_output(cmd,text=True,timeout=8).strip()
    i,uuid,name,free,use=map(str.strip,raw.split(","))
    if int(i) not in PLAN["gpu_idx_allowed"] or uuid!=expected or name!="NVIDIA H20":
        raise RuntimeError(raw)
    if int(free)<2048:
        raise RuntimeError(f"Insufficient free headroom {raw}")
    with path.open("a") as f:
        f.write(json.dumps(dict(timestamp=t,resource=raw,pid=os.getpid()))+"\n")
    return raw


def bind():
    assert socket.gethostname()=="compute-2"
    guard()
    if torch.cuda.device_count()!=1:
        raise RuntimeError("Use exactly one authorized GPU for sequential training")
    dev=torch.cuda.get_device_properties(0)
    assert str(dev.uuid).removeprefix("GPU-")==os.environ["CUDA_VISIBLE_DEVICES"].removeprefix("GPU-")
    assert dev.name=="NVIDIA H20"
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    assert file_hash(START)==START_SHA
    freeze=read(HERE/"manifests/frozen.json")
    assert all(file_hash(HERE/p)==sha for p,sha in freeze["sha_locked"].items())
    assert all(file_hash(HIST[k])==v for k,v in freeze["history"].items())
    return freeze


def reset_seeds():
    random.seed(PLAN["rng"])
    np.random.seed(PLAN["rng"])
    torch.manual_seed(PLAN["rng"])
    torch.cuda.manual_seed(PLAN["rng"])


def init_check(model,arm,freeze):
    d={k:state_hash(m.state_dict()) for k,m in (("base",model.base),("K2",model.extra),("SSM_memory",model.adapter))}
    if d!=freeze["init_hashes"][arm]:
        raise ValueError(f"Arm {arm} initialization mismatch")


def update(model,opt,rows):
    clock=time.monotonic()
    t=max(len(r["ids"])-1 for r in rows)
    model.routes=batch_route(rows,t,"cuda")
    cost=time.monotonic()-clock
    event=one(model,opt,rows)
    event["adapter_route_s"]=cost
    event["data_s"]+=cost
    event["step_s"]+=cost
    # Base P46 FLOP counter plus analytic adapter dense maps and FP32 ~5 recurrence ops/entry.
    n=event["padded_input_tokens"]
    event["estimated_adapter_train_flops"]=int(3*2*n*(512*128+2*128*64+128*128+128*4+128*128+
                                      256*128+128*31+31*512+(20*128*2 if model.policy=="A2" else 0))
                                      +3*5*n*4*32*16)
    return event


@torch.inference_mode()
def deploy_parity(model,rows,arm):
    if arm in HIST:
        return None
    row=rows[0]
    t=min(85,len(row["ids"])-1)
    ids=torch.as_tensor(row["ids"][:t],device="cuda")[None]
    p=torch.as_tensor([[row["energy"]]],device="cuda")
    from io27 import SYSTEMS
    s=torch.eye(7,device="cuda")[[SYSTEMS.index(row["system"])]]
    route=batch_route([row],t,"cuda")
    cached=decoder(model,arm)
    model.eval()
    active=model.policy
    model.policy=arm
    try:
        model.routes=route
        full=model(ids,p,s)
        zz=torch.cat([cached(ids[:,:j+1],p,s)[0] for j in range(t)],dim=1)
    finally:
        model.policy=active
    err=float((full-zz).abs().max())
    if err>0.00025:
        raise ValueError(f"Deployment parity {arm} {err}")
    return err


def smoke(freeze,train,seq):
    measurements={}
    for arm in NEW:
        guard()
        reset_seeds()
        m=model_for(arm,"cuda")
        init_check(m,arm,freeze)
        err=deploy_parity(m,train,arm)
        opt=optimizer(m)
        reset_seeds()
        m.train()
        torch.cuda.reset_peak_memory_stats()
        batchlogs=[]
        for i,b in enumerate(seq[:6]):
            batchlogs.append(update(m,opt,[train[k] for k in b]))
        if float(m.adapter.alpha.detach().abs())==0:
            raise ValueError("Zero gate did not receive a gradient")
        # Explicit differentiable SSD versus frozen production scan on shared H20 operands.
        with torch.no_grad():
            h=torch.linspace(-.3,.3,64*128,device="cuda").reshape(1,64,128)
            vals=projection(m.adapter.core,h,False)
            ref,ss=differentiable_scan(*vals)
            prod,ps=make_backend("cuda")(*vals,m.adapter.initial(h))
            delta=max(float((ref-prod).abs().max()),float((ss-ps).abs().max()))
            assert delta<=1e-5
        sec=sum(q["step_s"] for q in batchlogs[2:])/4
        measurements[arm]=dict(mean_step_s=sec,raw_steps=batchlogs,fp32_oracle_delta=delta,
                                deployment_zero_delta=err,peak=torch.cuda.max_memory_allocated())
        del m,opt
        torch.cuda.empty_cache()
    estimate=sum(d["mean_step_s"] for d in measurements.values())*2000+1150
    dump(DATA/"smoke.json",dict(status="PASS" if estimate<=PLAN["gpu_max_seconds"] else "BUDGET_STOP",
         eyes=measurements,projected_gpu_seconds=estimate,allowance_evaluation_and_generation_s=1150))
    print("SMOKE",estimate,{a:round(v["mean_step_s"],5) for a,v in measurements.items()},flush=True)
    if estimate>PLAN["gpu_max_seconds"]:
        raise TimeoutError("Declared GPU budget insufficient after smoke")


def train_arm(arm,freeze,train,valid,order):
    guard()
    reset_seeds()
    m=model_for(arm,"cuda")
    init_check(m,arm,freeze)
    opt=optimizer(m)
    reset_seeds()
    root=RUNS/arm
    root.mkdir()
    cout=Counter()
    clock=time.time()
    marks={}
    active=None
    warnings_counter=0
    long_counter=0
    baseline=read(P46/"runs/seed_42/M3/receipt.json")["validation"]

    def checkpoint(step):
        folder=root/f"step_{step}"
        folder.mkdir()
        result=evaluate(m,valid,detailed=step==2000)
        result_summary=summary(result)
        marks[str(step)]=result_summary
        dump(folder/"endpoint_rows.json",result)
        dump(folder/"counts.json",dict(cout))
        store(m,opt,folder)
        lock=read(folder/"identities.json")
        assert lock["model_sha"]==file_hash(folder/"model.pt") and lock["optimizer_sha"]==file_hash(folder/"optimizer.pt")
        if step in (0,2000):
            check=torch.load(folder/"model.pt",map_location="cpu",weights_only=True)
            assert state_hash(check)==state_hash(m.state_dict())
        m.train()
        print("CHECKPOINT",arm,step,result_summary,"active",cout["step_s"],flush=True)
        return result_summary

    first=checkpoint(0)
    torch.cuda.reset_peak_memory_stats()
    with (root/"updates.jsonl").open("x",buffering=1) as f:
        for step,indices in enumerate(order,1):
            if step%25==0:
                guard()
            log=update(m,opt,[train[i] for i in indices])
            cout.update({k:v for k,v in log.items() if k.endswith("_s") or "tokens" in k or "labels" in k or "flops" in k})
            f.write(json.dumps(dict(step=step,**log))+"\n")
            need_match=active is None and cout["step_s"]>=freeze["val_m1_clock"]
            if need_match or step in PLAN["milestones"]:
                stats=checkpoint(step)
            if need_match:
                d=(cout["step_s"]/freeze["val_m1_clock"]-1)
                active=dict(step=step,active_s=cout["step_s"],target_s=freeze["val_m1_clock"],
                            relative_gap=d,matched=abs(d)<=PLAN["active_match_tolerance"])
            if step in PLAN["milestones"]:
                long_counter=long_counter+1 if stats["long_v_accuracy"]<first["long_v_accuracy"]-.10 else 0
                if str(step) in baseline:
                    warnings_counter=warnings_counter+1 if stats["nll"]>=baseline[str(step)]["nll"]+.25 else 0
                if warnings_counter>=2 or long_counter>=2:
                    raise RuntimeError(f"Prespecified severe degradation {arm} step {step}; nll-count {warnings_counter}, long-count {long_counter}")
    assert cout["input_tokens"]==9266069 and cout["future_labels"]==9202069
    dump(root/"receipt.json",dict(seed=42,arm=arm,counts=dict(cout),active_match=active,
                                wall_s=time.time()-clock,peak_allocated=torch.cuda.max_memory_allocated(),
                                peak_reserved=torch.cuda.max_memory_reserved(),
                                final_parameter_count=sum(x.numel() for x in m.parameters()),
                                milestones=marks))
    del m,opt
    torch.cuda.empty_cache()


def trained(arm,where=None):
    return model_for(arm,"cuda",RUNS/("A3" if arm=="A4" else arm)/f"step_{where or 2000}"/"model.pt").eval()


def eval_all(valid):
    for arm in ("A0","W3","A4"):
        guard()
        model=trained(arm)
        if arm=="A4":
            model.policy="A4"
        out=evaluate(model,valid,detailed=True)
        dump(DATA/f"endpoint_{arm}.json",out)
        print("EVAL",arm,summary(out),flush=True)
        del model


@torch.inference_mode()
def generate(model,arm,cell,requests,g):
    rowroot=RUNS/cell
    rowroot.mkdir(exist_ok=True)
    condition_order=("C0","C2") if ARMS.index(arm)%2==0 else ("C2","C0")
    hash_name=("A3" if arm=="A4" else arm)
    weights=HIST.get(arm,RUNS/hash_name/"step_2000/model.pt")
    weight_hash=file_hash(weights)
    for de in condition_order:
        loc=rowroot/de
        loc.mkdir()
        all_rows=[]
        timing=[]
        start=time.time()
        for off in range(0,len(requests),PLAN["generation_batch"]):
            guard()
            batch=requests[off:off+PLAN["generation_batch"]]
            rng=batch[0]["rng"]
            assert all(row["rng"]==rng for row in batch)
            gen=time.monotonic()
            ids,info,counts=decode(decoder(model,arm),g,batch,rng,de)
            block=dict(id=f"P57B-{off//20:02}",rng=rng,task="eform",train_seed=42,requests=batch)
            packed=list(package(block,de,ids,info,g,weight_hash,f"P57B:{cell}"))
            for z,r in zip(packed,batch,strict=True):
                z.update(request_id=r["request_id"],crystal_group=r["crystal_group"],batch_id=r["batch_id"])
            assert all(len(r["token_ids"])==415 for r in packed)
            dump(loc/f"batch_{off:03}.json",packed)
            all_rows.extend(packed)
            timing.append(dict(counts,seconds=time.monotonic()-gen))
        assert [r["request_id"] for r in all_rows]==[r["request_id"] for r in requests]
        dump(loc/"raw.json",all_rows)
        dump(loc/"decode_timing.json",dict(seconds=time.time()-start,wall_start=start,wall_end=time.time(),
            batches=timing,model_weight_sha=weight_hash,cache="frozen P46 KV; fitted P57 residual where applicable"))
        print("GENERATED",cell,de,len(all_rows),time.time()-start,flush=True)


def main():
    freeze=bind()
    train=rows_for("A_train")
    valid=rows_for("A_val")
    schedule=np.load(DATA/"schedule_42.npy",allow_pickle=False)
    assert schedule.shape==(2000,32)
    assert (p16.PLAN["t"],p16.PLAN["k"],p16.PLAN["p"],p16.PLAN["horizon"])==(.9,50,.9,415)
    smoke(freeze,train,schedule)
    for arm in NEW:
        train_arm(arm,freeze,train,valid,schedule)
    eval_all(valid)
    requests=read(DATA/"requests.json")
    assert len(requests)==PLAN["generation_count"]
    g=Grammar(STOI)
    for arm in ARMS:
        guard()
        m=trained(arm)
        p=deploy_parity(m,valid,arm)
        dump(DATA/f"deployment_{arm}.json",dict(arm=arm,logit_abs=p))
        generate(m,arm,arm,requests,g)
        del m
        torch.cuda.empty_cache()
    dump(DATA/"gpu_evidence.json",dict(status="PASS",arms=ARMS,requests=len(requests),seed=42))


if __name__=="__main__":
    main()
