"""Benchmark and train matched, jointly updated backbones."""
import argparse
from collections import defaultdict
import json
import math
import os
import time

import torch
from torch.nn import functional as F

from data45 import *
from mtp45 import Architecture, loss
from gpu44 import snapshot
from model27 import save_weight


def meter():
    torch.cuda.synchronize()
    return time.monotonic()


def check(empty=False):
    wall=time.time()-float(os.environ["P45_GPU_START"])
    if wall>=PLAN["gpu_cap_s"]:
        raise TimeoutError("P45 cumulative single-card hard GPU limit")
    uid=os.environ["CUDA_VISIBLE_DEVICES"]
    s=snapshot()
    target=next(g for g in s["cards"] if g["uuid"]==uid)
    p=[r["pid"] for r in s["processes"] if r["uuid"]==uid and (empty or r["pid"]!=os.getpid())]
    if p or (empty and target["used_mib"]>1) or target["name"]!="NVIDIA H20":
        raise RuntimeError(f"Unexpected GPU resource state {target} {p}")
    return target


def bind():
    check(empty=True)
    uid=os.environ["CUDA_VISIBLE_DEVICES"]
    assert torch.cuda.device_count()==1
    p=torch.cuda.get_device_properties(0)
    assert str(p.uuid).removeprefix("GPU-")==uid.removeprefix("GPU-")
    assert p.name=="NVIDIA H20" and sha(START)==START_SHA
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False


def batch_list(train,rec):
    return [train[int(i)] for i in rec]


def flops(arm,T,B):
    # Forward multiply-add counted as two. The causal triangular term includes QK and AV.
    d=512
    proj=12*d*d
    asp=lambda n: 2*B*(n*proj+d*n*(n+1))
    main=16*asp(T+1)+2*B*(T+1)*(2*d*d+d*183)
    extra=(2*2*B*T*(2*d*3074)) if arm=="M2" else 0
    k={"M3K2":1,"M3":2,"M4":2}.get(arm,0)
    extra+=k*(asp(T)+2*B*T*d*183)
    return 3*(main+extra)


def optimizer(m):
    decay=[x for x in m.parameters() if x.ndim>1]
    rest=[x for x in m.parameters() if x.ndim<=1]
    return torch.optim.AdamW([{"params":decay,"weight_decay":PLAN["weight_decay"]},
                             {"params":rest,"weight_decay":0.}],
                             lr=PLAN["lr"],betas=tuple(PLAN["betas"]),fused=True)


def record(stream,payload):
    print(json.dumps(payload,allow_nan=False),file=stream,flush=True)


def one(m,opt,rows):
    start=meter()
    x,y,roles,p,s,flip=batch(rows)
    good=int(y.ne(-100).sum())
    f=int(y[:,1:].ne(-100).sum()) if m.k>=2 else 0
    f+=int(y[:,2:].ne(-100).sum()) if m.k>=3 else 0
    x,y,p,s,flip=(u.cuda() for u in (x,y,p,s,flip))
    opt.zero_grad(set_to_none=True)
    done=meter()
    with torch.autocast("cuda",dtype=torch.bfloat16):
        total,parts=loss(m,x,y,p,s,flip)
    if not bool(torch.isfinite(total)):
        raise FloatingPointError("Nonfinite training loss")
    forward=meter()
    total.backward()
    backward=meter()
    norm=torch.nn.utils.clip_grad_norm_(m.parameters(),PLAN["gradient_clip"],error_if_nonfinite=True)
    opt.step()
    end=meter()
    return dict(loss=float(total),components=[float(z) for z in parts],norm=float(norm),
                input_tokens=good,next_labels=good,future_labels=f,total_labels=good+f,
                padded_input_tokens=y.numel(),estimated_train_flops=flops(m.arm,y.shape[1],len(rows)),
                data_s=done-start,forward_s=forward-done,backward_s=backward-forward,
                optimizer_s=end-backward,step_s=end-start)


@torch.inference_mode()
def validation(m,val,where):
    start=meter()
    result=[]
    m.eval()
    for offset in range(0,len(val),PLAN["batch"]):
        rows=val[offset:offset+PLAN["batch"]]
        x,y,roles,p,s,_=batch(rows)
        x,y,p,s=(u.cuda() for u in (x,y,p,s))
        with torch.autocast("cuda",dtype=torch.bfloat16):
            z=m(x,p,s)
        v=F.cross_entropy(z.float().transpose(1,2),y,reduction="none",ignore_index=-100).cpu()
        assert bool(torch.isfinite(v).all())
        roleshat=(z.argmax(-1)==y).cpu()
        for r,losses,roles_,right in zip(rows,v,roles,roleshat,strict=True):
            n=len(r["ids"])-1
            k=roles_>=0
            detail={}
            for i,role in enumerate(ROLES):
                q=roles_==i
                detail[role]={"n":int(q.sum()),"sum":float(losses[q].sum())}
            result.append(dict(group=r["group"],n=n,nll_sum=float(losses[k].sum()),correct=int(right[k].sum()),
                               eos_nll=float(losses[n-1]),long=n>=PLAN["long_tokens"],roles=detail))
    n=sum(r["n"] for r in result)
    info=dict(nll=sum(r["nll_sum"] for r in result)/n,
        eos=sum(r["eos_nll"] for r in result)/len(result),n=n,groups=len(result),
        sequence_mean=sum(r["nll_sum"] for r in result)/len(result),
        role_nll={a:sum(r["roles"][a]["sum"] for r in result)/sum(r["roles"][a]["n"] for r in result) for a in ROLES},
        long_nll=sum(r["nll_sum"] for r in result if r["long"])/sum(r["n"] for r in result if r["long"]),
        seconds=meter()-start)
    dump(where/"validation_rows.json",result)
    dump(where/"validation.json",info)
    m.train()
    return info


def store(m,opt,where):
    save_weight(where/"model.pt",m)
    if opt is not None:
        fn=where/"optimizer.pt"
        torch.save(opt.state_dict(),fn.with_suffix(".partial"))
        fn.with_suffix(".partial").rename(fn)
    dump(where/"identities.json",dict(model_sha=sha(where/"model.pt"),optimizer_sha=sha(where/"optimizer.pt") if opt else None))


def benchmark():
    bind()
    train=get("A_train")
    N=PLAN["bench_updates"]
    seq=schedule(len(train),max(PLAN["stages"]))
    bench={}
    torch.manual_seed(45042)
    torch.cuda.manual_seed(45042)
    for arm in PLAN["train_arms"]:
        m=Architecture(arm).cuda()
        o=optimizer(m)
        torch.cuda.reset_peak_memory_stats()
        ts=time.monotonic()
        vals=[one(m,o,batch_list(train,row)) for row in seq[:N]]
        b=dict(avg_step_s=sum(v["step_s"] for v in vals[4:])/(N-4),all_step=vals,
            wall_s=time.monotonic()-ts,peak_allocated_bytes=torch.cuda.max_memory_allocated())
        bench[arm]=b
        print("benchmark",arm,b["avg_step_s"],flush=True)
        del m,o
        torch.cuda.empty_cache()
        check()
    clock=time.time()-float(os.environ["P45_GPU_START"])
    limit=PLAN["gpu_cap_s"]
    consumed=sum(q["avg_step_s"] for q in bench.values())
    allowed=[s for s in PLAN["stages"] if s*consumed*1.5+PLAN["bench_reserve_s"]+clock<=limit]
    if not allowed:
        raise TimeoutError("Benchmark does not support even 500 matched updates")
    steps=max(allowed)
    lens=[max(len(train[i]["ids"])-1 for i in row) for row in seq[:steps]]
    budget=sum(flops("M1",l,PLAN["batch"]) for l in lens)
    ns=np.cumsum([flops("M3",l,PLAN["batch"]) for l in lens],dtype=np.int64)
    equal=int(np.searchsorted(ns,budget,side="right"))
    assert 0<equal<steps
    np.save(D/"schedule.npy",seq[:steps],allow_pickle=False)
    dump(D/"benchmark_and_budget.json",dict(benchmark=bench,max_updates=steps,m3_equal_flop_step=equal,
        m1_estimated_flops=budget,m3_equal_step_flops=int(ns[equal-1]),schedule_sha=sha(D/"schedule.npy"),
        projected_total_s=steps*consumed*1.5+PLAN["bench_reserve_s"]+clock,locked_before_generation=True))
    print("frozen updates",steps,"M3F",equal,flush=True)


def train(arm):
    bind()
    b=data(D/"benchmark_and_budget.json")
    max_steps=b["max_updates"]
    opts=list(PLAN["stages"])
    target=HERE/"runs"/arm
    target.mkdir()
    now=time.time()
    torch.manual_seed(45042)
    torch.cuda.manual_seed(45042)
    m=Architecture(arm).cuda()
    opt=None if arm=="M0" else optimizer(m)
    train=get("A_train") if opt is not None else []
    val=get("A_val")
    counts=defaultdict(float)
    all_scores={}
    start_dir=target/"step_0"
    start_dir.mkdir()
    all_scores["0"]=validation(m,val,start_dir)
    if opt is not None:
        assert sha(D/"schedule.npy")==b["schedule_sha"]
        batches=np.load(D/"schedule.npy",allow_pickle=False)
        if arm=="M3":
            opts.append(b["m3_equal_flop_step"])
        with (target/"updates.jsonl").open("x",buffering=1) as file:
            for step,ron in enumerate(batches,1):
                if (step-1)%25==0:
                    meter0=check()
                x=one(m,opt,batch_list(train,ron))
                for k in ("input_tokens","next_labels","future_labels","total_labels","padded_input_tokens",
                          "estimated_train_flops","step_s","forward_s","backward_s","optimizer_s","data_s"):
                    counts[k]+=x[k]
                record(file,dict(step=step,**x,mem=torch.cuda.max_memory_allocated(),hardware=meter0))
                if step in opts or step==max_steps:
                    p=target/f"step_{step}"
                    p.mkdir()
                    all_scores[str(step)]=validation(m,val,p)
                    store(m,opt,p)
                    dump(p/"counts.json",dict(counts))
                    print(arm,step,all_scores[str(step)]["nll"],flush=True)
    dump(target/"receipt.json",dict(arm=arm,seed=PLAN["seed"],start_sha=START_SHA,wall_s=time.time()-now,
        updates=max_steps if arm!="M0" else 0,counts=dict(counts),validation=all_scores,
        peak_memory_allocated=torch.cuda.max_memory_allocated(),
        params=sum(p.numel() for p in m.parameters()),pid=os.getpid()))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("arm",choices=("bench","M0","M1","M2","M3","M3K2","M4"))
    a=p.parse_args().arm
    benchmark() if a=="bench" else train(a)
