"""One-seed MDLM benchmark, training, validation and checkpointing."""
import argparse

import math
import os
import signal
import time

import numpy as np
import torch

from common60 import HERE, dump, load, require_gpu, sha, seed
from data60 import PAD, G, arrays
from mdlm60 import Denoiser, corrupt, diffusion_loss, time_sample


CFG=load("configs/benchmark.json")
TARGET_MEAN=-1.2037262
TARGET_SCALE=1.0476749


def config_model(device):
    torch.manual_seed(CFG["seed"])
    return Denoiser(CFG["width"],CFG["depth"],CFG["heads"]).to(device)


def step_args(ids,condition,indices,device,conditional):
    x=torch.from_numpy(ids[indices]).to(device=device,dtype=torch.long)
    x=x[:,:min(x.shape[1],8*math.ceil(int((ids[indices]!=PAD).sum(1).max())/8))]
    c=torch.from_numpy((condition[indices]-TARGET_MEAN)/TARGET_SCALE).to(device) if conditional else None
    return x,c


def send_batch(ids):
    count=len(ids)
    bucket=512
    size=CFG["batch"]
    order=np.random.default_rng(60042)
    lens=(ids!=PAD).sum(1)
    while True:
        a=order.permutation(count)
        chunks=[]
        for o in range(0,count,bucket):
            part=a[o:o+bucket]
            part=part[np.argsort(lens[part],kind="stable")]
            chunks.extend(part[j:j+size] for j in range(0,len(part),size))
        for j in order.permutation(len(chunks)):
            yield chunks[j]


def set_watchdog():
    if (HERE/"STOP").exists():
        raise RuntimeError("P60 local stop switch")
    def stop(signum,frame):
        raise TimeoutError(f"P60 stage interrupted by signal {signum}")
    signal.signal(signal.SIGTERM,stop)


def print_event(value):
    import json
    print(json.dumps(value,allow_nan=False),flush=True)


def saved(path,model):
    tmp=path.with_suffix(".pending")
    torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},tmp)
    tmp.replace(path)
    return sha(path)


@torch.no_grad()
def validate(model,split,device,conditional):
    ids,cond=arrays(split)
    rng=torch.Generator(device=device).manual_seed(seed("validation",split))
    model.eval()
    total_loss=total_tokens=0
    bins=torch.zeros(5,4,device=device,dtype=torch.long)
    endpoint_ids={G.stoi[k] for k in G.indices}
    period_ids={G.stoi[k] for k in G.labels}
    found=np.isin(ids[:,:-2],list(endpoint_ids)) & np.isin(ids[:,1:-1],list(endpoint_ids)) & np.isin(ids[:,2:],list(period_ids))
    for lo in range(0,len(ids),CFG["batch"]):
        ix=np.arange(lo,min(lo+CFG["batch"],len(ids)))
        x,c=step_args(ids,cond,ix,device,conditional)
        ts=(torch.arange(len(x),device=device)+.5)/len(x)
        # Cycle the time bins through different groups deterministically.
        ts=ts[torch.randperm(len(x),generator=rng,device=device)].clamp(min=.001)
        noisy,mask=corrupt(x,ts,rng)
        with torch.autocast(device.type,dtype=torch.bfloat16,enabled=(device.type=="cuda")):
            logits=model(noisy,c)
        loss=diffusion_loss(logits,x,mask,ts)
        count=int((x!=PAD).sum())
        total_loss+=count*float(loss)
        total_tokens+=count
        correct=(logits.argmax(-1)==x) & mask
        starts=torch.from_numpy(found[ix,:x.shape[1]-2]).to(device)
        all_hidden=starts & mask[:,:-2] & mask[:,1:-1] & mask[:,2:]
        all_correct=starts & correct[:,:-2] & correct[:,1:-1] & correct[:,2:]
        stat=torch.stack([p.sum(1) for p in (mask,correct,all_hidden,all_correct)],1)
        bins.index_add_(0,(ts*5).long(),stat)
    model.train()
    return dict(loss=total_loss/total_tokens,tokens=total_tokens,
                bins_masked_correct_full_edge_and_correct=bins.tolist())


def one_step(model,opt,x,c,rng,device):
    opt.zero_grad(set_to_none=True)
    t=time_sample(len(x),device,rng)
    xt,hidden=corrupt(x,t,rng)
    with torch.autocast(device.type,dtype=torch.bfloat16,enabled=device.type=="cuda"):
        logits=model(xt,c)
    loss=diffusion_loss(logits,x,hidden,t)
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),CFG["grad_clip"],error_if_nonfinite=True)
    opt.step()
    return loss.detach(),norm.detach()


def bench():
    require_gpu()
    set_watchdog()
    device=torch.device("cuda:0")
    model=config_model(device).train()
    opt=torch.optim.AdamW(model.parameters(),lr=CFG["lr_unlabelled"],fused=True)
    ids,y=arrays("B_external_train")
    sel=np.random.default_rng(6042).choice(len(ids),CFG["batch"]*30,replace=False).reshape(30,CFG["batch"])
    rng=torch.Generator(device=device).manual_seed(42)
    wall=[]
    event=[]
    losses=[]
    tokens=0
    for i,ix in enumerate(sel):
        x,c=step_args(ids,y,ix,device,False)
        start=time.monotonic()
        a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        a.record()
        loss,grad=one_step(model,opt,x,c,rng,device)
        b.record()
        b.synchronize()
        losses.append(float(loss))
        if i>=5:
            wall.append(time.monotonic()-start)
            event.append(a.elapsed_time(b))
            tokens+=int((x!=PAD).sum())
    rec=dict(status="PASS",pid=os.getpid(),physical=int(os.environ["P60_PHYSICAL_GPU"]),
             device=torch.cuda.get_device_name(0),params=sum(p.numel() for p in model.parameters()),
             update_p50_s=float(np.median(wall)),update_p95_s=float(np.quantile(wall,.95)),token_s=tokens/sum(wall),
             gpu_event_p50_ms=float(np.median(event)),peak_allocated_bytes=torch.cuda.max_memory_allocated(),
             peak_reserved_bytes=torch.cuda.max_memory_reserved(),losses=losses)
    assert np.isfinite(losses).all()
    dump("metrics/benchmark.json",rec)
    print_event(rec)


def train():
    require_gpu()
    set_watchdog()
    plan=load("configs/train_frozen.json")
    assert sha(HERE/"manifests/data_receipt.json")==plan["data_receipt_sha256"]
    assert sha(HERE/"metrics/benchmark.json")==plan["benchmark_sha256"]
    device=torch.device("cuda:0")
    model=config_model(device).train()
    rng=torch.Generator(device=device).manual_seed(60042)
    begun=time.monotonic()
    print_event(dict(pid=os.getpid(),host="compute-2",physical=os.environ["P60_PHYSICAL_GPU"],
                     model_params=sum(p.numel() for p in model.parameters())))
    records={}
    for stage,n in (("unlabelled",plan["unlabelled_steps"]),("conditioned",plan["conditioned_steps"])):
        conditional=stage=="conditioned"
        tr,va=("A_train","A_val") if conditional else ("B_external_train","B_external_validation")
        ids,cond=arrays(tr)
        opt=torch.optim.AdamW(model.parameters(),lr=CFG["lr_"+stage],weight_decay=CFG["weight_decay"],fused=True)
        batches=send_batch(ids)
        milestones={0,n//4,n//2,3*n//4,n}
        best=float("inf")
        best_path=None
        batch_tokens=0
        tic=time.monotonic()
        for i in range(n+1):
            if i%20==0:
                if (HERE/"STOP").exists() or time.monotonic()-begun>CFG["train_hard_seconds"]-120:
                    raise TimeoutError("P60 training limit")
            if i in milestones:
                stats=validate(model,va,device,conditional)
                path=HERE/"checkpoints"/f"{stage}_{i:05}.pt"
                rec=dict(stage=stage,step=i,sha256=saved(path,model),val=stats,path=path.name,
                         elapsed_s=time.monotonic()-tic,trained_nonpad_tokens=batch_tokens,
                         peak_vram_bytes=torch.cuda.max_memory_allocated())
                print_event(rec)
                records.setdefault(stage,[]).append(rec)
                dump("metrics/training_progress.json",records)
                if stats["loss"]<best:
                    best=stats["loss"]
                    best_path=path
            if i==n:
                break
            ix=next(batches)
            x,c=step_args(ids,cond,ix,device,conditional)
            lr=CFG["lr_"+stage]*min(1,(i+1)/100)*(.2+.8*.5*(1+math.cos(math.pi*i/n)))
            opt.param_groups[0]["lr"]=lr
            loss,grad=one_step(model,opt,x,c,rng,device)
            batch_tokens+=int((ids[ix]!=PAD).sum())
            if i%50==0:
                print_event(dict(stage=stage,step=i+1,train_loss=float(loss),grad_norm=float(grad),lr=lr,
                                 elapsed_s=time.monotonic()-tic))
        model.load_state_dict(torch.load(best_path,weights_only=True,map_location=device),strict=True)
        dump(f"metrics/best_{stage}.json",dict(path=best_path.name,sha256=sha(best_path),loss=best))
    dump("metrics/training_receipt.json",dict(status="PASS",elapsed_s=time.monotonic()-begun,training_seed=42,
         physical=int(os.environ["P60_PHYSICAL_GPU"]),records=records))
    print_event(dict(status="COMPLETE",elapsed_s=time.monotonic()-begun))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("stage",choices=("bench","train"))
    args=cli.parse_args()
    if args.stage=="bench":
        bench()
    else:
        train()
