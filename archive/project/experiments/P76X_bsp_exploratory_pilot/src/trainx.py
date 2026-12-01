"""P76-X experiments with shared initialization, matched schedule, and resumable AdamW."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import random
import subprocess
import time

import numpy as np
import torch
from torch.nn import functional as F

from bsp import BidirectionalMatterGPT, PropertyNormalization
from arch46 import Replica
from data45 import BOS, EOS, START, START_SHA, batch, get, sha
from mtp45 import loss as mtp_loss

OUT = Path(__file__).resolve().parents[1]
DESIGN = json.loads((OUT/"configs/design.json").read_text())
ARMS = ("A1","A2","A3","A4")
P46 = OUT.parent/"P46_mtp_k2_replication"
SCHEDULE = P46/"data/schedule_42.npy"


def dump(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+".partial")
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)


def line(path,data):
    with path.open("a",buffering=1) as f:
        print(json.dumps(data,allow_nan=False),file=f,flush=True)


def bind():
    assert torch.cuda.device_count()==1
    device=torch.cuda.get_device_properties(0)
    assert "H20" in device.name and str(device.uuid).removeprefix("GPU-")==os.environ["CUDA_VISIBLE_DEVICES"].removeprefix("GPU-")
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    free,total=torch.cuda.mem_get_info()
    per_process=min(free-2*(1<<30),16*(1<<30))
    if per_process<10*(1<<30):
        raise RuntimeError("Insufficient free memory for frozen batch size under shared GPU")
    torch.cuda.set_per_process_memory_fraction(per_process/total)
    line(OUT/"logs/gpu_observations.jsonl",dict(event="bind",time=time.time(),uuid=str(device.uuid),free_bytes=free,total_bytes=total,allocator_limit=per_process))


def budget():
    if time.time()>=float(os.environ["P76X_DEADLINE_EPOCH"]):
        raise TimeoutError("Authorized GPU time bound reached")


def sample_gpu(tag):
    try:
        r=subprocess.run(["nvidia-smi","--query-gpu=index,uuid,utilization.gpu,memory.used,memory.free",
                          "--format=csv,noheader,nounits"],capture_output=True,text=True,timeout=6,check=True)
        processes=subprocess.run(["nvidia-smi","--query-compute-apps=gpu_uuid,pid,used_memory","--format=csv,noheader,nounits"],
                                 capture_output=True,text=True,timeout=6,check=True)
        uid=os.environ["CUDA_VISIBLE_DEVICES"]
        line(OUT/"logs/gpu_observations.jsonl",dict(event=tag,time=time.time(),pid=os.getpid(),
            device=[v.strip() for v in r.stdout.splitlines() if uid in v],
            compute=[v.strip() for v in processes.stdout.splitlines() if uid in v]))
    except (subprocess.TimeoutExpired,subprocess.CalledProcessError) as e:
        line(OUT/"logs/gpu_observations.jsonl",dict(event=tag,time=time.time(),error=repr(e)))


def seed():
    v=DESIGN["seed"]
    torch.manual_seed(v)
    torch.cuda.manual_seed(v)
    random.seed(v)
    np.random.seed(v)


def inputs():
    train=get("A_train")
    val=get("A_val")
    lock=json.loads((P46/"data/design_manifest.json").read_text())
    assert sha(SCHEDULE)==lock["schedules"]["42"]["sha"] and sha(START)==START_SHA
    seq=np.load(SCHEDULE,allow_pickle=False)
    y=torch.tensor([[r["energy"]] for r in train])
    norm=PropertyNormalization.fit(y,torch.isfinite(y))
    for panel in (train,val):
        if any(not 3<=len(r["ids"])<=416 or r["ids"][0]!=BOS or r["ids"][-1]!=EOS for r in panel):
            raise ValueError("Frozen sequence violates the native generation contract")
    rng=np.random.default_rng(760842)
    properties=np.asarray([r["energy"] for r in train])
    shuffle_map=seq.copy()
    for i,idx in enumerate(seq):
        eligible=np.flatnonzero([len(train[int(j)]["ids"])<=415 for j in idx])
        if len(eligible)>1:
            permutation=rng.permutation(eligible)
            while np.any(permutation==eligible):
                permutation=rng.permutation(eligible)
            shuffle_map[i,eligible]=idx[permutation]
    shuffled=properties[shuffle_map]
    return train,val,seq,norm,shuffled,shuffle_map


def make_model(arm,norm):
    if arm in ("A3","A4"):
        # Use the native P46 base without letting an auxiliary constructor advance the task RNG.
        base=Replica("M1",42).base
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7601842)
            model=BidirectionalMatterGPT(base,norm,bos=BOS,eos=EOS,hidden_width=128)
        return model
    return Replica("M3" if arm=="A2" else "M1",42)


def backbone(model):
    return model.backbone if isinstance(model,BidirectionalMatterGPT) else model.base


def make_optimizer(model):
    return torch.optim.AdamW([
        {"params":[x for x in model.parameters() if x.ndim>1],"weight_decay":DESIGN["weight_decay"]},
        {"params":[x for x in model.parameters() if x.ndim<=1],"weight_decay":0.}],
        lr=DESIGN["lr"],betas=tuple(DESIGN["betas"]),fused=True)


def tensors(rows,props=None):
    x,y,_r,p,s,flip=batch(rows)
    mask=[i for i,r in enumerate(rows) if len(r["ids"])<=415]
    eligible=[rows[i]["ids"] for i in mask]
    if not eligible:
        raise ValueError("All reverse samples exceed the native position table")
    lengths=torch.tensor([len(ids) for ids in eligible],dtype=torch.long)
    width=int(lengths.max())
    structures=torch.tensor([ids+[EOS]*(width-len(ids)) for ids in eligible])
    target=p[mask] if props is None else torch.as_tensor(props,dtype=torch.float32)[mask,None]
    return tuple(v.cuda() for v in (x,y,p,s,flip,structures,lengths,target))


def forward_losses(model,arm,vals,weight):
    x,y,p,s,flip,seq,lens,target=vals
    if arm in ("A3","A4"):
        return model.training_loss(x,y,prop=p,sym=s,structure=seq,lengths=lens,labels=target,
                                   present=torch.isfinite(target),weight=weight)
    total,parts=mtp_loss(model,x,y,p,s,flip)
    return total,parts[0],parts[1] if len(parts)>1 else None


def train_one(model,opt,arm,rows,target,weight):
    st=time.perf_counter()
    vals=tensors(rows,target if arm=="A4" else None)
    opt.zero_grad(set_to_none=True)
    beg,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    beg.record()
    with torch.autocast("cuda",dtype=torch.bfloat16):
        total,gen,aux=forward_losses(model,arm,vals,weight)
    if not torch.isfinite(total):
        raise FloatingPointError("Nonfinite loss")
    total.backward()
    norms={}
    shared=backbone(model)
    for key,module in (("backbone",shared),("property_head",getattr(model,"property_head",None))):
        grads=[p.grad.detach().float().norm() for p in module.parameters() if p.grad is not None] if module else []
        norms[key]=torch.linalg.vector_norm(torch.stack(grads)) if grads else None
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),DESIGN["gradient_clip"],error_if_nonfinite=True)
    opt.step()
    end.record()
    end.synchronize()
    return dict(total=float(total.detach()),generation=float(gen.detach()),auxiliary=float(aux.detach()) if aux is not None else None,
                global_grad_norm=float(norm),backbone_grad_norm=float(norms["backbone"]),property_head_grad_norm=float(norms["property_head"]) if norms["property_head"] is not None else None,
                gpu_event_s=beg.elapsed_time(end)/1000,step_wall_s=time.perf_counter()-st,
                tokens=int(vals[1].ne(-100).sum()))


@torch.no_grad()
def validate(model,rows,quick=False):
    if quick:
        rows=rows[:96]
    model.eval()
    nll,nt,mae,nn=0.,0,0.,0
    for i in range(0,len(rows),DESIGN["train_batch"]):
        budget()
        x,y,p,s,flip,seq,lens,target=tensors(rows[i:i+DESIGN["train_batch"]])
        with torch.autocast("cuda",dtype=torch.bfloat16):
            z=backbone(model)(x,prop=p,sym=s)[0]
            nll+=float(F.cross_entropy(z.float().transpose(1,2),y,ignore_index=-100,reduction="sum"))
            nt+=int(y.ne(-100).sum())
            if hasattr(model,"property_head"):
                pred=model.predict(seq,lens).float()*model.normalization.scale+model.normalization.mean
                mae+=float((pred-target).abs().sum())
                nn+=len(pred)
    model.train()
    return dict(nll=nll/nt,property_mae=mae/nn if nn else None,tokens=nt,n=len(rows))


def gradient_probe(model,rows,weight,shuffled=None):
    vals=tensors(rows,shuffled)
    x,y,p,s,_,seq,lens,z=vals
    model.eval()
    params=list(model.backbone.named_parameters())
    with torch.autocast("cuda",dtype=torch.bfloat16):
        gen=model.generate_forward(x,y,prop=p,sym=s)[1]
        value=model.predict(seq,lens)
        aux=model.property_loss(value,z,torch.isfinite(z))
    g=torch.autograd.grad(gen,[p for _,p in params],allow_unused=True)
    d=torch.autograd.grad(aux,[p for _,p in params],allow_unused=True)
    sums=defaultdict(lambda:torch.zeros(3,device="cuda"))
    for (k,_),a,b in zip(params,g,d,strict=True):
        kl=k.split(".")
        scope=".".join(kl[:2]) if kl[0] in ("blocks_1","blocks_2") else kl[0]
        a=a.detach().float() if a is not None else None
        b=b.detach().float() if b is not None else None
        values=torch.stack([a.square().sum() if a is not None else sums[scope][0]*0,
                            b.square().sum() if b is not None else sums[scope][1]*0,
                            (a*b).sum() if a is not None and b is not None else sums[scope][2]*0])
        sums[scope]+=values
        sums["all"]+=values
    model.train()
    defs={}
    for k,v in sums.items():
        aa,bb,ab=v.tolist()
        na,nb=math.sqrt(aa),math.sqrt(bb)
        defs[k]=dict(gen_norm=na,property_norm=nb,cosine=ab/(na*nb) if na and nb else None,
                     weighted_ratio=weight*nb/na if na else None)
    return defs


def ckpt(path,model,opt,step,totals):
    for p in model.parameters():
        if not torch.isfinite(p).all():
            raise FloatingPointError("Checkpoint contains nonfinite parameter")
    pending=path.with_suffix(".partial")
    state=dict(model=model.state_dict(),optimizer=opt.state_dict(),step=step,totals=totals,
               cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state())
    torch.save(state,pending)
    pending.replace(path)


def resume(path,model,opt):
    z=torch.load(path,map_location="cpu",weights_only=True)
    model.load_state_dict(z["model"],strict=True)
    opt.load_state_dict(z["optimizer"])
    torch.set_rng_state(z["cpu_rng"])
    torch.cuda.set_rng_state(z["cuda_rng"])
    return z


def deltas(model,initial):
    b=backbone(model).state_dict()
    result=defaultdict(float)
    for k,v in initial.items():
        a=b[k].detach().cpu().float()-v.float()
        result[k.split(".")[0]]+=float(a.square().sum())
    return {k:math.sqrt(v) for k,v in result.items()}


def smoke_and_benchmark(train,val,schedule,norm,shuffled):
    results=[]
    for arm in ARMS:
        budget()
        seed()
        model=make_model(arm,norm).cuda().train()
        opt=make_optimizer(model)
        ids=schedule[0][:4]
        small=[train[int(i)] for i in ids]
        smoke=train_one(model,opt,arm,small,shuffled[0,:4],.3)
        if arm=="A3":
            vals=tensors(small)
            model.eval()
            with torch.inference_mode():
                actual=model.predict(vals[5],vals[6]).detach().clone()
                old_prop=model.backbone.prop_nn.weight.clone()
                old_sym=model.backbone.sym_nn.weight.clone()
                model.backbone.prop_nn.weight.fill_(float("nan"))
                model.backbone.sym_nn.weight.fill_(float("nan"))
                tested=model.predict(vals[5],vals[6])
                model.backbone.prop_nn.weight.copy_(old_prop)
                model.backbone.sym_nn.weight.copy_(old_sym)
                assert torch.equal(actual,tested)
            path=OUT/"training/smoke_A3.pt"
            ckpt(path,model,opt,1,{"test":True})
            state=resume(path,model,opt)
            with torch.inference_mode():
                assert state["step"]==1 and torch.equal(actual,model.predict(vals[5],vals[6]))
            model.train()
        torch.cuda.reset_peak_memory_stats()
        rows=[]
        for j,batch_idx in enumerate(schedule[:DESIGN["gpu_benchmark_updates"]]):
            budget()
            rows.append(train_one(model,opt,arm,[train[int(i)] for i in batch_idx],shuffled[j],.3))
        mean=lambda k:float(np.mean([r[k] for r in rows[3:]]))
        results.append(dict(arm=arm,smoke=smoke,benchmark=rows,mean_event_s=mean("gpu_event_s"),
                            mean_wall_s=mean("step_wall_s"),peak_reserved=torch.cuda.max_memory_reserved()))
        print("BENCH",arm,mean("step_wall_s"),mean("gpu_event_s"),flush=True)
        del model,opt
        torch.cuda.empty_cache()
    dump(OUT/"training/benchmark.json",results)


def dev(train,val,schedule,norm,shuffled):
    results=[]
    for k in DESIGN["lambda_grid"]:
        budget()
        seed()
        m=make_model("A3",norm).cuda().train()
        o=make_optimizer(m)
        trace=[]
        for step,idx in enumerate(schedule[:DESIGN["lambda_dev_updates"]],1):
            budget()
            trace.append(train_one(m,o,"A3",[train[int(i)] for i in idx],None,k))
        score=validate(m,val)
        grads=gradient_probe(m,[train[int(i)] for i in schedule[0][:8]],k)
        results.append(dict(weight=k,validation=score,gradient=grads,updates=trace))
        dump(OUT/"training/lambda_dev.json",results)
        print("LAMBDA",k,score,grads["all"],flush=True)
        del m,o
        torch.cuda.empty_cache()
    # First honor the observed auxiliary-gradient scale, then use Validation NLL.
    # Near-best validation models within .002 NLL are resolved by reverse MAE.
    stable=[r for r in results if .01<=r["gradient"]["all"]["weighted_ratio"]<=2.]
    candidates=stable or results
    best=min(r["validation"]["nll"] for r in candidates)
    choice=min((r for r in candidates if r["validation"]["nll"]<=best+.002),
               key=lambda r:(r["validation"]["property_mae"],r["weight"]))
    return choice["weight"]


def formal(arm,train,val,schedule,norm,shuffled,lock):
    budget()
    seed()
    folder=OUT/"training"/arm
    folder.mkdir(exist_ok=True)
    model=make_model(arm,norm).cuda().train()
    opt=make_optimizer(model)
    initial={k:v.detach().cpu().clone() for k,v in backbone(model).state_dict().items()}
    t0=time.time()
    if (folder/"done.json").exists():
        return
    latest=folder/"resume.pt"
    totals=dict(event_s=0.,wall_s=0.,tokens=0,matched=None)
    last=0
    if latest.exists():
        r=resume(latest,model,opt)
        last,totals=r["step"],r["totals"]
        del r
    else:
        baseline=validate(model,val)
        dump(folder/"validation_0.json",baseline)
        ckpt(folder/"step_0.pt",model,opt,0,totals)
    for n,idx in enumerate(schedule[last:lock["updates"]],last+1):
        budget()
        capture=totals["matched"] is None and totals["event_s"]+4*lock["bench_means_event"][arm]>=lock["equal_event_s"]
        # Once close to the shared clock, retain the previous state file on the
        # first overshoot. This avoids selecting a checkpoint after the budget.
        if capture:
            ckpt(folder/"equal_candidate.pt",model,opt,n-1,totals)
        result=train_one(model,opt,arm,[train[int(i)] for i in idx],shuffled[n-1],lock["lambda"])
        for k,s in (("event_s","gpu_event_s"),("wall_s","step_wall_s"),("tokens","tokens")):
            totals[k]+=result[s]
        line(folder/"updates.jsonl",dict(step=n,**result,cumulative_event_s=totals["event_s"]))
        if totals["matched"] is None and totals["event_s"]>=lock["equal_event_s"]:
            candidate=folder/"equal_candidate.pt"
            if not candidate.exists() or not capture:
                raise RuntimeError("A single step crossed the clock lookahead without a checkpoint")
            equal_path=folder/"equal.pt"
            candidate.replace(equal_path)
            totals["matched"]=n-1
        if n in lock["milestones"]:
            v=validate(model,val)
            dump(folder/f"validation_{n}.json",v)
            if arm in ("A3","A4"):
                q=schedule[0][:8]
                s=shuffled[0,:8] if arm=="A4" else None
                gp=gradient_probe(model,[train[int(i)] for i in q],lock["lambda"],s)
                dump(folder/f"gradient_{n}.json",gp)
            ckpt(folder/f"step_{n}.pt",model,opt,n,totals)
            print("TRAIN",arm,n,v,round(totals["event_s"],2),flush=True)
        if n%100==0 or n==lock["updates"]:
            ckpt(latest,model,opt,n,totals)
        if n%250==0:
            sample_gpu(arm+":"+str(n))
    if totals["matched"] is None:
        totals["matched"]=lock["updates"]
        os.link(folder/f"step_{lock['updates']}.pt",folder/"equal.pt")
    eq=torch.load(folder/"equal.pt",map_location="cpu",weights_only=True)
    eq_metrics=dict(step=eq["step"],event_s=eq["totals"]["event_s"],tokens=eq["totals"]["tokens"])
    del eq
    dump(folder/"done.json",dict(arm=arm,updates=lock["updates"],held_wall_s=time.time()-t0,totals=totals,
        equal_budget=eq_metrics,parameter_delta_l2=deltas(model,initial),params=sum(p.numel() for p in model.parameters()),
        peak_reserved=torch.cuda.max_memory_reserved()))
    del model,opt
    torch.cuda.empty_cache()


def main():
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("static","benchmark","develop","formal"))
    p.add_argument("--arm",choices=ARMS)
    args=p.parse_args()
    if args.mode!="static":
        budget()
        bind()
    train,val,schedule,norm,shuffled,perm=inputs()
    dump(OUT/"manifests/train_data_identity.json",dict(start=str(START),start_sha=START_SHA,schedule_sha=sha(SCHEDULE),
        train_n=len(train),val_n=len(val),mean=norm.mean.tolist(),sd=norm.scale.tolist(),
        train_groups=[r["group"] for r in train],val_groups=[r["group"] for r in val],
        context_max=max(len(r["ids"]) for r in train+val),
        reverse_too_long=[r["group"] for r in train+val if len(r["ids"])>415],
        shuffle_map_sha=sha256(perm.tobytes()).hexdigest(),
        reverse_only_per_batch_marginal_identical=True,
        generation_labels_equal_across_arms=True))
    if args.mode=="benchmark":
        smoke_and_benchmark(train,val,schedule,norm,shuffled)
    if args.mode=="develop":
        selected=dev(train,val,schedule,norm,shuffled)
        dump(OUT/"training/lambda_selection.json",dict(lambda_selected=selected,scope="A_val only"))
    if args.mode=="formal":
        lock=json.loads((OUT/"configs/execution_lock.json").read_text())
        for arm in (args.arm,) if args.arm else ARMS:
            formal(arm,train,val,schedule,norm,shuffled,lock)


if __name__=="__main__":
    main()
