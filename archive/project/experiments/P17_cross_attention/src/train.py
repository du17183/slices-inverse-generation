"""Fixed-update, paired continuation and pilot engineering gate."""
import argparse
import math
import os
import time

import torch
from torch import nn
from torch.nn import functional as F

from core import (HERE, PLAN, build, dump, read, set_seed, sha, tensors, vocab_for)

DEVICE="cuda:0"


def optimizer(model):
    by_decay={True:[],False:[]}
    for module in model.modules():
        for name, param in module.named_parameters(recurse=False):
            by_decay[isinstance(module,nn.Linear) and name=="weight"].append(param)
    assert sum(len(x) for x in by_decay.values())==len(list(model.parameters()))
    spec=PLAN["optimizer"]
    return torch.optim.AdamW([{"params":by_decay[True],"weight_decay":spec["decay"]},
                              {"params":by_decay[False],"weight_decay":0.}],
                              lr=spec["lr"],betas=tuple(spec["betas"]),fused=True)


def measure(model,batch,eos,diagnose=False):
    model.eval()
    n=0
    total=0.
    kept=0
    loss_kept=0.
    perturbed=[0.]*batch[2].shape[1]
    with torch.inference_mode():
        for start in range(0,len(batch[0]),16):
            x,y,p,s=(v[start:start+16] for v in batch)
            z=model(x,prop=p,sym=s)[0]
            loss=F.cross_entropy(z.transpose(1,2),y,reduction="none")
            masked=(y.eq(eos).cumsum(-1)-y.eq(eos).long()).eq(0)
            n+=y.numel()
            kept+=int(masked.sum())
            total+=loss.sum().item()
            loss_kept+=loss[masked].sum().item()
            if diagnose:
                for j in range(p.shape[1]):
                    altered=p.clone()
                    altered[:,j]+=0.5
                    z2=model(x,prop=altered,sym=s)[0]
                    delta=F.cross_entropy(z2.transpose(1,2),y,reduction="none")-loss
                    perturbed[j]+=delta[masked].sum().item()
    return dict(native_ce=total/n,content_eos_ce=loss_kept/kept,n=n,content_eos_n=kept,
                delta_ce_plus_half=[v/kept for v in perturbed] if diagnose else None)


def schedule(n_rows,seed):
    g=torch.Generator().manual_seed(2711220000+seed)
    needed=PLAN["updates"]*PLAN["batch"]
    data=[]
    while sum(len(x) for x in data)<needed:
        data.append(torch.randperm(n_rows,generator=g))
    return torch.cat(data)[:needed].reshape(PLAN["updates"],PLAN["batch"])


def gradients(model):
    groups={}
    for name,p in model.named_parameters():
        if p.grad is None:
            continue
        if not name.startswith(("memory.","modules_by_site.")):
            continue
        family=name.split(".")[0] if name.startswith("memory.") else name.split(".")[2]
        groups.setdefault(family,[]).append(p.grad.float().norm())
    return {k:torch.stack(v).norm().item() for k,v in groups.items()}


def attention_receipt(model,data,eos):
    if not hasattr(model,"modules_by_site"):
        return {}
    torch.cuda.synchronize()
    model.eval()
    x,y,p,s=(item[:16] for item in data)
    with torch.inference_mode():
        _,_,d,_=model(x,prop=p,sym=s,inspect=True)
    nonpadding=(y.eq(eos).cumsum(-1)-y.eq(eos).long()).eq(0)
    summary={}
    for site, values in d.items():
        by_position={}
        for lo,hi in ((0,32),(32,64),(64,128),(128,256),(256,415)):
            active=nonpadding[:,lo:hi]
            if not active.any():
                continue
            a=values["attention"]
            gates=values["gate"]
            receipt=dict(tokens=int(active.sum()))
            if a is not None:
                sliced=a.mean(1)[:,1+lo:1+hi][active]
                receipt.update(property_attention_mean=sliced.mean(0).tolist(),
                               property_attention_sd=sliced.std(0,unbiased=False).tolist())
            if gates is not None:
                xg=gates[:,1+lo:1+hi][active].float().flatten()
                receipt.update(gate_mean=float(xg.mean()),gate_sd=float(xg.std(unbiased=False)),
                               gate_q05_q50_q95=torch.quantile(xg,torch.tensor([.05,.5,.95],device=xg.device)).tolist())
            by_position[f"{lo}:{hi}"]=receipt
        summary[site]=by_position
    return summary


def main():
    a=argparse.ArgumentParser()
    a.add_argument("task",choices=("eform","bandgap","joint"))
    a.add_argument("seed",type=int,choices=(42,43,44))
    a.add_argument("arm",choices=("M1","M2","M3","M4"))
    arg=a.parse_args()
    assert os.environ["CUDA_VISIBLE_DEVICES"] in {"3","4"}
    assert torch.cuda.device_count()==1 and torch.cuda.get_device_name(0)=="NVIDIA H20"
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    folder=HERE/"runs"/arg.task/str(arg.seed)/arg.arm
    folder.mkdir(parents=True)
    stats=read(HERE/"configs/normalization_train_only.json")
    model, provenance=build(arg.task,arg.seed,arg.arm,stats)
    model=model.to(DEVICE)
    train,val=(tuple(x.to(DEVICE) for x in tensors(s,arg.task,arg.seed)) for s in ("train","val"))
    ids=schedule(len(train[0]),arg.seed)
    dump(folder/"train_permutations.json",ids.tolist())
    ids=ids.to(DEVICE)
    eos=vocab_for(arg.task,arg.seed)["<"]
    parameter_start={n:p.detach().cpu().clone() for n,p in model.named_parameters()}
    before=measure(model,val,eos)
    opt=optimizer(model)
    torch.cuda.synchronize()
    started=time.monotonic()
    rng=2711210000+arg.seed
    set_seed(rng)
    config=dict(task=arg.task,training_seed=arg.seed,arm=arg.arm,step_rng=rng,base_weight_sha=provenance["weight_sha256"],
                base_split_sha=provenance["split_manifest_sha256"],parameters=sum(p.numel() for p in model.parameters()),
                settings=PLAN,amp="bfloat16",optimizer="fresh_fused_adamw",
                gpu=os.environ["CUDA_VISIBLE_DEVICES"],gpu_uuid=str(torch.cuda.get_device_properties(0).uuid))
    dump(folder/"config.json",config)
    losses=[]
    gradients_at={}
    optplan=PLAN["optimizer"]
    model.train()
    with (folder/"updates.jsonl").open("x",buffering=1) as log:
        import json
        for i, row in enumerate(ids):
            if i<optplan["warmup"]:
                lr=optplan["lr"]*(i+1)/optplan["warmup"]
            else:
                fraction=(i-optplan["warmup"])/(len(ids)-optplan["warmup"]-1)
                lr=optplan["lr_floor"]+(optplan["lr"]-optplan["lr_floor"])*(.5+.5*math.cos(math.pi*fraction))
            for group in opt.param_groups:
                group["lr"]=lr
            x,y,p,s=(item[row] for item in train)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                loss=model(x,targets=y,prop=p,sym=s)[1]
            loss.backward()
            norm=nn.utils.clip_grad_norm_(model.parameters(),optplan["clip"],error_if_nonfinite=True)
            nloss=loss.item()
            assert math.isfinite(nloss)
            opt.step()
            losses.append(nloss)
            entry=dict(step=i+1,loss=nloss,lr=lr,norm=norm.item())
            if i in (0,1,4,24,49,99,199,299,399,499):
                entry["extension_gradients"]=gradients(model)
                gradients_at[str(i+1)]=entry["extension_gradients"]
            log.write(json.dumps(entry,allow_nan=False)+"\n")
            if (i+1)%100==0:
                print(arg.task,arg.seed,arg.arm,i+1,sum(losses[-100:])/100,round(time.monotonic()-started,2),flush=True)
    torch.cuda.synchronize()
    train_wall=time.monotonic()-started
    after=measure(model,val,eos,diagnose=True)
    diag=attention_receipt(model,val,eos)
    base_deltas={}
    added_deltas={}
    for name,param in model.named_parameters():
        target=added_deltas if name.startswith(("memory.","modules_by_site.")) else base_deltas
        target[name]=(param.detach().cpu()-parameter_start[name]).abs().max().item()
    Checks=dict(steps=len(losses)==PLAN["updates"],training_loss=sum(losses[-50:])<sum(losses[:50]),
                finite_validation=math.isfinite(after["native_ce"]),base_updated=max(base_deltas.values())>0)
    if arg.arm!="M1":
        final_grad=gradients_at["500"]
        Checks["output_updated"]=all(value>0 for name,value in added_deltas.items() if name.endswith("output.weight"))
        Checks["memory_gradient"]=final_grad["memory"]>0
        if arg.arm=="M3":
            Checks["gate_updated"]=final_grad["gate"]>0 and any(v>0 for n,v in added_deltas.items() if ".gate." in n)
        if arg.arm!="M4":
            # For single properties the attention distribution is a constant
            # singleton. Value/output learn even if Q/K gradients are zero.
            Checks["value_gradient"]=final_grad["value"]>0
            if arg.task=="joint":
                Checks["joint_key_gradient"]=final_grad["key"]>0
    destination=folder/"model.pt"
    torch.save(model.state_dict(),destination.with_suffix(".partial"))
    destination.with_suffix(".partial").rename(destination)
    dump(folder/"training.json",dict(steps=len(losses),weight_sha=sha(destination),before=before,after=after,
        train_wall_s=train_wall,first50=sum(losses[:50])/50,last50=sum(losses[-50:])/50,
        gradient_log=gradients_at,activation_summary=diag,maximum_changes_base=base_deltas,
        maximum_changes_extensions=added_deltas,checks=Checks,passed=all(Checks.values()),
        peak_allocated_bytes=torch.cuda.max_memory_allocated()))
    if arg.task=="joint" and arg.seed==42 and arg.arm!="M4" and not all(Checks.values()):
        raise RuntimeError(f"Pilot engineering stop: {Checks}")


if __name__=="__main__":
    main()
