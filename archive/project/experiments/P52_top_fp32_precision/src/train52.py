"""P50 TOP training with a frozen, paired change in target representation."""
import argparse
from collections import Counter
import hashlib
import random
import time

import numpy as np
import torch
from torch.nn import functional as F

from common52 import DATA, DESIGN, PLAN, ROOT, RUNS, digest, dump, load
from data45 import START, VOCAB, batch, get
from precision52 import pad_targets, scores
from top50 import TOP, listnet
from train45 import flops, optimizer, record, store
from resource52 import device, guard

ROLES=("header","node","u","v","period","eos")

def sync():
    torch.cuda.synchronize()
    return time.monotonic()

def target_load(split,arm,identity):
    p=DATA/f"targets_{split}.npz"
    assert digest(p)==identity["targets"][split]["sha256"]
    f=np.load(p,allow_pickle=False)
    dtype=np.float16 if arm=="T0" else np.float32
    # Rebuild the packed cache from the same archived integer distances for timing.
    begin=time.monotonic()
    values=scores(f["d"],4096,dtype)
    elapsed=time.monotonic()-begin
    assert np.array_equal(values,f["fp16" if arm=="T0" else "fp32"])
    d=f["d"]
    split_at=f["offsets"][1:-1]
    return np.split(values,split_at),np.split(d,split_at),elapsed

def model_identity(net):
    h=hashlib.sha256()
    for name,p in net.state_dict().items():
        h.update(name.encode())
        h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def rank_truth(q,d):
    """Strict earliest-arrival pairs, averaging predicted ties in signed ranks."""
    finite=d.ge(0)
    m=int(finite.sum(-1).max())
    order=d.masked_fill(~finite,32767).argsort(dim=-1)[...,:m]
    on=finite.gather(-1,order)
    ordered=q.gather(-1,order)
    earlier=ordered.unsqueeze(-1)
    later=ordered.unsqueeze(-2)
    pair=on.unsqueeze(-1)&on.unsqueeze(-2)
    upper=torch.ones((m,m),device=q.device,dtype=torch.bool).triu(diagonal=1)
    better=earlier.gt(later)
    tied=earlier.eq(later)
    denom=(pair&upper).sum((-1,-2))
    half_points=2*(better&pair&upper).sum((-1,-2))+(tied&pair&upper).sum((-1,-2))
    rank=(better&pair).sum(-1)+(tied&pair).sum(-1)*0.5-0.5
    n=on.sum(-1)
    center=(n-1).unsqueeze(-1)*0.5
    a=(rank-center).masked_fill(~on,0)
    b=(center-torch.arange(m,device=q.device)).masked_fill(~on,0)
    scale=(a.square().sum(-1)*b.square().sum(-1)).sqrt()
    corr=torch.where(scale>0,(a*b).sum(-1)/scale.clamp_min(1e-15),0)
    return half_points,denom,corr,scale>0

@torch.inference_mode()
def validation(net,rows,targets,dist,dev):
    net.eval()
    per=[]
    for lo in range(0,len(rows),PLAN["batch"]):
        ix=slice(lo,lo+PLAN["batch"])
        seq=rows[ix]
        x,y,roles,p,s,_=[v.to(dev) for v in batch(seq)]
        with torch.autocast("cuda",dtype=torch.bfloat16):
            z,q=net(x,p,s)
        q=q.float()
        valid=y.ne(-100)
        pad=pad_targets(targets[ix],y.shape[1]).to(dev)
        d=torch.full((*y.shape,len(VOCAB)),-1,dtype=torch.int16,device=dev)
        for i,v in enumerate(dist[ix]):
            d[i,:len(v)]=torch.from_numpy(v).to(dev)
        present=d.ge(0)
        assert torch.equal(present,pad.isfinite())
        ref=(4096-d.float()).masked_fill(~present,-torch.inf)
        nll=F.cross_entropy(z.float().transpose(1,2),y,ignore_index=-100,reduction="none")
        first=q.argmax(-1).eq(y)
        recall=present.gather(-1,q.topk(5,dim=-1).indices).sum(-1)
        # Calculate each chunk on valid true positions. Inactive pad positions score zero.
        combined=torch.zeros((y.shape[0],y.shape[1],4),dtype=torch.float64,device=dev)
        d0=d[valid]; q0=q[valid]
        values=[]
        for j in range(0,len(d0),256):
            k=slice(j,j+256)
            values.append(torch.stack(rank_truth(q0[k],d0[k]),dim=-1).double())
        combined[valid]=torch.cat(values)
        seqs=[]
        for name,mask in (("all",valid),("long",valid & (valid.sum(1)[:,None]>=PLAN["long_tokens"])),
                          ("structure",valid & roles.ge(1)&roles.le(4)),("reference",valid & (roles.eq(2)|roles.eq(3))),
                          *((role,roles.eq(i)) for i,role in enumerate(ROLES))):
            fields=[mask.sum(-1),(nll*mask).sum(-1),(first&mask).sum(-1),
                    (recall*mask).sum(-1),(present.sum(-1)*mask).sum(-1)]
            fields.extend((combined*mask.unsqueeze(-1)).sum(1).unbind(-1))
            seqs.append((name,torch.stack(fields,dim=-1).cpu().tolist()))
        losses=torch.stack([listnet(q,pad,"none").sum(-1),listnet(q,ref,"none").sum(-1)],dim=-1).cpu().tolist()
        for i,r in enumerate(seq):
            per.append(dict(group=r["group"],losses=losses[i],metrics={name:a[i] for name,a in seqs}))
    net.train()
    counts={}
    for key in per[0]["metrics"]:
        n,ll,top,rec,dc,pairs,possible,rho,rhon=np.sum([r["metrics"][key] for r in per],axis=0)
        counts[key]=dict(n=int(n),nll=float(ll/n) if n else None,top1=float(top/n) if n else None,
                         recall5=float(rec/dc) if dc else None,strict_pair_accuracy=float(pairs/2/possible) if possible else None,
                         spearman=float(rho/rhon) if rhon else None,finite_pairs=int(possible))
    total=counts["all"]["n"]
    loss_native,loss_ref=np.sum([r["losses"] for r in per],axis=0)/total
    return dict(metrics=counts,native_listnet=float(loss_native),reference_listnet=float(loss_ref),per_group=per)

def train(arm,s,smoke=False):
    now=time.monotonic()
    lock=load(DATA/"frozen_inputs.json")
    meta=lock["schedules"][str(s)]
    assert digest(START)==lock["initial_sha"]
    schedule=ROOT/meta["schedule"]
    assert digest(schedule)==meta["schedule_sha"]
    order=np.load(schedule,allow_pickle=False)
    dev=device()
    seed=meta["rng"]
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    net=TOP().to(dev)
    opt=optimizer(net)
    initial=model_identity(net)
    assert not opt.state
    data_train,data_val=get("A_train"),get("A_val")
    t_targets,_,c1=target_load("A_train",arm,lock)
    v_targets,v_dist,c2=target_load("A_val",arm,lock)
    if smoke:
        order=order[:PLAN["smoke_updates"]]
    out=RUNS/("smoke" if smoke else "train")/str(s)/arm
    out.mkdir(parents=True)
    torch.cuda.reset_peak_memory_stats()
    dump(out/"initial.json",dict(model_tensor_sha=initial,backbone_file_sha=lock["initial_sha"],seed=s,training_rng=seed,
         schedule_sha=meta["schedule_sha"],adam_empty=True,target_dtype=str(t_targets[0].dtype),
         gpu=str(torch.cuda.get_device_properties(0).uuid),amp="torch.bfloat16"))
    times=Counter()
    curve={}
    def save(step):
        p=out/f"step_{step}"
        p.mkdir()
        started=time.monotonic()
        v=validation(net,data_val,v_targets,v_dist,dev)
        dump(p/"validation.json",v)
        times["validation_s"]+=time.monotonic()-started
        started=time.monotonic()
        store(net,opt if step else None,p)
        times["checkpoint_s"]+=time.monotonic()-started
        curve[str(step)]={k:a for k,a in v.items() if k!="per_group"}
        print(s,arm,step,curve[str(step)]["metrics"]["all"], flush=True)
    if not smoke:
        save(0)
    with (out/"updates.jsonl").open("x",buffering=1) as stream:
        for step,ids in enumerate(order,1):
            if (step-1)%50==0:
                guard()
            begin=sync()
            bx=batch([data_train[int(i)] for i in ids])
            n=int(bx[1].ne(-100).sum())
            x,y,_,p,z,_=(v.to(dev) for v in bx)
            pad_start=sync()
            target=pad_targets([t_targets[i] for i in ids],y.shape[1]).to(dev)
            opt.zero_grad(set_to_none=True)
            p0=sync()
            with torch.autocast("cuda",dtype=torch.bfloat16):
                logits,q=net(x,p,z)
                main=F.cross_entropy(logits.float().transpose(1,2),y,ignore_index=-100)
                aux=listnet(q,target)
                loss=main+aux
            p1=sync()
            loss.backward()
            p2=sync()
            norm=torch.nn.utils.clip_grad_norm_(net.parameters(),PLAN["gradient_clip"],error_if_nonfinite=True)
            opt.step()
            p3=sync()
            rec=dict(input_tokens=n,next_labels=n,aux_positions=n,estimated_flops=flops("M1",y.shape[1],y.shape[0])+6*y.numel()*512*len(VOCAB),
                     setup_s=p0-begin,target_pad_transfer_zero_s=p0-pad_start,forward_s=p1-p0,
                     backward_s=p2-p1,optimizer_s=p3-p2,step_s=p3-begin)
            times.update(rec)
            record(stream,dict(step=step,ntp=float(main.detach()),top=float(aux.detach()),joint=float(loss.detach()),grad_norm=float(norm),**rec))
            if step==len(order) or (not smoke and step in PLAN["milestones"]):
                save(step)
    guard()
    if not smoke:
        assert times["input_tokens"]==times["aux_positions"]==meta["tokens"]
    dump(out/"receipt.json",dict(arm=arm,seed=s,updates=len(order),initial=initial,curve=curve,counts=dict(times),
         target_cpu_construct_s={"train":c1,"val":c2},wall_s=time.monotonic()-now,
         peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
         params=sum(p.numel() for p in net.parameters()),torch=torch.__version__,cuda=torch.version.cuda))

def check_pairs(smoke=False):
    ids=(42,43) if smoke else tuple(DESIGN["seeds"])
    for s in ids:
        runs=[RUNS/("smoke" if smoke else "train")/str(s)/a for a in ("T0","T1")]
        a,b=(load(p/"initial.json") for p in runs)
        assert {k:v for k,v in a.items() if k!="target_dtype"}=={k:v for k,v in b.items() if k!="target_dtype"}
        a,b=(load(p/"receipt.json") for p in runs)
        assert a["updates"]==b["updates"] and a["params"]==b["params"]
        for key in ("input_tokens","next_labels","aux_positions","estimated_flops"):
            assert a["counts"][key]==b["counts"][key]

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("arm",choices=["T0","T1"])
    p.add_argument("seed",type=int)
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    train(a.arm,a.seed,a.smoke)
