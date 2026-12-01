"""Measure token accuracy, probability roles, and actual learned operator states on CPU."""
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
import torch

from common87 import *
seed=int(sys.argv[1])
OUT=activate(seed)
from probability86 import evaluate as probability,groups,model
from accuracy86 import evaluate as accuracy
from data45 import ROLES,batch
from modules86 import Filter

@torch.inference_mode()
def gate_stats(net,batches):
    values=defaultdict(list)
    names={}
    handles=[]
    current_role=[None]
    for name,mod in net.named_modules():
        if not name.endswith(".gate") or not isinstance(mod,torch.nn.Linear):
            continue
        names[name]=mod.out_features
        def save(_, __, y, key=name):
            roles=current_role[0]
            assert y.shape[1]==roles.shape[1]+1
            values[key].append((y[:,1:].relu().reshape(-1,y.shape[-1]).cpu().numpy(),roles.flatten().numpy()))
        handles.append(mod.register_forward_hook(save))
    assert handles
    try:
        for x,y,role,p,s,_ in batches:
            current_role[0]=role
            net(x,prop=p,sym=s)
    finally:
        for handle in handles:
            handle.remove()
    out={}
    for name,group in values.items():
        v=np.concatenate([a for a,_ in group],axis=0)
        r=np.concatenate([b for _,b in group],axis=0)
        assert v.shape[1]==names[name] and np.isfinite(v).all()
        all_rows=v[r>=0]
        out[name]=dict(n=len(all_rows),mean_per_head=all_rows.mean(axis=0).tolist(),
                      q05_per_head=np.quantile(all_rows,.05,axis=0).tolist(),
                      q95_per_head=np.quantile(all_rows,.95,axis=0).tolist(),
                      zero_per_head=(all_rows==0).mean(axis=0).tolist(),
                      role_mean={label:v[r==i].mean(0).tolist() for i,label in enumerate(ROLES) if (r==i).any()})
    return out

@torch.inference_mode()
def ema_stats(net,batches):
    out={}
    samples=defaultdict(list)
    calls=[]
    for name,m in net.named_modules():
        if not isinstance(m,Filter):
            continue
        decay=1-m.alpha.sigmoid()*m.delta.sigmoid()
        half=torch.log(torch.full_like(decay,.5))/torch.log(decay)
        k=m.coeff().detach().to(torch.float64)
        out[name]=dict(lag_width=m.width,gain=float(m.gain),median_half_life=float(half.median()),
                       half_life_q10=float(half.quantile(.1)),half_life_q90=float(half.quantile(.9)),
                       mean_kernel_l1=float(k.abs().sum(-1).mean()))
        def ratio(_,xx,y,key=name):
            x=xx[0].detach()
            d=torch.linalg.vector_norm(y-x,dim=-1)/(torch.linalg.vector_norm(x,dim=-1)+1e-12)
            samples[key].append((float(d.mean()),float(d.max())))
        calls.append(m.register_forward_hook(ratio))
    try:
        for x,y,role,p,s,_ in batches:
            net(x,prop=p,sym=s)
    finally:
        for call in calls:
            call.remove()
    for name,x in samples.items():
        out[name].update(relative_update_mean=float(np.mean([a for a,_ in x])),
                         relative_update_max=max(b for _,b in x))
    return out

def length_summary(case):
    phase=OUT/"test/analysis"/f"rows_{case}.json"
    if not phase.exists():
        return {}
    # Use the sampled first-EOS count and keep unresolved outcomes in their original bucket.
    records={r["request_id"]:r for f in sorted((OUT/"test/generation"/case).glob("block_*.json")) for r in read(f)["records"]}
    by=defaultdict(list)
    for r in read(phase):
        p=records[r["request"]]
        eos=p.get("first_eos")
        key="no_EOS" if eos is None else "<=100" if eos<=100 else "101-200" if eos<=200 else ">200"
        by[key].append(r)
    return {k:dict(n=len(q),reasonable=sum(bool(r["reasonable"]) for r in q)) for k,q in by.items()}

def supervisor_stats(name):
    log=OUT/"training"/name/"updates.jsonl"
    if not log.exists():
        return None
    q=[__import__("json").loads(line) for line in log.read_text().splitlines()]
    frames=[]
    if name=="MTPCurriculumReverse":
        n=len(q)
        for i in range(3):
            group=[z for z in q if min(2,(z["step"]-1)*3//n)==i]
            frames.append((f"depth_{3-i}",group))
    else:
        for lo,hi in ((1,250),(251,500),(501,1000),(1001,1500),(1501,len(q))):
            frames.append((f"{lo}-{hi}",[x for x in q if lo<=x["step"]<=hi]))
    ans={}
    for name,group in frames:
        if not group:
            continue
        aux=[x["auxiliary"] for x in group if x["auxiliary"] is not None]
        ans[name]=dict(n=len(group),main_mean=float(np.mean([x["generation"] for x in group])),
            auxiliary_mean=float(np.mean(aux)) if aux else None,auxiliary_tokens=sum(x["auxiliary_tokens"] for x in group),
            gradient_norm_mean=float(np.mean([x["gradient_norm"] for x in group])),
            first_step=group[0]["step"],last_step=group[-1]["step"])
    return ans

def run():
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    meta=read(OUT/"manifests/input_identity.json")
    path=Path(meta["validation_path"])
    assert sha(path)==meta["validation_sha256"]
    rows=read(path)
    full=[batch(rows[i:i+8]) for i in range(0,len(rows),8)]
    fixed=sorted(rows,key=lambda q:core86.uid("P87-teacher",q["group"]))[:32]
    draw=groups(fixed)
    light=[batch(fixed[i:i+8]) for i in range(0,len(fixed),8)]
    manifest_file=OUT/"test/configs/cases.json"
    selections=read(OUT/"manifests/test_owners.json")
    configs=read(manifest_file)
    acc={}
    other={}
    known={}
    for m,key in selections.items():
        c=configs[key]
        digest=c["sha256"]
        if digest not in known:
            known[digest]=accuracy(model(c),full)
        acc[m]=known[digest]["ALL"]
        if m not in ("MLE","K2","AdaMTP","SATFormer","MegaEMA","MTPCurriculumReverse"):
            continue
        net=model(c)
        h,_=probability(net,draw,c["temperature"])
        sample=dict(checkpoint=digest,step=c["step"],token_roles=h,actual_training=supervisor_stats(m),length_buckets=length_summary(key))
        if m=="SATFormer" and c["step"]:
            sample["gate"]=gate_stats(net,light)
        if m=="MegaEMA" and c["step"]:
            sample["filter"]=ema_stats(net,light)
        other[m]=sample
    dump(OUT/"manifests/mechanism.json",dict(seed=seed,accuracy=acc,arms=other,
        heldout_sha=meta["validation_sha256"],selected_ids=[r["group"] for r in fixed]))

if __name__=="__main__":
    run()
