"""Family diagnostics on frozen held-out teachers, independent of the generation scores."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
from torch.nn import functional as F

from common91 import *
from data45 import batch,ROLES,START_SHA,VOCAB
from models91 import build,Model90
from probability86 import groups,numbers,FEATURES

def strata(logits,y,roles,x,frequency):
    choice=logits.argmax(-1)
    valid=y>=0
    good=choice.eq(y)
    nll=F.cross_entropy(logits.float().transpose(1,2),y,ignore_index=-100,reduction="none")
    low=(frequency[y.clamp_min(0)]<=frequency.median())&valid
    groups={"all":valid,"rare":low}
    for i,n in enumerate(ROLES):
        groups[n]=roles.eq(i)&valid
    for b in range(len(x)):
        decl=torch.nonzero(roles[b].eq(1),as_tuple=True)[0]
        refs=torch.nonzero((roles[b]==2)|(roles[b]==3),as_tuple=True)[0]
        for t in refs:
            w=VOCAB[int(y[b,t])]
            if not w.isdigit():
                raise ValueError((int(b),int(t),w))
            n=int(w)
            assert 0<=n<len(decl)
            gap=int(t-decl[n])
            k="ref_le32" if gap<=32 else "ref_33_96" if gap<=96 else "ref_gt96"
            if k not in groups:
                groups[k]=torch.zeros_like(valid)
            groups[k][b,t]=True
    return {k:np.array([int(m.sum()),int(good[m].sum()),float(nll[m].double().sum())]) for k,m in groups.items()}

def summary(acc):
    return {k:dict(n=int(a),accuracy=float(b/a) if a else None,nll=float(c/a) if a else None) for k,(a,b,c) in acc.items()}

def gradient_probe(net,rows):
    x,y,_,p,s,_=batch(rows)
    with torch.enable_grad():
        loss=F.cross_entropy(net(x,prop=p,sym=s)[0].float().transpose(1,2),y,ignore_index=-100)
        loss.backward()
    weights={}
    for stream,blocks in enumerate((net.blocks_1,net.blocks_2)):
        for depth,layer in enumerate(blocks):
            grad={name:float(w.grad.square().mean().sqrt()) for name,w in layer.named_parameters() if w.grad is not None}
            weights[f"{stream}.{depth}"]=grad
    net.zero_grad(set_to_none=True)
    if hasattr(net,"router_losses"):
        net.router_losses.clear()
    return dict(nll=float(loss.detach()),examples=len(rows),per_weight_component_gradient_rms=weights)

def block_intervention(net,rows):
    x,y,_,p,s,_=batch(rows)
    compute=net.block
    def loss():
        return float(F.cross_entropy(net(x,prop=p,sym=s)[0].float().transpose(1,2),y,ignore_index=-100))
    out={}
    with torch.inference_mode():
        native=loss()
        for branch in range(2):
            for depth in range(8):
                def intervention(h,layer,e,key,cache,pos):
                    return h if key==(branch,depth) else compute(h,layer,e,key,cache,pos)
                net.block=intervention
                out[f"{branch}.{depth}"]=loss()-native
        net.block=compute
    return dict(nll=native,identity_replacement_delta=out,examples=len(rows),
                interpretation="single-layer identity replacement; not an additive loss allocation")

from expert_probe91 import probe as expert_probe

def one(arm):
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    owner=read(D/"test_owners.json")[arm]
    conf=core86.manifest("test")[owner]
    method=conf["method"]
    m=build("MLE" if method=="Frozen" else method)
    if method!="Frozen":
        assert sha(Path(conf["path"]))==conf["sha256"]
        ck=torch.load(conf["path"],weights_only=True,map_location="cpu")
        assert (ck["seed"],ck["arm"],ck["step"],ck["source_sha256"])==(SEED,method,conf["step"],START_SHA)
        m.load_state_dict(ck["model"],strict=True)
    net=m.base.eval()
    if not isinstance(net,Model90):
        proxy=Model90(net.config).eval()
        proxy.load_state_dict(net.state_dict(),strict=True)
        proxy.install("native")
    else:
        proxy=net
    meta=read(D/"input_identity.json")
    file=Path(meta["validation_path"])
    assert sha(file)==meta["validation_sha256"]
    available=read(file)
    chosen=sorted(available,key=lambda q:uid("family-diagnostic",q["group"]))[:128]
    freq=read(D/"base_architecture_audit.json")["token_count"]
    frequency=torch.tensor([freq.get(str(i),0) for i in range(len(VOCAB))])
    raw=defaultdict(lambda:np.zeros(3,np.float64))
    length_stats=defaultdict(lambda:np.zeros(3,np.float64))
    maps={}
    routes=defaultdict(lambda:defaultdict(list))
    dormant=[]
    top=[]
    legal_mass={}
    with torch.inference_mode():
        for i in range(0,len(chosen),8):
            x,y,r,p,s,_=batch(chosen[i:i+8])
            z=net(x,prop=p,sym=s)[0].float()
            assert torch.isfinite(z).all()
            for key,val in strata(z,y,r,x,frequency).items():
                raw[key]+=val
            win=z.argmax(-1).eq(y)
            for j,n in enumerate(y.ne(-100).sum(1)):
                tag="le128" if n<=128 else "129_256" if n<=256 else "gt256"
                length_stats[tag]+=np.array([int(n),int(win[j,:n].sum()),0.])
            if i<32:
                q=x[:,:128]
                proxy.capture={}
                prox=proxy(q,prop=p,sym=s)[0].float()
                assert float((prox-z[:,:q.shape[-1]]).abs().max())<1e-4,method
                maps[str(i)]=proxy.capture
                proxy.capture=None
                for key,routing in proxy.last_route.items():
                    for j in range(len(r)):
                        limit=min(int((y[j]>=0).sum()),q.shape[1])
                        structure=r[j,:limit-1]
                        labels=["CONDITION","BOS",*[ROLES[int(t)] for t in structure]]
                        for k,label in enumerate(labels):
                            item=routing[j,k]
                            routes[key][label].append(item.tolist())
        blocks=groups(chosen[:16])
        support=defaultdict(list)
        for x,y,p,s,legal,r,_,_ in blocks:
            z=net(x,prop=p,sym=s)[0].float()/conf["temperature"]
            scores=numbers(z,legal,y)
            for tag,sel in [("ALL",y.numpy()>=0),*((n,r==i) for i,n in enumerate(ROLES))]:
                support[tag].append(scores[sel])
        for key,vals in support.items():
            d=np.concatenate(vals)
            legal_mass[key]={f:(float(np.nanmean(d[:,i])) if np.isfinite(d[:,i]).any() else None) for i,f in enumerate(FEATURES)}
        x,y,_,p,s,_=batch(chosen[:1])
        x=x[:,:96]
        # Only operator families supported by torch.profiler are counted.
        try:
            activities=[torch.profiler.ProfilerActivity.CPU]
            with torch.profiler.profile(activities=activities,with_flops=True) as prof:
                _=net(x,prop=p,sym=s)[0]
            actual={e.key:int(e.flops) for e in prof.key_averages() if e.flops}
            evidence=dict(supported_operator_flops=actual,sum=sum(actual.values()),sequence=int(x.shape[1]),batch=1)
        except (RuntimeError,ValueError) as exc:
            evidence=dict(error=repr(exc),semantics="only supported operations are measurable")
    extra=expert_probe(net,chosen[:12]) if method in ("DenseExperts","SwitchMass","SharedResidual","CausalSoft") else None
    grad=gradient_probe(net,chosen[:2])
    shifts=block_intervention(proxy,chosen[:4]) if arm in ("MLE","NormFormer","SandwichLN","LayerScale") else None
    with torch.inference_mode():
        vocab=torch.arange(len(VOCAB))
        lookup_rms=net.tok_emb(vocab).float().square().mean(-1).sqrt().tolist()
        head_rms=net.head.weight.float().square().mean(-1).sqrt().tolist()
    M={}
    for key,entry in routes.items():
        M[key]={}
        for label,members in entry.items():
            v=np.asarray(members)
            if v.ndim==1:
                v=v[:,None]
            M[key][label]=dict(n=len(v),selected_counts=[np.bincount(v[:,j].astype(int),minlength=2).tolist() for j in range(v.shape[1])])
    out=dict(arm=arm,case=owner,step=conf["step"],checkpoint=conf["sha256"],n_structures=len(chosen),
             tokens=summary(raw),sequence_accuracy={k:dict(n=int(v[0]),accuracy=float(v[1]/v[0])) for k,v in length_stats.items() if v[0]},
             layer_metrics=maps,visible_route_roles=M,probability=f"#{len(blocks)} teacher batches",legal_metrics=legal_mass,
             flop_probe=evidence,experts=extra,gradient_probe=grad,layer_intervention=shifts,
             vocab_distribution=dict(input_rms=lookup_rms,head_rms=head_rms),completed_on_cpu=True)
    if isinstance(net,Model90):
        out["learned_nonbase"]={n:float(t.detach().float().norm()) for n,t in net.named_parameters() if "adapters" in n or n.endswith("tie")}
    dump(D/"diagnostics"/f"{arm}.json",out)
    print("DIAGNOSTIC",arm,conf["step"],len(chosen),flush=True)

def main():
    assert os.environ.get("CUDA_VISIBLE_DEVICES")==""
    bind_core()
    if len(sys.argv)>1:
        one(sys.argv[1])
        return
    names=list(read(D/"test_owners.json"))
    def child(m):
        target=D/"diagnostics"/f"{m}.json"
        if target.exists():
            return
        with (ROOT/"logs"/f"mechanism_{m}.log").open("a") as f:
            r=subprocess.run([sys.executable,"-u",__file__,m],stdout=f,stderr=subprocess.STDOUT,cwd=ROOT)
        if r.returncode:
            dump(D/"diagnostics"/f"{m}_blocked.json",dict(arm=m,status="DIAGNOSTICS BLOCKED",exit=r.returncode))
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(child,names))
    dump(D/"P91_mechanism_manifest.json",dict(requested=names,completed=[m for m in names if (D/"diagnostics"/f"{m}.json").exists()]))
if __name__=="__main__":
    main()
