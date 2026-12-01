"""Real-tensor local sensitivity for negative count, normalization and weight."""
import os

import torch
from torch.nn import functional as F

from common25 import CFG,HERE,jsonl,write
from less25 import features_for
from model24 import data,load_m1,eos_id
from negative25 import negative_mass
from training_objectives import genuine_targets

CFG_UL=CFG["ul"]


def main():
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    torch.set_num_threads(6)
    model,_=load_m1("joint",42)
    model.eval()
    audit=jsonl(HERE/"data/negatives_cpu_42.jsonl")[:64]
    ids=[r["row"] for r in audit]
    training=tuple(t[ids] for t in data("train"))
    val=tuple(t[:64] for t in data("val"))
    yt,yv=training[1],val[1]
    mask=genuine_targets(yt,eos_id())
    valmask=genuine_targets(yv,eos_id())
    f=features_for(model,training,mask).clone()
    fv=features_for(model,val,valmask).clone()
    results=[]
    origin=model.head.weight.detach()
    cases=[(0.0,0,"real_targets")]
    cases.extend((lam,cap,normalization) for lam in (CFG_UL["lambda_ablation"],CFG_UL["main_lambda"])
        for cap in (2,4,8) for normalization in ("real_targets","negative_candidates"))
    lr=CFG["optimizer"]["lr"]
    val0=float(F.cross_entropy(F.linear(fv,origin)[valmask],yv[valmask]))
    for lam,cap,normalization in cases:
        chosen=torch.zeros_like(yt)
        active=torch.zeros_like(yt,dtype=torch.bool)
        for i,row in enumerate(audit):
            preferred=sorted(row["selected"],key=lambda x:(-x["high_probability"],x["pos"]))[:cap]
            for label in preferred:
                j=label["pos"]
                chosen[i,j]=label["high"]
                active[i,j]=True
        nn=int(active.sum())
        w=origin.clone().requires_grad_(True)
        logits=F.linear(f,w)
        real_loss=F.cross_entropy(logits[mask],yt[mask])
        bare=negative_mass(logits,chosen,active)
        div=int(mask.sum()) if normalization=="real_targets" else max(1,nn)
        obj=real_loss+lam*bare/div
        grad,=torch.autograd.grad(obj,w)
        w1=w.detach()-lr*grad
        p0=logits.detach().softmax(-1).gather(-1,chosen[:,:,None]).squeeze(-1)
        p1=F.linear(f,w1).softmax(-1).gather(-1,chosen[:,:,None]).squeeze(-1)
        out=float(F.cross_entropy(F.linear(fv,w1)[valmask],yv[valmask]))
        results.append(dict(weight=lam,cap=cap,normalization=normalization,negative_positions=nn,divisor=div,
            grad_norm=float(grad.norm()),validation_after=out,validation_delta=out-val0,
            candidate_prob_delta=float((p1-p0)[active].mean()) if nn else None))
    write(HERE/"data/ul_local_ablation.json",dict(n_train=64,n_val=64,step_size=lr,
       baseline_validation=val0,rows=results))
    print("P25 local real-tensor sensitivity complete",flush=True)


if __name__=="__main__":
    main()
