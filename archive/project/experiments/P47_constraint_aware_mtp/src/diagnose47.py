"""Observed legal-mass distribution and stratified shared-gradient diagnostics."""
import argparse
from collections import defaultdict
import time

import numpy as np
import torch
from scipy.stats import spearmanr
from torch.nn import functional as F

from arch46 import Replica
from data45 import batch, aux_targets
from model27 import read_weight
from mtp45 import ce
from resources47 import device, guard
from study47 import DATA, PHASES, PLAN, WINDOW, atomic_npz, dump, get, key, weight_path
from weights47 import WeightTable, read, valid_positions


def joint(split):
    a=read(split)
    with np.load(DATA/f"{split}_observations.npz",allow_pickle=False) as f:
        return dict(a,**{q:f[q] for q in f.files})


def descriptions(a):
    length=a["length"]
    pos=np.broadcast_to(np.arange(WINDOW),a["r"].shape)
    active=(pos<length[:,None])&(a["state"][:,:,11]==1)
    valid=valid_positions(length,WINDOW)&active
    phase=a["state"][:,:,0]
    stages={}
    for j,s in enumerate(PHASES):
        m=active&(phase==j)
        u=valid&(phase==j)
        if not m.any():
            continue
        stages[s]=dict(n=int(m.sum()),legal_mean=float(a["state"][:,:,10][m].mean()),
            r_mean=float(a["r"][m].mean()),r_quantile=np.quantile(a["r"][m],[.1,.25,.5,.75,.9]).tolist(),
            ref_nll=float(a["ref_nll"][m].mean()),ref_accuracy=float(a["ref_ok"][m].mean()),
            k2_H1_nll=float(a["k2_next_nll"][m].mean()),k2_H1_accuracy=float(a["k2_next_ok"][m].mean()),
            k2_H2_nll=float(a["k2_future_nll"][u].mean()) if u.any() else None,
            k2_H2_accuracy=float(a["k2_future_ok"][u].mean()) if u.any() else None)
    co={q:float(spearmanr(a["r"][active],v[active]).statistic) for q,v in {
        "position":pos,"sequence_length":np.broadcast_to(length[:,None],pos.shape),
        "distance_to_eos":length[:,None]-1-pos,"reference_nll":a["ref_nll"],
        "legal_cardinality":a["state"][:,:,10]}.items()}
    by_group=[]
    for i,ident in enumerate(a["group"]):
        n=int(active[i].sum())
        m=active[i]
        u=valid[i]
        by_group.append(dict(group=str(ident),length=int(length[i]),valid_live=n,
               r_mean=float(a["r"][i][m].mean()) if n else None,
               reference_nll=float(a["ref_nll"][i][m].mean()) if n else None,
               k2_future_nll=float(a["k2_future_nll"][i][u].mean()) if u.any() else None))
    return stages,co,by_group


def r2(train,val):
    means=[]
    tm=train["state"][:,:,11]==1
    vm=val["state"][:,:,11]==1
    global_=float(train["r"][tm].mean())
    for i in range(len(PHASES)):
        m=tm&(train["state"][:,:,0]==i)
        means.append(float(train["r"][m].mean()) if m.any() else global_)
    vals=val["r"][vm]
    yhat=np.asarray(means)[val["state"][:,:,0][vm]]
    simple=1-float(((vals-yhat)**2).sum()/((vals-vals.mean())**2).sum())
    return dict(phase_only_heldout_R2=simple,remaining_fraction=1-simple)


def choose(a):
    valid=valid_positions(a["length"],WINDOW)&(a["state"][:,:,11]==1)
    low,high=np.quantile(a["r"][valid],[1/3,2/3])
    pool={"low":valid&(a["r"]<low),"mid":valid&(a["r"]>=low)&(a["r"]<=high),
          "high":valid&(a["r"]>high)}
    for j in (1,2,3,4):
        pool[PHASES[j]]=valid&(a["state"][:,:,0]==j)
    pool["short"]=valid&(a["length"][:,None]<120)
    pool["long"]=valid&(a["length"][:,None]>=240)
    blocks=[]
    for group,mask in pool.items():
        options=np.flatnonzero(mask.any(1))
        rng=np.random.default_rng(key("grad",group))
        for rep,ids in enumerate(np.array_split(rng.permutation(options)[:16],2)):
            if len(ids):
                blocks.append((group,rep,ids,mask))
    return [float(low),float(high)],blocks


def layer_stats(first,second,params):
    axes=defaultdict(list)
    for i,(name,_) in enumerate(params):
        axes["shared_transformer"].append(i)
        axes[".".join(name.split(".")[:2])].append(i)
    out={}
    for label,ii in axes.items():
        g1=sum(float(first[i].float().square().sum()) for i in ii)
        g2=sum(float(second[i].float().square().sum()) for i in ii)
        dot=sum(float((first[i].float()*second[i].float()).sum()) for i in ii)
        out[label]=dict(g1_norm=g1**.5,g2_norm=g2**.5,cosine=dot/(g1*g2)**.5 if g1*g2 else None)
    return out


def gradients(a,models,d,post=False):
    rows=get("A_train")
    cutoffs,blocks=choose(a)
    weights=WeightTable()
    records=[]
    for arm in models:
        m=Replica("M3",42).to(d).eval()
        if arm!="init":
            path,_,_=weight_path(arm)
            m.load_state_dict(read_weight(path),strict=True)
        pp=[(n,w) for n,w in m.base.named_parameters() if n.startswith(("blocks_1.","blocks_2."))]
        shared=[w for _,w in pp]
        for group,rep,ids,selected in blocks:
            x,y,roles,p,s,sw=batch([rows[i] for i in ids])
            x,y,p,s,sw=(v.to(d) for v in (x,y,p,s,sw))
            rmask=torch.from_numpy(selected[ids,:y.shape[1]]).to(d)
            main=y.masked_fill(~rmask,-100)
            second=aux_targets(y,sw)[0].masked_fill(~rmask,-100)
            z,(z2,),_=m(x,p,s,aux=True)
            base=ce(z,main)
            future=ce(z2,second)
            if arm in ("A4","A5","A6"):
                w=weights.for_batch(arm,ids,y.shape[1],rep)[0]
                wt=torch.from_numpy(w).to(d)
                raw=F.cross_entropy(z2.float().transpose(1,2),second,ignore_index=-100,reduction="none")
                aux=(wt*raw).sum()/rmask.sum()
            elif arm=="A3":
                aux=.5*future
            else:
                aux=future
            g1=torch.autograd.grad(base,shared,retain_graph=True)
            g2=torch.autograd.grad(aux,shared)
            by=layer_stats(g1,g2,pp)
            assert all(np.isfinite(x["g1_norm"]) and np.isfinite(x["g2_norm"]) for x in by.values())
            records.append(dict(model=arm,stratum=group,repeat=rep,groups=[rows[i]["group"] for i in ids],
                 positions=int(rmask.sum()),shared=by,next_nll=float(base.detach()),future_nll=float(future.detach()),
                 weighted_future_nll=float(aux.detach())))
            if d.type=="cuda":
                guard()
        print("gradient diagnostics",arm,len(records),flush=True)
        del m
    dest=DATA/("post_gradients.json" if post else "gradient_diagnostics.json")
    dump(dest,dict(models=models,pressure_quantiles=cutoffs,records=records,
                   subset="two deterministic up-to-eight sequence minibatches per training stratum. model eval mode; full shared Transformer blocks, no head/embeddings."))


@torch.inference_mode()
def post_nll(arms,d):
    src=joint("A_val")
    q=np.load(DATA/"training_ecdf.npz",allow_pickle=False)["ranks"]
    cut=np.quantile(q,[1/3,2/3])
    rec=[]
    rows=get("A_val")
    for arm in arms:
        m=Replica("M3",42).eval().to(d)
        m.load_state_dict(read_weight(weight_path(arm)[0]),strict=True)
        allv=defaultdict(lambda:np.zeros(5,dtype=float))
        for start in range(0,len(rows),PLAN["batch"]):
            ix=list(range(start,min(start+PLAN["batch"],len(rows))))
            x,y,roles,p,s,sw=batch([rows[i] for i in ix])
            x,y,p,s,sw=(v.to(d) for v in (x,y,p,s,sw))
            z,(z2,),_=m(x,p,s,aux=True)
            f=aux_targets(y,sw)[0]
            l1=F.cross_entropy(z.float().transpose(1,2),y,reduction="none",ignore_index=-100).cpu().numpy()
            l2=F.cross_entropy(z2.float().transpose(1,2),f,reduction="none",ignore_index=-100).cpu().numpy()
            a1=z.argmax(-1).eq(y).cpu().numpy()
            a2=z2.argmax(-1).eq(f).cpu().numpy()
            valid=(y!=-100).cpu().numpy()
            both=(f!=-100).cpu().numpy()
            t=y.shape[1]
            r=src["r"][ix,:t]
            masks={"low":both&(r<cut[0]),"mid":both&(r>=cut[0])&(r<=cut[1]),"high":both&(r>cut[1]),
                   "U":valid&(roles.numpy()==2),"V":valid&(roles.numpy()==3),"EOS":valid&(roles.numpy()==5)}
            for name,keep in masks.items():
                fut=keep&both
                allv[name]+=np.array([keep.sum(),l1[keep].sum(),a1[keep].sum(),fut.sum(),l2[fut].sum()])
        rec.append(dict(arm=arm,groups={k:dict(n=int(v[0]),nll=v[1]/v[0],accuracy=v[2]/v[0],
              n_future=int(v[3]),future_nll=v[4]/v[3] if v[3] else None) for k,v in allv.items()}))
    dump(DATA/"post_prefix_metrics.json",rec)


def main(mode):
    train=joint("A_train")
    val=joint("A_val")
    if mode=="initial":
        reports={}
        for sp,a in (("A_train",train),("A_val",val)):
            phase,correlation,bg=descriptions(a)
            reports[sp]=dict(phase=phase,spearman=correlation)
            dump(DATA/f"{sp}_group_diagnostics.json",bg)
        reports.update(r2(train,val))
        dump(DATA/"prefix_diagnostics.json",reports)
        gradients(train,("init","A2"),device())
    else:
        d=device()
        gradients(train,("A6","A3","A4","A5"),d,post=True)
        post_nll(("A2","A3","A4","A5","A6"),d)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=("initial","post"))
    main(p.parse_args().phase)
