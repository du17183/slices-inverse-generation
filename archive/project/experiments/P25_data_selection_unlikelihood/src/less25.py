"""Cross-fitted optimizer-aware gradient selection on frozen MatterGPT features."""
from collections import Counter
import math
import os
import time

import numpy as np
from scipy.stats import spearmanr
import torch
from torch.nn import functional as F

from common25 import CFG, HERE, write
from model24 import data, groups, load_m1, eos_id
from training_objectives import genuine_targets

PLAN = CFG["less"]
TASK = CFG["initial_task"]


def select_eligible_folds(group_ids):
    order = sorted(range(len(group_ids)), key=group_ids.__getitem__)
    rng = np.random.default_rng(CFG["crossfit_seed"])
    return [np.sort(x) for x in np.array_split(rng.permutation(order), PLAN["folds"])]


def update_direction(g, m, v):
    beta1, beta2 = PLAN["beta"]
    return (beta1*m+(1-beta1)*g) / torch.sqrt(beta2*v+(1-beta2)*g.square()+1e-8)


def snapshot_states(head, features, y, real, candidates, fold):
    head = torch.nn.Parameter(head.detach().clone())
    opt = torch.optim.Adam([head], lr=PLAN["warm_lr"][0], betas=tuple(PLAN["beta"]))
    rng = np.random.default_rng(CFG["crossfit_seed"]+fold+1)
    warm = rng.choice(candidates, math.ceil(PLAN["warm_fraction"]*len(candidates)), replace=False)
    batches=[]
    snapshots=[]
    for step in range(1,max(PLAN["warm_steps"])+1):
        stage=sum(step>x for x in PLAN["warm_steps"])
        opt.param_groups[0]["lr"]=PLAN["warm_lr"][stage]
        batch=rng.choice(warm,PLAN["warm_batch"],replace=False)
        batches.extend(map(int,batch))
        x,hits=features[batch],real[batch]
        loss=F.cross_entropy(F.linear(x,head)[hits], y[batch][hits])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step in PLAN["warm_steps"]:
            state=opt.state[head]
            snapshots.append((head.detach().clone(),state["exp_avg"].clone(),state["exp_avg_sq"].clone()))
    return snapshots,warm.tolist(),dict(Counter(batches))


@torch.inference_mode()
def features_for(net, train, real):
    x,y,p,s=train
    dest=torch.empty((len(x),y.shape[1],net.head.in_features))
    handle = None
    store=[]
    def capture(_layer, args):
        store.append(args[0][:,1:,:])
    handle = net.head.register_forward_pre_hook(capture)
    try:
        for start in range(0,len(x),24):
            bound=min(start+24,len(x))
            width=int(real[start:bound].sum(1).max())
            net(x[start:bound,:width],prop=p[start:bound],sym=s[start:bound])
            dest[start:bound,:width].copy_(store.pop())
            dest[start:bound,width:].zero_()
    finally:
        handle.remove()
    return dest


@torch.no_grad()
def grads(w, f, y, real, selector):
    values=[]
    losses=[]
    for x,t,r,keep in zip(f.split(24),y.split(24),real.split(24),selector.split(24)):
        width=int(r.sum(1).max())
        x,t,keep=x[:,:width],t[:,:width],keep[:,:width]
        z=F.linear(x,w)
        log=F.log_softmax(z,dim=-1)
        n=keep.sum(1)
        losses.append((-log.gather(2,t.unsqueeze(-1)).squeeze(-1)*keep).sum(1)/n)
        derivative=log.exp()
        derivative.scatter_add_(2,t.unsqueeze(-1),torch.full((*t.shape,1),-1.,dtype=z.dtype))
        derivative*=keep.unsqueeze(-1)/n[:,None,None]
        values.append(derivative.transpose(1,2).bmm(x))
    return torch.cat(values),torch.cat(losses)


def query_mean(q, proj):
    return F.normalize(q.flatten(1) @ proj, dim=-1).mean(0)


@torch.no_grad()
def angular_statistics(w,m,v,f,y,real,candidates,query,project):
    gcand,loss=grads(w,f[candidates],y[candidates],real[candidates],real[candidates])
    norm=gcand.flatten(1).norm(dim=1)
    gproj=F.normalize(update_direction(gcand,m,v).flatten(1) @ project,dim=1)
    sgd=F.normalize(gcand.flatten(1) @ project,dim=1)
    length=real[query].sum(1)
    tail=torch.arange(real.shape[1])[None,:]==(length-1)[:,None]
    long_idx=np.argsort(length.numpy(),kind="stable")[-math.ceil(len(query)/4):]
    gq,_=grads(w,f[query],y[query],real[query],real[query])
    gt,_=grads(w,f[query],y[query],real[query],tail)
    q_vectors={"Q1":query_mean(gq,project),"Q2":query_mean(gq[long_idx],project),"Q3":query_mean(gt,project)}
    scores={key:(gproj @ vec).numpy() for key,vec in q_vectors.items()}
    return scores,loss.numpy(),norm.numpy(),(sgd @ q_vectors["Q1"]).numpy(),gcand


def length_selection(candidates,lengths,n,rng):
    ordered=np.argsort(lengths[candidates],kind="stable")
    bins=np.array_split(ordered,4)
    n_per_bin=[n//4+int(i<n%4) for i in range(4)]
    return np.concatenate([rng.choice(part,size,replace=False) for part,size in zip(bins,n_per_bin)])


@torch.no_grad()
def query_losses(w, f, y, real):
    nll=[]
    eos=[]
    for x,t,r in zip(f.split(24),y.split(24),real.split(24)):
        width=int(r.sum(1).max())
        raw=F.cross_entropy(F.linear(x[:,:width],w).transpose(1,2),t[:,:width],reduction="none")
        n=r.sum(1)
        nll.append(((raw*r[:,:width]).sum(1)/n).numpy())
        eos.append(raw[torch.arange(len(n)),n-1].numpy())
    return np.concatenate(nll),np.concatenate(eos)


def one_seed(seed, folds, group_ids):
    started=time.monotonic()
    net,identity=load_m1(TASK,seed)
    train=data("train",TASK,seed)
    y=train[1]
    real=genuine_targets(y,eos_id(TASK,seed))
    net.eval()
    f=features_for(net,train,real)
    h=net.head.weight.detach().clone()
    del net
    feature_s=time.monotonic()-started
    lengths=real.sum(1).numpy()
    dim=h.numel()
    project=(torch.randint(0,2,(dim,PLAN["projection_dim"]),
              generator=torch.Generator().manual_seed(PLAN["projection_seed"]),dtype=torch.int8)
             .float().mul_(2).sub_(1).div_(math.sqrt(PLAN["projection_dim"])))
    curve=[]
    scores=[]
    effects=[]
    train_cost=0.
    for fold,query in enumerate(folds):
        confirm=folds[(fold+1)%len(folds)]
        rest=np.sort(np.concatenate([v for i,v in enumerate(folds) if i not in (fold,(fold+1)%len(folds))]))
        assert len(set(rest)&(set(query)|set(confirm)))==0
        tick=time.monotonic()
        snapshots,warm,exposure=snapshot_states(h,f,y,real,rest,fold)
        train_cost+=time.monotonic()-tick
        totals={}
        for index,(w,m,v) in enumerate(snapshots):
            q,loss,norm,sgd,g=angular_statistics(w,m,v,f,y,real,rest,query,project)
            blend=PLAN["warm_lr"][index]/sum(PLAN["warm_lr"])
            for k,a in {**q,"loss":loss,"norm":norm,"sgd":sgd}.items():
                totals[k]=totals.get(k,0)+blend*a
            if index+1<len(snapshots):
                del g
        for i,person in enumerate(rest):
            scores.append(dict(seed=seed,fold=fold,group=group_ids[person],row=int(person),
                               length=int(lengths[person]),**{k:float(val[i]) for k,val in totals.items()}))
        nll0,eos0=query_losses(w,f[confirm],y[confirm],real[confirm])
        confirm_long=set(np.argsort(lengths[confirm],kind="stable")[-math.ceil(len(confirm)/4):].tolist())
        record={"seed":seed,"fold":fold,"score_query":query.tolist(),"intervention_query":confirm.tolist(),
                "candidates":rest.tolist(),"warmup_rows":warm,"warmup_exposures":exposure,"sets":[]}
        rng=np.random.default_rng(CFG["crossfit_seed"]+200+fold)
        for ratio in PLAN["fractions"]:
            n=round(ratio*len(rest))
            selections={"D0":np.arange(len(rest)), "D1":rng.choice(len(rest),n,replace=False),
                        "D2":length_selection(rest,lengths,n,rng),
                        "D3":np.argsort(-totals["loss"],kind="stable")[:n],
                        "D4":np.argsort(-totals["norm"],kind="stable")[:n]}
            selections.update({f"D5_{key}":np.argsort(-totals[key],kind="stable")[:n] for key in ("Q1","Q2","Q3")})
            for method,positions in selections.items():
                which=rest[positions]
                direction=update_direction(g[positions].mean(0),m,v)
                yn,ye=query_losses(w-PLAN["trial_query_step"]*direction,f[confirm],y[confirm],real[confirm])
                for j,row in enumerate(confirm):
                    effects.append(dict(seed=seed,fold=fold,fraction=ratio,method=method,
                       group=group_ids[row],Q1=float(nll0[j]-yn[j]),Q2=float(nll0[j]-yn[j]) if j in confirm_long else None,
                       Q3=float(eos0[j]-ye[j])))
                record["sets"].append(dict(fraction=ratio,method=method,
                     rows=which.tolist(),mean_length=float(lengths[which].mean()),
                     mean_candidate_nll=float(totals["loss"][positions].mean()),
                     mean_score=float(totals["Q1"][positions].mean())))
        curve.append(record)
        del g
        print("LESS CPU",seed,"fold",fold,"elapsed",round(time.monotonic()-started,2),flush=True)
    info=dict(identity=identity,features_s=feature_s,head_warm_s=train_cost,seconds=time.monotonic()-started,
              training_real_tokens=int(real.sum()),positions=dim,datastore_columns=project.shape[-1])
    np.savez_compressed(HERE/"data"/f"head_datastore_seed{seed}.npz",
        row=np.asarray([r["row"] for r in scores]),fold=np.asarray([r["fold"] for r in scores]),
        **{key:np.asarray([r[key] for r in scores],dtype=np.float32) for key in ("Q1","Q2","Q3","loss","norm","sgd")})
    write(HERE/"data"/f"less_seed{seed}.json",{"info":info,"scores":scores,"exposures":curve,"effects":effects})


def main():
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    torch.set_num_threads(8)
    group_ids=groups("train")
    folds=select_eligible_folds(group_ids)
    for seed in (42,43,44):
        one_seed(seed,folds,group_ids)


if __name__=="__main__":
    main()
