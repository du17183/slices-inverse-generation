"""Probe frozen-stage gradients and independently measured AdamW updates."""
from collections import Counter, defaultdict
import json

import numpy as np
import torch
from torch.nn import functional as F

from arch46 import Replica
from data45 import ROLES
from model27 import read_weight
from mtp45 import ce
from objectives48 import combine
from resources48 import device, guard
from study48 import DATA, HISTORY, PLAN, RUNS, SCHEDULE, WEIGHTS, checkpoint, data, dump, get, sha
from train45 import optimizer, store
from train48 import inputs, losses, seed_model, update, validate


def bridge(arm, dev, order, train, rng=None):
    """Recover the sole absent validation point. Verify against original logged trajectory."""
    model = seed_model(dev)
    p,h,_=checkpoint(arm,1000)
    assert sha(p)==h
    model.load_state_dict(read_weight(p),strict=True)
    opt=optimizer(model)
    opt.load_state_dict(torch.load(p.parent/"optimizer.pt",map_location="cpu",weights_only=True))
    model.train()
    if rng is None:
        # Restore training Philox offset by replaying the identical forward shapes.
        # The dropout mask depends on kernel/RNG schedule, not on these replay weights.
        for i,row in enumerate(order[:1000]):
            if i%25==0:
                guard()
            x,y,_,p,s,y2=inputs([train[int(j)] for j in row],dev)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                loss=losses(model,x,y,p,s,y2)
            del loss
        rng=torch.cuda.get_rng_state()
    else:
        torch.cuda.set_rng_state(rng)
    folder=RUNS / f"{arm}_bridge"
    folder.mkdir()
    reference=[json.loads(s) for s in (HISTORY[arm]/"updates.jsonl").read_text().splitlines()][1000:1500]
    checked=[]
    replay=[]
    for i,(row,ref) in enumerate(zip(order[1000:1500],reference,strict=True),1001):
        if i%25==1:
            guard()
        result=update(model,opt,[train[int(j)] for j in row],dev,arm,WEIGHTS[arm])
        labels=(ref["next_nll"],ref["future_nll"]) if arm=="W2" else ref["components"]
        differences=[abs(result[k]-v) for k,v in zip(("next_nll","future_nll","loss"),(*labels,ref["loss"]),strict=True)]
        checked.append(differences)
        replay.append(dict(step=i,reference=labels,replayed=[result["next_nll"],result["future_nll"]]))
        if max(differences)>1e-6 or result["input_tokens"]!=ref["input_tokens"]:
            dump(folder/"receipt.json",dict(status="UNCERTIFIED",first_divergence=i,differences=differences,
                rule="all H1/H2/joint logged losses within 1e-6; history stored neither RNG nor 1500 weight"))
            dump(folder/"replay.json",replay)
            return rng,False
    target=folder/"step_1500"
    target.mkdir()
    store(model,opt,target)
    dump(folder/"receipt.json",dict(status="LOG_EQUIVALENT",updates=500,maximum=np.max(checked,axis=0).tolist(),
         limitation="Original trainer omitted step1500 checkpoint. Exact identity with missing weight cannot be proven."))
    dump(folder/"replay.json",replay)
    return rng,True


def task_grads(model, rows, dev, role=None):
    x,y,roles,p,s,y2=inputs(rows,dev)
    if role is not None:
        if role=="long":
            m=y.ne(-100).sum(1,keepdim=True)>=PLAN["long_tokens"]
            y=y.masked_fill(~m,-100)
            y2=y2.masked_fill(~m,-100)
        else:
            code=ROLES.index(role)
            p2=torch.full_like(roles,-1)
            p2[:,:-1]=roles[:,1:]
            y=y.masked_fill(roles!=code,-100)
            y2=y2.masked_fill(p2!=code,-100)
        if not bool(y.ne(-100).any()) or not bool(y2.ne(-100).any()):
            return None
    with torch.autocast("cuda",dtype=torch.bfloat16):
        h1,h2=losses(model,x,y,p,s,y2)
    params=tuple(model.parameters())
    first=torch.autograd.grad(h1,params,retain_graph=True,allow_unused=True)
    second=torch.autograd.grad(h2,params,allow_unused=True)
    return first,second


def group_name(name):
    if name.startswith(("base.tok_emb.","base.pos_emb")):
        return "embedding"
    if name.startswith("base.head."):
        return "unembedding"
    if name.startswith(("base.blocks_1.","base.blocks_2.")):
        layer=int(name.split(".")[2])
        return "front" if layer<3 else "middle" if layer<6 else "rear"
    return "condition_and_other"


def geometry(model, first, second, coefficient):
    names=[name for name,_ in model.named_parameters()]
    right=next(v for v in first if v is not None)
    axes=defaultdict(list)
    exclusively=[[],[]]
    for name,a,b in zip(names,first,second,strict=True):
        if a is not None and b is not None:
            axes[group_name(name)].append(torch.stack((a.square().sum(),b.square().sum(),(a*b).sum())))
        elif a is not None:
            exclusively[0].append(a.square().sum())
        elif b is not None:
            exclusively[1].append(b.square().sum())
    stack={k:torch.stack(rows).sum(0) for k,rows in axes.items()}
    stack["shared"]=torch.stack(list(stack.values())).sum(0)
    out={}
    for tag,(a,b,dot) in ((k,v.tolist()) for k,v in stack.items()):
        cosine=None if a*b==0 else dot/(a*b)**.5
        out[tag]=dict(main_l2=a**.5,aux_l2=b**.5,weighted_aux_l2=coefficient*b**.5,cosine=cosine,
                      conflict=dot<0,raw_dot=dot,main_joint_dot=a+coefficient*dot,
                      ratio=coefficient*b**.5/(a**.5+1e-12))
    out["exclusive_l2"]=[float(torch.stack(v).sum().sqrt()) if v else float(right.new_zeros(())) for v in exclusively]
    return out


def single_step(model, groups, verify, dev, step):
    p,_,_=checkpoint("W4",step)
    state=read_weight(p)
    opt_state=torch.load(p.parent/"optimizer.pt",map_location="cpu",weights_only=True)
    params=tuple(model.parameters())
    results=[]

    @torch.inference_mode()
    def outcome(rows):
        x,y,_,cond,sym,_=inputs(rows,dev)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            return float(ce(model(x,cond,sym),y))

    for index,(rows,target) in enumerate(zip(groups[:4],verify,strict=True)):
        guard()
        model.load_state_dict(state,strict=True)
        model.eval()
        h1,h2=task_grads(model,rows,dev)
        orig=outcome(target)
        before={k:v.detach().clone() for k,v in model.named_parameters()}
        trial={}
        for method in ("MLE","standard","GP"):
            model.load_state_dict(state,strict=True)
            opt=optimizer(model)
            opt.load_state_dict(opt_state)
            v=h1 if method=="MLE" else combine(h1,h2,method)[0]
            for new,grad in zip(params,v,strict=True):
                new.grad=None if grad is None else grad.clone()
            torch.nn.utils.clip_grad_norm_(params,PLAN["gradient_clip"],error_if_nonfinite=True)
            opt.step()
            dotlist=[]
            for (name,w),g in zip(model.named_parameters(),h1,strict=True):
                if g is not None:
                    dotlist.append(((w.detach()-before[name])*g).sum())
            trial[method]=dict(delta=outcome(target)-orig,adamw_h1_update_dot=float(torch.stack(dotlist).sum()))
            del opt
        results.append(dict(stage=step,group=index,loss_before=orig,trial=trial))
    return results


@torch.inference_mode()
def validate_mle(rows, dev):
    out={}
    for step in (0,500,1000,2000):
        model=Replica("M1",42).to(dev).eval()
        if step:
            p,h,_=checkpoint("W0",step)
            assert sha(p)==h
            model.load_state_dict(read_weight(p),strict=True)
        x,y,roles,props,sym,_=inputs(rows,dev)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            raw=model(x,props,sym)
        loss=F.cross_entropy(raw.float().transpose(1,2),y,ignore_index=-100,reduction="none")
        ok=y.ne(-100)
        masks={"H1":ok,"long":ok&(ok.sum(1,keepdim=True)>=PLAN["long_tokens"]),
               **{name:roles==i for i,name in enumerate(ROLES)}}
        out[str(step)]=dict(nll={k:float(loss[mask].mean()) if bool(mask.any()) else None for k,mask in masks.items()},
                           labels={k:int(mask.sum()) for k,mask in masks.items()})
    return out


def main():
    dev=device()
    chosen=data(DATA/"diagnostic_groups.json")
    v={r["group"]:r for r in get("A_val")}
    groups=[[v[g] for g in b] for b in chosen["batches"]]
    one=chosen["one_step_targets"]
    verify=[[v[g] for g in one[i:i+4]] for i in range(0,len(one),4)]
    common=[v[g] for g in data(DATA/"prepared.json")["holdout_groups"]["dev"]]
    train=get("A_train")
    order=np.load(SCHEDULE,allow_pickle=False)
    rng,known4=bridge("W4",dev,order,train)
    _,known2=bridge("W2",dev,order,train,rng)
    state=[]
    by_role=[]
    steps={"W4":known4,"W2":known2}
    curve={"W0":validate_mle(common,dev)}
    for arm in ("W4","W2","W1","W3"):
        curve[arm]={}
        for step in PLAN["milestones"]:
            if step==1500 and arm in steps and not steps[arm]:
                continue
            guard()
            model=seed_model(dev)
            if step:
                p,d,_=checkpoint(arm,step)
                assert sha(p)==d
                model.load_state_dict(read_weight(p),strict=True)
            model.eval()
            curve[arm][str(step)]=validate(model,common,dev)
            model.eval()
            for index,rows in enumerate(groups):
                if index%4==0:
                    guard()
                first,second=task_grads(model,rows,dev)
                state.append(dict(arm=arm,stage=step,batch=index,metrics=geometry(model,first,second,WEIGHTS[arm])))
                del first,second
            if arm=="W4":
                for role in (*ROLES,"long"):
                    n=0
                    for index,rows in enumerate(groups):
                        if n==4:
                            break
                        vgrad=task_grads(model,rows,dev,role)
                        if vgrad is None:
                            continue
                        by_role.append(dict(arm=arm,stage=step,batch=index,role=role,
                                             metrics=geometry(model,*vgrad,WEIGHTS[arm])))
                        del vgrad
                        n+=1
            print(arm,step,"validated",flush=True)
            del model
    model=seed_model(dev)
    updates=single_step(model,groups,verify,dev,1000)+single_step(model,groups,verify,dev,2000)
    dump(DATA/"gradient_diagnostics.json",dict(full_batch=state,token_role=by_role,validation=curve,
          isolated_actual_adamw_steps=updates,bridge_1500=steps))


if __name__=="__main__":
    main()
