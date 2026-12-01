"""Expert similarity and a prefix-only, token-conditioned routing diagnostic."""
from collections import defaultdict
from itertools import combinations
import math

import numpy as np
import torch
from torch.nn import functional as F

from data45 import batch,ROLES


def conditional_mi(role, expert, blocks):
    n=len(role)
    total=0.
    for ix in blocks:
        x=np.zeros((len(ROLES)+2,4),dtype=np.float64)
        np.add.at(x,(role[ix],expert[ix]),1.)
        i,j=np.nonzero(x)
        p=x[i,j]/len(ix)
        total+=len(ix)/n*float(np.sum(p*np.log(p/(x.sum(1)[i]*x.sum(0)[j]/len(ix)**2))))
    return total


def observed_routes(receipts):
    rng=np.random.default_rng(910158)
    target={}
    for layer,items in receipts.items():
        a=np.asarray(items,dtype=np.int64)
        groups=defaultdict(list)
        for i,(token,position,role,expert) in enumerate(a):
            groups[(token,position//32)].append(i)
        blocks=[np.asarray(v) for v in groups.values() if len(v)>=2 and len(set(a[v,2]))>1]
        if not blocks:
            target[layer]=dict(n=len(a),matched_groups=0,reason="Token identity and position leave no role variation")
            continue
        ef=a[:,3]
        prof=a[:,2]
        actual=conditional_mi(prof,ef,blocks)
        sims=[]
        for _ in range(250):
            x=ef.copy()
            for inds in blocks:
                x[inds]=rng.permutation(x[inds])
            sims.append(conditional_mi(prof,x,blocks))
        target[layer]=dict(n=len(a),matched_groups=len(blocks),matched_positions=sum(map(len,blocks)),
            plugin_mi_nats_per_all_token=actual,permuted_mean_nats=float(np.mean(sims)),
            descriptive_upper_tail=(1+sum(x>=actual for x in sims))/(1+len(sims)))
    return target


def mean_cos(a,b):
    return float(F.cosine_similarity(a.float(),b.float(),dim=-1).mean())


def probe(net,rows):
    captures={}
    handles=[]
    pick={}
    for stream,items in enumerate(getattr(net,"adapters",[])):
        for i,e in enumerate(items):
            router=getattr(e,"router",None)
            if router is None:
                continue
            key=f"{stream}:{i}"
            pick[key]=router
            def save(name):
                def f(module,inputs):
                    captures[name]=inputs[0].detach().clone()
                return f
            handles.append(router.register_forward_pre_hook(save(key)))
    try:
        result={}
        route=defaultdict(list)
        with torch.inference_mode():
            ids,y,roles,prop,sym,_=batch(rows)
            _=net(ids,prop=prop,sym=sym)[0]
            for key,router in pick.items():
                z=captures[key]
                valids=y>=0
                flat=z[:,1:][valids]
                flat=flat[::max(1,len(flat)//192)][:192]
                expert=[output(flat) for output in router.experts]
                params=[torch.cat([p.flatten() for p in module.parameters()]) for module in router.experts]
                pairs=[]
                for i,j in combinations(range(len(expert)),2):
                    pairs.append(dict(experts=[i,j],parameter_cosine=mean_cos(params[i],params[j]),
                        same_input_output_cosine=mean_cos(expert[i],expert[j]),
                        same_input_relative_l2=float((expert[i]-expert[j]).norm()/(expert[i].norm()+expert[j].norm()).clamp_min(1.e-12))*2))
                result[key]=dict(n=len(flat),pairs=pairs)
                assignments=getattr(router,"last",None)
                if assignments is None or not hasattr(router,"migration_weight"):
                    continue
                use=assignments[:,1:]
                for i in range(len(ids)):
                    for j in range(1,int(valids[i].sum())):
                        tag=int(roles[i,j-1])
                        route[key].append((int(ids[i,j]),j,tag,int(use[i,j])))
                if router.shared is not None:
                    shared=router.shared(flat)
                    result[key]["shared_output_rms"]=float(shared.square().mean().sqrt())
                    result[key]["experts_output_rms"]=[float(q.square().mean().sqrt()) for q in expert]
        return {"same_hidden_input":result,"role_conditioned_on_token_and_32position_bin":observed_routes(route),
            "limit":"Token-level resampling is descriptive. Positions within a sequence are dependent. Similarity measures direct module responses to the same input."}
    finally:
        for h in handles:
            h.remove()
