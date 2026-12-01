"""Audit the archived TOP labels without evaluating a model."""
from collections import Counter, defaultdict
import math

import numpy as np
import torch

from common51 import DATA, EXP, P50, SEEN, dump, provenance, table
from data45 import ROLES, VOCAB, get
from common43 import splitpath
from top50 import probabilities, proximities


WINDOWS=(16,64,128,256,512,1024,2048,4096,8192)
V=len(VOCAB)


def first_distances(labels,v):
    """Independent suffix scan. -1 marks unused vocabulary entries."""
    dist=np.full((len(labels),v),-1,dtype=np.int32)
    for t in range(len(labels)-1,-1,-1):
        if t+1<len(labels):
            row=dist[t+1]
            dist[t]=np.where(row<0,-1,row+1)
        if 0<=labels[t]<v:
            dist[t,labels[t]]=0
    return dist


def scores(dist,w):
    present=(dist>=0)&(dist<w)
    with np.errstate(over="ignore"):
        return np.where(present,w-dist,-np.inf).astype(np.float32)


def normalized(score):
    # Empty target rows have no loss, probability or gradient.
    valid=np.isfinite(score)
    high=np.max(score,axis=-1,keepdims=True)
    high=np.where(np.isfinite(high),high,0)
    x=np.exp(score-high)
    z=x.sum(axis=-1,keepdims=True)
    return np.divide(x,z,out=np.zeros_like(x),where=z>0)


def stable(dist,w):
    allowed=(dist>=0)&(dist<w)
    centered=np.where(allowed,-dist,-np.inf).astype(np.float32)
    high=np.max(centered,axis=-1,keepdims=True)
    high=np.where(np.isfinite(high),high,0)
    shifted=centered-high
    z=np.exp(shifted).sum(axis=-1,keepdims=True)
    logp=shifted-np.log(np.where(z>0,z,1.0))
    return logp,np.exp(logp)


def assert_edges():
    samples=[[-100,-100,999], [2,-100,4,8,0,-100], [3,3,3,1,9]]
    for item in samples:
        arr=first_distances(item,8)
        for w in (1,3,4096,2**25):
            test=np.full_like(arr,-1)
            for t in range(len(item)):
                for d,x in enumerate(item[t:]):
                    if 0<=x<8 and test[t,x]<0:
                        test[t,x]=d
            assert np.array_equal(arr,test)
            l,p=stable(arr,w)
            expected=((arr>=0)&(arr<w)).any(1).astype(int)
            assert np.allclose(p.sum(1),expected,atol=2e-7)
            assert not np.isnan(l).any()
            if w<=4096:
                np.testing.assert_allclose(p,normalized(scores(arr,w)),atol=2e-7)
            else:
                np.testing.assert_allclose(p,stable(arr,4096)[1],atol=2e-7)
    # At huge offsets V1 loses units, but scale-free V2 keeps first occurrence order.
    dist=first_distances([0,1,2],3)
    assert scores(dist,2**25)[0,0]==scores(dist,2**25)[0,1]
    assert stable(dist,2**25)[1][0,0]>stable(dist,2**25)[1][0,1]
    return len(samples)*4+1


def record_ties(score,dist,roles,w,tie_rows,by_distance,information,nearest):
    n=len(dist)
    finite=np.isfinite(score)
    mx=score.max(1)
    top=finite & (score==mx[:,None])
    ntop=top.sum(1)
    # The finite score plateau sizes contain all pair comparisons where strict order is lost.
    if w==4096:
        for t in range(n):
            ids=np.flatnonzero(finite[t])
            _, reverse, cnt=np.unique(score[t,ids],return_inverse=True,return_counts=True)
            tied=cnt[cnt>1]
            gaps=dist[t,ids]
            tied_flags=cnt[reverse]>1
            information["finite_items"]+=len(ids)
            information["finite_tied_items"]+=int(tied_flags.sum())
            information["tied_pairs"]+=int((tied*(tied-1)//2).sum())
            information["strict_pairs"]+=len(ids)*(len(ids)-1)//2
            information["rank_levels_sum"]+=len(cnt)
            information["absent"]+=V-len(ids)
            information["natural_absent_pairs"]+=(V-len(ids))*(V-len(ids)-1)//2
            for d,flag,v in zip(gaps,tied_flags,ids,strict=True):
                cad=by_distance[int(d)]
                cad["candidates"]+=1
                cad["any_finite_tie"]+=int(flag)
                cad["in_tied_top"]+=int(ntop[t]>1 and top[t,v])
                role=roles[t+d]
                nearest[role]["candidates"]+=1
                nearest[role]["any_finite_tie"]+=int(flag)
                nearest[role]["in_tied_top"]+=int(ntop[t]>1 and top[t,v])
    for role in ("ALL",*ROLES):
        mask=np.ones(n,dtype=bool) if role=="ALL" else np.asarray(roles[:n])==role
        x=tie_rows[w,role]
        x["positions"]+=int(mask.sum())
        x["top_tied"]+=int((mask&(ntop>1)).sum())
        x["two_or_more"]+=int((mask&(finite.sum(1)>=2)).sum())
        x["absent_top_count"]+=int((mask&(ntop==0)).sum())
    return top,ntop


def main():
    tests=assert_edges()
    SEEN.add(P50/"src/top50.py")
    book={}
    for split in ("A_train","A_val"):
        path=splitpath(split)
        SEEN.add(path)
        SEEN.add(EXP/"P27_pretrain_transfer"/"data_manifest"/f"{split}.csv")
        samples=get(split)
        sizes=np.asarray([len(row["roles"]) for row in samples])
        starts=np.r_[0,np.cumsum(sizes)]
        raw=np.empty((starts[-1],V),dtype=np.float16)
        exact=np.empty(raw.shape,dtype=np.float32)
        log_stable=np.empty(raw.shape,dtype=np.float32)
        dists=np.empty(raw.shape,dtype=np.int16)
        labels=np.empty(starts[-1],dtype=np.int16)
        token_roles=np.empty(starts[-1],dtype=np.int8)
        for i,s in enumerate(samples):
            a,b=starts[i:i+2]
            shifted=s["ids"][1:]
            labels[a:b]=shifted
            token_roles[a:b]=s["roles"]
            assert labels[b-1]==VOCAB.index("<")
            d=first_distances(shifted,V)
            dists[a:b]=d
            v1=scores(d,4096)
            v0=proximities(shifted,V,4096)
            assert np.array_equal(v0,v1.astype(np.float16))
            raw[a:b]=v0
            exact[a:b]=v1
            log_stable[a:b]=stable(d,4096)[0]
        ties=defaultdict(Counter)
        distance=defaultdict(Counter)
        cand_role=defaultdict(Counter)
        info=Counter()
        roles=np.asarray(ROLES)[token_roles]
        diagnostics=Counter()
        for start in range(0,len(raw),1024):
            slab=slice(start,start+1024)
            d=dists[slab].astype(np.int32)
            l=labels[slab]
            r=roles[slab]
            for w in WINDOWS:
                values=raw[slab] if w==4096 else scores(d,w).astype(np.float16)
                top,ntop=record_ties(values,d,roles[start:],w,ties,distance,info,cand_role)
                if w!=4096:
                    continue
                f0=probabilities(torch.from_numpy(raw[slab])).numpy()
                f1=normalized(exact[slab])
                f2=np.exp(log_stable[slab])
                row=np.arange(len(r))
                pos0, pos1=f0[row,l],f1[row,l]
                present=d>=0
                assert np.all(d[row,l]==0)
                assert np.all((exact[slab]==4096).sum(1)==1)
                assert np.array_equal(d>=0,np.isfinite(raw[slab]))
                assert np.all(top[row,l])
                diagnostics["fp32_v2_max_abs"]=max(diagnostics["fp32_v2_max_abs"],float(np.max(abs(f1-f2))))
                diagnostics["nearest5_den"]+=int(np.minimum(present.sum(1),5).sum())
                for j,p in enumerate((f0,f1,f2)):
                    entropy=-(p*np.log(np.maximum(p,np.finfo(np.float32).tiny))).sum(1)
                    diagnostics[f"entropy{j}"]+=float(entropy.sum(dtype=np.float64))
                    s=(raw,exact,log_stable)[j][slab]
                    order=np.argsort(-s,axis=1,kind="stable")[:,:5]
                    sorted_d=np.sort(np.where(d>=0,d,10000),axis=1)
                    nearest5=(d>=0)&(d<=sorted_d[:,4:5])
                    diagnostics[f"nearest5_n{j}"]+=int(np.take_along_axis(nearest5,order,1).sum())
                    diagnostics[f"recall5_n{j}"]+=int(np.take_along_axis(present,order,1).sum())
                    diagnostics[f"nearest_prob{j}"]+=float(p[row,l].sum(dtype=np.float64))
                    diagnostics[f"top1_vocab_first{j}"]+=int((order[:,0]==l).sum())
                diagnostics["tv_sum"]+=float((abs(f0-f1).sum(1)/2).sum(dtype=np.float64))
                diagnostics["random_tie_exact_top1"]+=float((1./ntop).sum())
        n=len(raw)
        fp16=ties[4096,"ALL"]
        info.update(positions=n,real_true_top_ties_fp32=0,fp16_top_ties=fp16["top_tied"])
        info["kendall_tau_b_finite_pooled"]=math.sqrt(1-info["tied_pairs"]/info["strict_pairs"])
        assert diagnostics["fp32_v2_max_abs"]<=4e-7
        np.savez_compressed(DATA/f"TOP_{split}_targets.npz",v0_fp16=raw,v1_fp32=exact,
           v2_log_probability=log_stable,first_distance=dists,labels=labels,roles=token_roles,
           sequence_starts=starts,groups=[x["group"] for x in samples],vocab=VOCAB)
        table(DATA/f"TOP_{split}_ties.csv",[dict(window=w,role=r,**q,tie_rate=q["top_tied"]/q["positions"],
             v1_top_ties=0,v2_top_ties=0) for (w,r),q in ties.items()])
        table(DATA/f"TOP_{split}_first_distance.csv",[dict(first_distance=d,**{k:q[k] for k in
             ("candidates","any_finite_tie","in_tied_top")},tie_rate=q["any_finite_tie"]/q["candidates"])
             for d,q in sorted(distance.items())])
        table(DATA/f"TOP_{split}_candidate_roles.csv",[dict(role=k,**{j:q[j] for j in
             ("candidates","any_finite_tie","in_tied_top")}) for k,q in sorted(cand_role.items())])
        book[split]=dict(rows=len(samples),labels=n,stats=dict(info),metric=dict(diagnostics),
                         roles={r:dict(ties[4096,r]) for r in ("ALL",*ROLES)})
        print(split,fp16["top_tied"],n,diagnostics["fp32_v2_max_abs"],flush=True)
    dump("top_summary.json",dict(runs=book,edge_cases_pass=tests))
    provenance("top")


if __name__=="__main__":
    torch.set_num_threads(1)
    main()
