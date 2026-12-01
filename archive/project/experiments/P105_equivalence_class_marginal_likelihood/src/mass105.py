"""Matched finite-view sums, concentration, robust tails and seed uncertainty."""
from collections import defaultdict
from itertools import product
import math
import sys

import numpy as np
from scipy.special import logsumexp, xlogy
from scipy.stats import rankdata, spearmanr, t
from common105 import *

def sdelta(a,b):
    if a==b:
        return 0,None,0.
    sign=1 if a>b else -1
    log_abs=max(a,b)+math.log(-math.expm1(-abs(a-b)))
    return sign,log_abs,sign*math.exp(log_abs)

def summarize(values):
    q=np.asarray(values,dtype=float)
    return dict(mean=float(q.mean()),sd=float(q.std(ddof=1)),median=float(np.median(q)),
         minimum=float(q.min()),maximum=float(q.max()),n=int(q.size))

def triple(vals):
    vals=np.asarray(vals)
    o=summarize(vals)
    radius=t.ppf(.975,2)*o["sd"]/np.sqrt(3)
    return o|dict(values=vals.tolist(),ci95=[o["mean"]-radius,o["mean"]+radius])

def info(s, a, g, known, k, rank):
    ll=np.asarray([float(r["log_probability"]) for r in known[:k]])
    z=float(logsumexp(ll))
    assert z<=1e-12 and np.isfinite(z)
    assert len({r["token_ids_sha256"] for r in known[:k]})==k
    weights=np.exp(ll-z)
    assert math.isclose(weights.sum(),1,abs_tol=1e-12)
    ent=float(-xlogy(weights,weights).sum())
    mass=float(np.exp(z))
    return dict(seed=s,arm=a,structure_id=g,K=k,Z=mass,mean_view_probability=mass/k,Z_underflow=mass==0,log_Z=z,
        log_mean_view_probability=z-math.log(k),r_max=float(weights.max()),
        entropy_effective_views=math.exp(ent),gradient_effective_views=float(1/np.sum(weights**2)),
        log_minority_share=float(ll.min()-z) if k>1 else None,top_view=known[:k][int(ll.argmax())]["view"],
        complete_view_average_nll=float(-ll.mean()), finite_marginal_nll=-z, rank_by_log_Z=float(rank), structure_length=int(known[0]["tokens"]))

def run():
    rows_p=rows(R/"P105_view_probability_manifest.csv")
    source=defaultdict(dict)
    for v in rows_p:
        source[int(v["seed"]),v["arm"],v["structure_id"]][v["view"]]=v
    ids=sorted({r["structure_id"] for r in rows_p})
    assert len(ids)==238
    base={}
    output=[]
    for s,a,k in product(SEEDS,ARMS,(1,2)):
        pool=[[source[s,a,g][v] for v in ("A0","A1")] for g in ids]
        z=[float(logsumexp([float(r["log_probability"]) for r in x[:k]])) for x in pool]
        metrics=[info(s,a,g,x,k,rank) for g,x,rank in zip(ids,pool,rankdata(-np.asarray(z)),strict=True)]
        output+=metrics
        for r in metrics: base[s,a,r["structure_id"],k]=r
    emit(R/"P105_finite_mass_results.csv",output)
    seed_rows=[]
    detail=[]
    compare={}
    generator=np.random.default_rng(1052026)
    indices=generator.integers(0,len(ids),size=(10000,len(ids)))
    def boots(q):
        return np.quantile(q[indices].mean(1),[.025,.975]).tolist()
    for k in (1,2):
        vls=[]
        for s in SEEDS:
            m=[base[s,"MLE",g,k] for g in ids]
            r=[base[s,"REVA",g,k] for g in ids]
            zss=[]
            for g,p,q in zip(ids,m,r,strict=True):
                sign,mag,delta=sdelta(q["log_Z"],p["log_Z"])
                record=dict(seed=s,structure_id=g,K=k,delta_log_Z=q["log_Z"]-p["log_Z"],
                     delta_linear_Z=delta,delta_sign=sign,log_abs_delta=mag,
                     MLE_log_Z=p["log_Z"],REVA_log_Z=q["log_Z"],rank_shift=q["rank_by_log_Z"]-p["rank_by_log_Z"],
                     MLE_r_max=p["r_max"],REVA_r_max=q["r_max"],
                     MLE_gradient_views=p["gradient_effective_views"],REVA_gradient_views=q["gradient_effective_views"])
                detail.append(record)
                zss.append(record)
            vls.append(zss)
            y=np.asarray([v["delta_log_Z"] for v in zss])
            x=np.asarray([v["delta_linear_Z"] for v in zss])
            rnk=float(spearmanr([v["MLE_log_Z"] for v in zss],[v["REVA_log_Z"] for v in zss]).statistic)
            for arm,vals in (("MLE",m),("REVA",r)):
                n=len(vals)
                seed_rows.append(dict(seed=s,arm=arm,K=k,n=n,
                 arithmetic_mean_Z=float(np.mean([v["Z"] for v in vals])),
                 arithmetic_SD_Z=float(np.std([v["Z"] for v in vals],ddof=1)),
                 arithmetic_mean_view_probability=float(np.mean([v["mean_view_probability"] for v in vals])),
                 log_arithmetic_mean_Z=float(logsumexp([v["log_Z"] for v in vals])-math.log(n)),
                 mean_log_Z=float(np.mean([v["log_Z"] for v in vals])),
                 r_max=float(np.mean([v["r_max"] for v in vals])),
                 entropy_effective_views=float(np.mean([v["entropy_effective_views"] for v in vals])),
                 gradient_effective_views=float(np.mean([v["gradient_effective_views"] for v in vals])),
                 original_dominant=sum(v["top_view"]=="A0" for v in vals),
                 underflow_count=sum(v["Z_underflow"] for v in vals)))
            seed_rows.append(dict(seed=s,arm="REVA_MINUS_MLE",K=k,n=len(y),arithmetic_mean_Z=float(x.mean()),
               arithmetic_SD_Z=float(x.std(ddof=1)),mean_log_Z=float(y.mean()),SD_log_Z=float(y.std(ddof=1)),
               n_lower=int((y<0).sum()),n_equal=int((y==0).sum()),n_higher=int((y>0).sum()),
               paired_structure_log95=boots(y),paired_structure_linear95=boots(x),spearman_log_Z=rnk))
        ly=np.asarray([[q["delta_log_Z"] for q in s] for s in vls])
        sx=np.asarray([[q["delta_linear_Z"] for q in s] for s in vls])
        y=ly.mean(0)
        x=sx.mean(0)
        ix=np.argsort(-np.abs(x))
        jx=np.argsort(-np.abs(y))
        tails={}
        for f in (.01,.1):
            n=int(math.ceil(f*len(ids)))
            tails[str(f)]=dict(removed=n,linear_mean_after_largest_abs=float(x[ix[n:]].mean()),
              fraction_abs_linear_from_largest=float(np.abs(x[ix[:n]]).sum()/np.abs(x).sum()),
              log_mean_after_largest_abs=float(y[jx[n:]].mean()),
              fraction_abs_log_from_largest=float(np.abs(y[jx[:n]]).sum()/np.abs(y).sum()),
              leading_linear_groups=[ids[j] for j in ix[:n]],
              leading_log_groups=[ids[j] for j in jx[:n]])
        compare[str(k)]=dict(seeds=triple(ly.mean(1)),linear_seed_stats=triple(sx.mean(1)),
           fixed_seed_structure_log95=boots(y),fixed_seed_structure_linear95=boots(x),tails=tails,
           avg_same_structure_delta_log=summarize(y),avg_same_structure_delta_mass=summarize(x),
           structures_lower_in_all_seeds=int((ly<0).all(0).sum()),structures_higher_in_all_seeds=int((ly>0).all(0).sum()))
    emit(R/"P105_seed_level_results.csv",seed_rows)
    emit(R/"P105_model_pair_by_structure.csv", detail)
    nll={}
    for s in SEEDS:
        for v in ("A0","A1"):
            d=[float(source[s,"REVA",g][v]["log_probability"])-float(source[s,"MLE",g][v]["log_probability"]) for g in ids]
            nll[f"{s}_{v}"]=summarize(d)|dict(n_higher=sum(y>0 for y in d))
    increment={}
    for s,a in product(SEEDS,ARMS):
        deltas=np.asarray([base[s,a,g,2]["log_Z"]-base[s,a,g,1]["log_Z"] for g in ids])
        minority=[base[s,a,g,2]["log_minority_share"] for g in ids]
        increment[f"{s}_{a}"]=summarize(deltas)|dict(n_positive=int(sum(deltas>0)),log_minority=summarize(minority))
    save(D/"P105_mass_summary.json",dict(K_evaluated=[1,2],K_4_8="NOT_AVAILABLE",comparisons=compare,
         seed_arms=seed_rows,delta_view_full_logP=nll,increment_from_K1_to_K2=increment,
         paired_structure_bootstrap=dict(draws=10000,seed=1052026,clusters=238)))
    print("P105 finite mass PASS",len(output),len(detail),compare["2"]["seeds"],flush=True)

if __name__=="__main__":
    run()
