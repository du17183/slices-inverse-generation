"""Determine whether current-prefix geometry adds information beyond controls."""
import ast
from collections import Counter, defaultdict
from itertools import combinations
import math
import time

import numpy as np
from scipy.stats import rankdata,spearmanr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from constraints import Grammar

from io32 import DATA,G,P31,csv_out,dump,read,rows,seed,STOI,VOCAB,member
from signature32 import capture,FIELDS


def edit(a,b):
    if not a or not b:
        return max(len(a),len(b))
    masks=defaultdict(int)
    for i,x in enumerate(a):
        masks[x]|=1<<i
    limit=(1<<len(a))-1
    pv=limit
    mv=0
    high=1<<(len(a)-1)
    score=len(a)
    for tok in b:
        eq=masks[tok]
        xv=eq|mv
        xh=((((eq&pv)+pv)^pv)|eq)&limit
        ph=(mv|~(xh|pv))&limit
        mh=pv&xh
        score+=int(bool(ph&high))-int(bool(mh&high))
        ph=((ph<<1)|1)&limit
        mh=(mh<<1)&limit
        pv=(mh|~(xv|ph))&limit
        mv=ph&xv
    return score


def census():
    for f in ("data/p30_request_index.json","data/structural_features.csv","data/pool_manifest.json"):
        member(P31,P31/f)
    p=read(P31/"data/pool_manifest.json")
    use=[v for v in p if v["decoder"]=="C2"]
    ids={k for v in use for k in v["candidate_ids"]}
    features={}
    for q in rows(P31/"data/structural_features.csv"):
        if q["sample_id"] in ids:
            features[q["sample_id"]]={k:np.array(ast.literal_eval(q[k])) for k in ("rdf","composition_feature","independent")}
            features[q["sample_id"]]["logv"]=math.log(float(q["primitive_volume_per_atom"]))
    archive={r["sample_id"]:r for r in read(P31/"data/p30_request_index.json") if r["sample_id"] in ids}
    assert set(features)==set(archive)==ids
    g=Grammar(STOI)
    data={}
    for i,r in archive.items():
        ids=r["token_ids"][:r["first_eos"]]
        tokens=[VOCAB[z] for z in ids]
        rel={f"r{int(100*s):02d}":max(1,int(len(tokens)*s)) for s in G["relative_sections"]}
        pos={f"t{t}":t for t in G["absolute_tokens"] if t<=len(tokens)}
        cuts=dict(rel,**pos)
        found=capture(g,tokens,set(cuts.values()))
        r["snapshot"]={k:dict(found[j],length=j) for k,j in cuts.items()}
        r["prefix_ids"]=ids
    # Prefix connection assertions using randomized future substitutions plus fresh parser runs.
    n=0
    for j,r in enumerate(archive.values()):
        if j%9:
            continue
        words=[VOCAB[x] for x in r["prefix_ids"]]
        t=len(words)//2
        r1=capture(g,words,{t})[t]
        # Never pass full length into signature; only the monitoring script schedules its offline probes.
        r2=capture(g,[*words[:t],*reversed(words[t:])],{t})[t]
        r3=capture(g,words[:t],{t})[t]
        assert r1==r2==r3
        n+=1
    dump(DATA/"prefix_causality.json",dict(passed=True,causal_replays=n,fields=FIELDS,
          n_structures=len(archive),memo="Independent prefix, changed future, and committed graph state all agree."))
    return use,archive,features


def total_variation(a,b):
    na,nb=sum(a.values()),sum(b.values())
    return .5*sum(abs(a.get(k,0)/na-b.get(k,0)/nb) for k in set(a)|set(b))


def pair_table(pools,archive,feat):
    result=[]
    for p in pools:
        for a,b in combinations(p["candidate_ids"],2):
            x,y=archive[a],archive[b]
            sa,sb=feat[a],feat[b]
            frozen_distance=1-np.clip(.75*(sa["rdf"]@sb["rdf"])+.15*(sa["composition_feature"]@sb[
                "composition_feature"])+.10*math.exp(-abs(sa["logv"]-sb["logv"])),0,1)
            independent=float(np.linalg.norm(sa["independent"]-sb["independent"])/math.sqrt(12))
            for k in sorted(x["snapshot"].keys()&y["snapshot"].keys()):
                m,n=x["snapshot"][k],y["snapshot"][k]
                if m["signature"] is None or n["signature"] is None:
                    continue
                ma,nb=m["n"],n["n"]
                ga,gb=m["length"],n["length"]
                da=np.array(m["signature"])
                db=np.array(n["signature"])
                desc=float(np.linalg.norm(da-db)/math.sqrt(len(da)))
                q=edit(x["prefix_ids"][:ga],y["prefix_ids"][:gb])/max(ga,gb)
                tv=total_variation(m["composition"],n["composition"])
                result.append(dict(a=a,b=b,pool=p["pool_sha"],model=p["model"],cohort=p["cohort"],
                    task=x["task"],seed=p["seed"],at=k,graph=desc,final_fp=float(frozen_distance),
                    final_independent=independent,edit=q,n_min=min(ma,nb),n_diff=abs(ma-nb),length_max=max(ga,gb),
                    length_diff=abs(ga-gb),element_min=min(len(m["composition"]),len(n["composition"])),
                    element_diff=abs(len(m["composition"])-len(n["composition"])),comp_tv=tv))
    return result

CONTROLS=("edit","n_min","n_diff","length_max","length_diff","element_min","element_diff","comp_tv")


def corr_pools(x,y,g):
    outer=np.array(g)
    groups=sorted(set(g))
    storage=[]
    for pool in groups:
        same=outer==pool
        xx=x[same]; yy=y[same]
        # Equal pool weight regardless of size. Raw residual means already centered.
        storage.append([float((xx*yy).mean()),float((xx*xx).mean()),float((yy*yy).mean())])
    return np.array(storage),groups


def calculate(rows_,feature):
    bucket=defaultdict(list)
    for r in rows_:
        bucket[r["pool"]].append(r)
    old=[v for k,v in bucket.items() if len(v)>=6]
    table=sum(old,[])
    if len(old)<6 or len({r["seed"] for r in table})<3:
        return dict(n=len(table),pools=len(old),unavailable="insufficient strata")
    pos=np.asarray([r["seed"] for r in table])
    groups=[r["pool"] for r in table]
    metrics=np.asarray([[r["graph"],r[feature],*[r[k] for k in CONTROLS]] for r in table],dtype=float)
    raw_rho=float(spearmanr(metrics[:,0],metrics[:,1]).statistic)
    # Pool-local ranks prevent a crystal-system or model mean from driving the result.
    ranked=np.empty_like(metrics)
    current=0
    for x in old:
        sl=slice(current,current+len(x))
        ranks=np.column_stack([rankdata(c) for c in metrics[sl].T])
        ranked[sl]=ranks/(len(x)+1)-.5
        current+=len(x)
    residue=np.zeros((len(metrics),2))
    for sid in sorted(set(pos)):
        a=pos!=sid
        b=~a
        pol=PolynomialFeatures(degree=2,include_bias=False)
        s=StandardScaler()
        xx=s.fit_transform(pol.fit_transform(ranked[a,2:]))
        yy=s.transform(pol.transform(ranked[b,2:]))
        reg=Ridge(alpha=4.0)
        reg.fit(xx,ranked[a,:2])
        residue[b]=ranked[b,:2]-reg.predict(yy)
    # Remove intercept by pool after cross-fit, absorbing fixed conditions explicitly.
    group_arr=np.array(groups)
    unique=set(groups)
    pool_seed={r["pool"]:r["seed"] for r in table}
    for p in unique:
        mask=group_arr==p
        residue[mask]-=residue[mask].mean(axis=0)
    stats,keys=corr_pools(residue[:,0],residue[:,1],groups)
    def combine(ss):
        x,y,z=np.moveaxis(ss,-1,0)
        m=np.sqrt(y*z)
        return np.divide(x,m,out=np.zeros_like(x),where=m>1e-14)
    partition=defaultdict(list)
    for i, key in enumerate(keys):
        partition[pool_seed[key]].append(i)
    rng=np.random.default_rng(seed("graph_bootstrap",feature,table[0]["at"]))
    boots=sum(stats[rng.choice(v,(G["bootstrap_reps"],len(v)))].sum(axis=1) for v in partition.values())
    ci=np.quantile(combine(boots),(.025,.975)).tolist()
    return dict(n=len(table),pools=len(keys),rho_uncontrolled=raw_rho,
                partial_rho=float(combine(stats.mean(axis=0))),ci95=ci,
                by_seed={str(i):float(combine(stats[v].mean(0))) for i,v in partition.items()})


def main():
    start=time.monotonic()
    # Exact known Levenshtein checks, including insertions/deletions and token repetitions.
    assert edit("banana","bana")==2 and edit([1,2,3],[1,3,4])==2 and edit("abc","xyzw")==4
    p,t,f=census()
    q=pair_table(p,t,f)
    csv_out(DATA/"graph_pairs.csv",q)
    rows_=defaultdict(list)
    for r in q:
        rows_[r["at"]].append(r)
    summary={k:{v:calculate(rr,v) for v in ("final_independent","final_fp")}
             for k,rr in sorted(rows_.items())}
    primary_k=f"t{G['primary_tokens']}"
    primary=summary[primary_k]["final_independent"]
    confirmation=summary[primary_k]["final_fp"]
    useful="partial_rho" in primary and primary["pools"]>=G["min_pools"]
    gate=dict(support=useful,minimum_effect=useful and primary["partial_rho"]>=G["abs_signal_min"],
              positive_ci=useful and primary["ci95"][0]>0,
              seed_direction=useful and sum(v>0 for v in primary["by_seed"].values())>=2,
              confirm_geometry="partial_rho" in confirmation and confirmation["partial_rho"]>0)
    subgroup={}
    bins={"n_min<=8":lambda r:r["n_min"]<=8,"9<=n_min<=12":lambda r:9<=r["n_min"]<=12,
          "13<=n_min":lambda r:r["n_min"]>=13}
    for k,fn in bins.items():
        subgroup[k]=calculate([r for r in rows_[primary_k] if fn(r)],"final_independent")
    for task in ("eform","bandgap","joint"):
        subgroup[task]=calculate([r for r in rows_[primary_k] if r["task"]==task],"final_independent")
    dump(DATA/"graph_gate.json",dict(passed=all(gate.values()),checks=gate,primary=primary_k,
              results=summary,subgroups=subgroup,pairs=len(q),pool_bootstrap_reps=G["bootstrap_reps"],
              wall_s=time.monotonic()-start,metric_controls=CONTROLS))
    print("PREFIX CPU",gate,primary,confirmation,flush=True)

if __name__=="__main__":
    main()
