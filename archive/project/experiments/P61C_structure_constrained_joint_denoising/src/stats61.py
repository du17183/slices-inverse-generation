"""Analyze fixed and live budget streams from complete, frozen raw records."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import math
import os
from pathlib import Path
import time
import warnings

import numpy as np
from pymatgen.core import Structure
from scipy.cluster.hierarchy import fcluster,linkage
from scipy.spatial.distance import squareform

from common61 import H, dump,load,seed
from freeze61 import rows
from run61 import ARMS,P
from geometry38 import metric,profile

LAST=str(P["primary_budget_fraction"])


def retained(rs):
    seen=set()
    for r in rs:
        x=r["structure_class"]
        if x is not None and x not in seen:
            seen.add(x)
            yield r


def prop(r):
    x=r.get("eform_proxy")
    return abs(x-P["target"]) if r["reasonable"] and x is not None and math.isfinite(x) else None


def measure(rows_,common=None):
    common=common or []
    n=len(rows_)
    novel_common={r["structure_class"] for r in retained(common) if r["novel"] is True}
    seen_base={r["structure_class"] for r in common}
    uniq=list(retained(rows_))
    new=[r for r in uniq if r["novel"] is True and r["structure_class"] not in seen_base]
    props=[e for r in rows_ if (e:=prop(r)) is not None]
    return dict(n=n,eligible=sum(r.get("fixed_token_ok") is True for r in rows_),
        c2_pass=sum(r["readout_status"]=="OK" and r["eos_prefix_legal"] for r in rows_),
        reasonable=sum(r["reasonable"] for r in rows_),rebuilt=sum(r["full_reconstruction"] for r in rows_),
        unique=len(uniq),novel=sum(r["novel"] is True for r in uniq),uncertified_novel=sum(r["novel"] is None for r in uniq),
        added_novel=len(new),union_novel=len(new)+len(novel_common),
        union_reasonable=sum(r["reasonable"] for r in common+rows_),
        union_requests=len(common)+n,union_unique=len(list(retained(common+rows_))),
        avg_prop=float(np.mean(props)) if props else None,prop_n=len(props),hits=sum(x<=P["hit_halfwidth"] for x in props),
        status=dict(Counter(r["status"] for r in rows_)),compositions=dict(Counter(r.get("composition") for r in uniq)),
        actual_c2_causes=dict(Counter(r["readout_status"] for r in rows_ if r["readout_status"]!="OK")))


def read_all(phase="main"):
    return {a:rows(phase,a) for a in ("base",*ARMS)}


def select(x,indices):
    used=set(indices)
    return [r for r in x if r["block"] in used]


def get_accepted(data,arm,rule):
    return select(data[arm],rule["accepted"])


def get_attempts(data,arm,rule):
    last=rule["overshoot"]
    return select(data[arm],rule["accepted"]+([last["block"]] if last is not None else []))


def elapsed_cost(cost):
    return np.array([cost["device_span_s"],cost["parse_reconstruct_cpu_s"]+cost["generation_cpu_s"],cost["match_cpu_s"]])


def interval(data):
    return np.quantile(data,[.025,.975]).tolist() if len(data) else None


def attribute_joint_traces():
    result=Counter()
    for block in sorted((H/"generation/main").glob("block_*.json")):
        a=load(block)
        for i,(c,j) in enumerate(zip(a["A3"][0],a["A5"][0],strict=True)):
            assert c["request_id"]==j["request_id"]
            assert c["policy_mask_slots"]==j["policy_mask_slots"]
            if c["fixed_token_ok"] is None:
                assert j["fixed_token_ok"] is None
                continue
            result["eligible"]+=1
            count=len(j["joint_trace"])
            if count:
                result["rows_with_joint"]+=1
            result["joint_calls_with_support"]+=count
            result["rows_marginal_reveal"]+=any(sum(t["reveal"])==1 for t in j["joint_trace"])
            result["rows_full_pair_reveal"]+=any(sum(t["reveal"])==2 for t in j["joint_trace"])
            result["rows_A5_different_raw"]+=c["token_ids"]!=j["token_ids"]
            if j["readout_status"]=="NO_LOCAL_JOINT_SUPPORT":
                result["rows_no_support"]+=1
            for t in j["joint_trace"]:
                assert len(t["pairs"])==len(t["probabilities"]) and abs(sum(t["probabilities"])-1)<3e-5
    return result


def groups_catalog(x,gmap):
    return [(gmap[r["request_id"]],r["structure_class"],r["novel"] is True) for r in x if r["structure_class"]]


def measure_grouped(x,w,base):
    first={}
    for g,c,good in x:
        if w[g]:
            first.setdefault(c,good)
    return sum(good and c not in base for c,good in first.items())


def boots(cohort,ledger,book,comparisons):
    groups=sorted({r["crystal_group"] for r in cohort["base"]})
    group_ids={x:i for i,x in enumerate(groups)}
    rg={r["request_id"]:group_ids[r["crystal_group"]] for r in cohort["base"]}
    base=groups_catalog(cohort["base"],rg)
    all_catalog={a:groups_catalog(cohort[a],rg) for a in ARMS}
    blocks={}
    fits={}
    prefix={}
    for a in ARMS:
        rule=book[a][LAST]
        subset=get_accepted(cohort,a,rule)
        fits[a]=groups_catalog(subset,rg)
        by={}
        counts=defaultdict(Counter)
        for r in get_attempts(cohort,a,rule):
            b=r["block"]
            counts[b][rg[r["request_id"]]]+=1
            if r["structure_class"]:
                by.setdefault(b,[]).append((rg[r["request_id"]],r["structure_class"],r["novel"] is True))
        blocks[a]=[(b,elapsed_cost(ledger[a][b]),[(k,n/sum(w.values())) for k,n in w.items()],by.get(b,[]))
                    for b,w in sorted(counts.items())]
        prefix[a]=np.array(rule["cap"])
    rng=np.random.default_rng(seed("preregistered group bootstrap"))
    weights=rng.multinomial(len(groups),[1/len(groups)]*len(groups),size=P["main_ci_repetitions"])
    res={tag:[] for tag in comparisons}
    reweighted={tag:[] for tag in comparisons if tag.startswith("budget")}
    for w in weights:
        common={c for g,c,_ in base if w[g]}
        seq={a:measure_grouped(fits[a],w,common) for a in ARMS}
        fixed={a:measure_grouped(all_catalog[a],w,common) for a in ARMS}
        virtual={}
        for a,entries in blocks.items():
            accepted=[]
            spent=np.zeros(3)
            for b,cost,gs,category in entries:
                scale=sum(w[k]*m for k,m in gs)
                spent+=cost*scale
                if np.any(spent>prefix[a]):
                    break
                accepted.extend(category)
            virtual[a]=measure_grouped(accepted,w,common)
        for tag,(left,right) in comparisons.items():
            vals=seq if tag.startswith("budget") else fixed
            res[tag].append(vals[left]-vals[right])
            if tag in reweighted:
                reweighted[tag].append(virtual[left]-virtual[right])
    result={}
    for tag,(a,b) in comparisons.items():
        s1=measure(get_accepted(cohort,a,book[a][LAST]) if tag.startswith("budget") else cohort[a],cohort["base"])
        s2=measure(get_accepted(cohort,b,book[b][LAST]) if tag.startswith("budget") else cohort[b],cohort["base"])
        p=s1["added_novel"]-s2["added_novel"]
        ri=interval(res[tag])
        center=np.array(ri)+p-np.mean(res[tag])
        result[tag]=dict(left=s1["added_novel"],right=s2["added_novel"],delta=p,relative=None if not s2["added_novel"] else p/s2["added_novel"],
            count_percentile=ri,centered_interval=center.tolist(),resamples=len(weights),groups=len(groups))
        if tag in reweighted:
            result[tag]["budget_cost_reweighted_percentile"]=interval(reweighted[tag])
    return result


def paired(left,right,kind):
    x={r["request_id"]:r for r in left}
    y={r["request_id"]:r for r in right}
    values=defaultdict(list)
    for k in sorted(x.keys()&y.keys()):
        a,b=x[k],y[k]
        if kind=="property":
            ar,br=prop(a),prop(b)
            if ar is None or br is None:
                continue
        elif kind=="c2":
            ar=int(a["readout_status"]=="OK")
            br=int(b["readout_status"]=="OK")
        else:
            ar,br=int(a["reasonable"]),int(b["reasonable"])
        values[a["crystal_group"]].append(ar-br)
    if not values:
        return dict(n=0,delta=None,ci=None)
    summ=np.array([sum(a) for a in values.values()])
    cnt=np.array([len(a) for a in values.values()])
    rng=np.random.default_rng(seed("pair std",kind))
    order=rng.integers(len(cnt),size=(4000,len(cnt)))
    return dict(n=int(cnt.sum()),delta=float(summ.sum()/cnt.sum()),ci=interval(summ[order].sum(1)/cnt[order].sum(1)))


def get_profile(row):
    try:
        st=Structure.from_dict(load(Path(row["evidence_dir"])/row["structure_json"]))
        vp=profile(st)
        return row["sample_id"],[x.tolist() if isinstance(x,np.ndarray) else float(x) for x in vp],None
    except Exception as exc:
        return row["sample_id"],None,repr(exc)


def diversity(sections,fp):
    selected={k:[r for r in retained(v) if fp.get(r["sample_id"]) is not None] for k,v in sections.items()}
    n=min(map(len,selected.values()),default=0)
    if n<2:
        return dict(n=n,rows={})
    out={}
    for k,v in selected.items():
        d,a=metric([fp[r["sample_id"]] for r in v])
        rng=np.random.default_rng(seed("equal geometry selection",k))
        summary=[]
        for _ in range(120):
            u=rng.choice(len(v),n,replace=False)
            dd=d[np.ix_(u,u)]
            aa=a[np.ix_(u,u)]
            off=np.triu_indices(n,1)
            closest=dd.copy()
            np.fill_diagonal(closest,np.inf)
            clusters=fcluster(linkage(squareform((dd+dd.T)/2,checks=False),method="complete"),
                               t=.2,criterion="distance")
            aa=aa[off];aa=aa[np.isfinite(aa)]
            summary.append([dd[off].mean(),closest.min(1).mean(),aa.mean() if len(aa) else np.nan,len(set(clusters))])
        mat=np.array(summary)
        out[k]={name:dict(mean=float(np.mean(z)),sample_size_interval=interval(z)) if len(z) else None
                for i,name in enumerate(("pair_distance","nearest_distance","angle","clusters")) for z in [mat[np.isfinite(mat[:,i]),i]]}
    return dict(n=n,rows=out)


def geometry_pair_boot(left,right,fp,groups,name):
    gid={r["request_id"]:r["crystal_group"] for r in groups}
    idx={z:i for i,z in enumerate(sorted(set(gid.values())))}
    arrays=[]
    for cohort in (left,right):
        classes={}
        profiles=[]
        labels=defaultdict(set)
        for r in cohort:
            x=r["structure_class"]
            f=fp.get(r["sample_id"])
            if x is None or f is None:
                continue
            if x not in classes:
                classes[x]=len(profiles)
                profiles.append(f)
            labels[idx[gid[r["request_id"]]]].add(classes[x])
        if len(profiles)<2:
            return dict(n=0,interval=None)
        arrays.append((metric(profiles),labels))
    rng=np.random.default_rng(seed("geometry group bootstrap",name))
    sums=[]
    for _ in range(P["main_ci_repetitions"]):
        keys=set(rng.integers(len(idx),size=len(idx)))
        sets=[sorted(set().union(*(labels[k] for k in keys if k in labels))) for _,labels in arrays]
        n=min(map(len,sets))
        if n<2:
            continue
        off=np.triu_indices(n,1)
        val=[]
        for (matrix,labels),keep in zip(arrays,sets):
            ix=rng.choice(keep,n,replace=False)
            val.append(float(matrix[0][np.ix_(ix,ix)][off].mean()))
        sums.append(val[0]-val[1])
    return dict(n=len(sums),interval=interval(sums),mean=float(np.mean(sums)) if sums else None)

def novelty_distinct(cohort):
    # Trim repeated class references for geometry; link to base under same matcher.
    base={r["structure_class"] for r in cohort["base"]}
    return {a:[r for r in cohort[a] if r["structure_class"] is not None and r["structure_class"] not in base] for a in ARMS}


def main():
    assert os.environ.get("CUDA_VISIBLE_DEVICES")==""
    warnings.filterwarnings("ignore",module="pymatgen")
    then=time.monotonic()
    cohort=read_all()
    frozen=load("configs/formal_lock.json")
    record=load("metrics/main_progress.json")
    allowed=record["budget"]
    cost=record["costs"]
    n_locked=frozen["n"]
    stop_file=H/"metrics/technical_stop.json"
    full=(H/"metrics/main_receipt.json").exists()
    assert full or stop_file.exists()
    receipt=load("metrics/main_receipt.json") if full else load(stop_file)
    if not full:
        assert receipt["status"]=="INCOMPLETE_FIXED_N"
        assert all(not rule["open"] for arm in ARMS for rule in allowed[arm].values())
        # An interrupted batch has no committed evaluator or cost receipt.
        for arm in ARMS:
            cohort[arm]=[r for r in cohort[arm] if r["block"]<record["blocks"]]
    assert len(cohort["base"])==n_locked
    n_committed=len(cohort["A0"])
    assert all(len(cohort[a])==n_committed for a in ARMS)
    assert n_committed==n_locked if full else P["formal_min"]<=n_committed<n_locked
    allm={k:measure(v,cohort["base"] if k!="base" else []) for k,v in cohort.items()}
    curves={}
    for p in (str(f) for f in P["budget_fractions"]):
        curves[p]={}
        for a in ARMS:
            rule=allowed[a][p]
            rq=get_accepted(cohort,a,rule)
            attempt=get_attempts(cohort,a,rule)
            curves[p][a]=dict(accepted=measure(rq,cohort["base"]),attempted=measure(attempt),
                cost=rule["spent"],overshoot=rule["overshoot"],accepted_blocks=rule["accepted"],
                accepted_only_cost=np.sum([elapsed_cost(cost[a][b]) for b in rule["accepted"]],axis=0).tolist() if rule["accepted"] else [0.,0.,0.])
    reference=frozen["baseline"]
    tags={f"fixed_A5_{a}":("A5",a) for a in ("A0","A1","A2","A3","A4")}
    tags["budget_A5_A0"]=("A5","A0")
    tags[f"budget_A5_{reference}"]=("A5",reference)
    effects=boots(cohort,cost,allowed,tags)
    all_profiles=[r for x in cohort.values() for r in x if r["reasonable"]]
    started=time.monotonic()
    with ProcessPoolExecutor(max_workers=P["workers"]) as pool:
        fp_out=list(pool.map(get_profile,all_profiles,chunksize=5))
    dump("metrics/fingerprints.json",fp_out)
    fp={a:d for a,d,z in fp_out}
    geo_fixed=diversity(cohort,fp)
    additions=novelty_distinct(cohort)
    geo_add=diversity(additions,fp)
    subsets={a:get_accepted(cohort,a,allowed[a][LAST]) for a in ARMS}
    geom_budget=diversity({a:cohort["base"]+b for a,b in subsets.items()},fp)
    geom_increment=diversity(novelty_distinct(dict(base=cohort["base"],**subsets)),fp)
    geo_boot={
        "fixed_A5_A0":geometry_pair_boot(cohort["A5"],cohort["A0"],fp,cohort["base"],"fixed"),
        "budget_A5_A0":geometry_pair_boot(cohort["base"]+subsets["A5"],cohort["base"]+subsets["A0"],fp,cohort["base"],"budget"),
        "increment_A5_A0":geometry_pair_boot(additions["A5"],additions["A0"],fp,cohort["base"],"increment"),
    }
    # New-to-common-pool distance uses actual new unique candidates, not row duplicates.
    base_fp=[fp[r["sample_id"]] for r in retained(cohort["base"]) if fp.get(r["sample_id"]) is not None]
    cross_new={}
    for a,vs in additions.items():
        a_fp=[fp[r["sample_id"]] for r in retained(vs) if fp.get(r["sample_id"]) is not None]
        if a_fp:
            d,unused=metric(a_fp,base_fp)
            cross_new[a]=dict(n_new=len(a_fp),n_base=len(base_fp),mean=float(d.mean()),nearest=float(d.min(1).mean()))
    fixed_pairs={a:{key:paired(cohort["A5"],cohort[a],key) for key in ("property","reasonable","c2")} for a in ARMS if a!="A5"}
    pa=get_attempts(cohort,"A5",allowed["A5"][LAST])
    pb=get_attempts(cohort,"A0",allowed["A0"][LAST])
    budget_pairs={k:paired(pa,pb,k) for k in ("reasonable","property","c2")}
    costs={a:{"device_span_s":sum(x["device_span_s"] for x in cost[a]),
               "task_wall_s":sum(x["wall_s"] for x in cost[a]),
               "constraint_host_s":sum(x.get("constraint_host_s",0) for x in cost[a]),
               "physical_forwards":sum(x["forward"] for x in cost[a]),
               "extra_forwards":sum(x.get("extra_forward",0) for x in cost[a]),
               "reconstruction_cpu_s":sum(x["parse_reconstruct_cpu_s"] for x in cost[a]),
               "matching_cpu_s":sum(x["match_cpu_s"] for x in cost[a])} for a in cohort}
    geometry_time=time.monotonic()-started
    strat={}
    for a in ARMS:
        f=defaultdict(list)
        for r in cohort[a]:
            v=prop(r)
            if v is not None:
                # Pymatgen reduced formula stored from exactly the frozen backend.
                f[r["composition"]].append(v)
        strat[a]={k:[len(v),float(np.mean(v))] for k,v in sorted(f.items())}
    smoke=read_all("smoke")
    c0={a:measure(rows("smoke",a)) for a in ("C0","C0_A5")}
    totals=dict(fixed=allm,budget=curves,effects=effects,fixed_pairs=fixed_pairs,budget_pairs=budget_pairs,dev_reference=reference,
        geometry=dict(fixed=geo_fixed,additions=geo_add,budget_pool=geom_budget,budget_additions=geom_increment,
                      direct_new_to_base=cross_new,bootstrap=geo_boot),joint_trace=attribute_joint_traces(),
        costs=costs,property_strata=strat,smokeC0=c0,fp_and_geo_wall_s=geometry_time,total_analysis_wall_s=time.monotonic()-then,
        completion=dict(full=full,planned=n_locked,completed=n_committed))
    dump("metrics/final_statistics.json",totals)
    print("fixed", {a:(x["reasonable"],x["added_novel"],x["c2_pass"]) for a,x in allm.items()},flush=True)
    print("primary budget", {a:(x["attempted"]["reasonable"],x["attempted"]["n"],x["accepted"]["added_novel"]) for a,x in curves[LAST].items()},flush=True)
    print("effects",effects,flush=True)
    

if __name__=="__main__":
    main()
