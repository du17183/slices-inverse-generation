"""Candidate-only selection. No test evaluator values enter the choice functions."""
from collections import Counter,defaultdict
from itertools import combinations
import math,sys,time
import numpy as np
from io111 import *

QUALITY=("valid","eform_hit","gap_hit","joint")
FEATURES=(*QUALITY,"parsed","native","relax","unique_ratio","geometry","unique_conditional_geometry",
          "median_pairwise","nearest","angle_geometry","max_cluster_share","cluster_coverage","e3_coverage",
          "cif_unique","normalized_unique","e3_unique","geometry_clusters","eform_mae","gap_mae")

def take(rows,d,method,R,seed,target,lam=None):
    if len(rows)<R or len(d)!=len(rows):raise ValueError("Unpaired pool")
    ranked=sorted(range(len(rows)),key=lambda j:(not rows[j]["valid"],rows[j]["score"] is None,-(rows[j]["score"] or 0),j))
    choices=[]
    steps=[]
    def add(i,why,val):
        choices.append(i);steps.append(dict(candidate=i,reason=why,selection_score=val))
    if method=="D1":
        for j in sorted(range(len(rows)),key=lambda j:key("output",target,seed,j))[:R]:
            add(j,"fixed-random",None)
        return choices,steps
    if method=="D2":
        for i in ranked[:R]:add(i,"P0-quality",rows[i]["score"])
        return choices,steps
    if method not in {"D3","D4"}:raise ValueError(method)
    good=[i for i in ranked if rows[i]["valid"] and rows[i]["score"] is not None and rows[i]["fingerprint"]
          and (method!="D4" or rows[i]["P0_error"]<=.35)]
    if good:
        add(good[0],"quality-start",rows[good[0]]["score"])
    while len(choices)<R:
        more=[j for j in good if j not in choices]
        if not more:
            i=next(j for j in ranked if j not in choices)
            add(i,"quality-fallback",rows[i]["score"])
            continue
        nearest=lambda j:min(float(d[j][i]) for i in choices)
        val=(lambda j:lam*rows[j]["score"]+(1-lam)*nearest(j)) if method=="D3" else nearest
        j=max(more,key=lambda j:(val(j),rows[j]["score"],-j))
        add(j,"MMR" if method=="D3" else "MaxMin",val(j))
    return choices,steps

def mean(x):
    z=[float(v) for v in x if v is not None]
    return float(np.mean(z)) if z else None

def measure(pool,i,K):
    rows=pool["rows"];d=pool["distance"];existing=[j for j in i if rows[j]["valid"]]
    good_fp=[j for j in existing if rows[j]["fingerprint"]]
    vals=[d[a][b] for a,b in combinations(i,2)]
    rr=[rows[j] for j in i]; n=len(rr)
    seen={}
    for j in good_fp:seen.setdefault(rows[j]["e3"],j)
    iii=list(seen.values())
    cond=[d[a][b] for a,b in combinations(iii,2)]
    c=Counter(rows[j].get("cluster") for j in good_fp)
    pool_classes={r["e3"] for r in rows[:K] if r["valid"]}
    pool_clusters={r["cluster"] for r in rows[:K] if "cluster" in r}
    A=[pool["angle_distance"][a][b] for a,b in combinations(good_fp,2) if pool["angle_distance"][a][b]>=0.]
    number=len({rows[j]["e3"] for j in existing})
    hits={k:float(sum(bool(r[k]) for r in rr))/n for k in (*QUALITY,"parsed","native","relax")}
    return hits|dict(geometry=mean(vals) or 0.,unique_conditional_geometry=mean(cond),median_pairwise=float(np.median(vals)) if vals else 0.,
        nearest=mean([min(d[j][k] for k in i if k!=j) for j in i]) if len(i)>1 else 0.,
        angle_geometry=mean(A),unique_ratio=number/n,e3_unique=number,
        cif_unique=len({rows[j]["cif_sha"] for j in existing if rows[j]["cif_sha"]}),
        normalized_unique=len({rows[j]["standard_sha"] for j in existing if rows[j]["standard_sha"]}),
        geometry_clusters=len(c),max_cluster_share=max(c.values())/len(good_fp) if c else None,
        cluster_coverage=len(c)/len(pool_clusters) if pool_clusters else None,
        e3_coverage=number/len(pool_classes) if pool_classes else None,
        eform_mae=mean([r["eform_error"] for r in rr]),gap_mae=mean([r["gap_error"] for r in rr]),
        geometry_cluster_distribution=dict(c),eform_n=sum(r["eform_error"] is not None for r in rr),
        gap_n=sum(r["gap_error"] is not None for r in rr),
        condition_success_n=len(existing),eform_hit_if_valid=sum(r["eform_hit"] for r in rr)/len(existing) if existing else None,
        gap_hit_if_valid=sum(r["gap_hit"] for r in rr)/len(existing) if existing else None,
        joint_hit_if_valid=sum(r["joint"] for r in rr)/len(existing) if existing else None,
        selected_ids=[rows[j]["id"] for j in i],selected_draws=i,
        selected_valid=[rows[j]["valid"] for j in i])

def experiments(pools,stage,lam,ks=None,sensitivity=False):
    operations=[]; choices=[]; tim=Counter()
    for p in pools:
        pol=p["policy"]
        n=len(p["rows"])
        if pol=="greedy":
            if sensitivity:continue
            selected=measure(p,[0],1)
            operations.append(dict(target=p["target_id"],seed=p["seed"],K=1,method="D0",policy=pol,**selected))
            continue
        k_values=ks or [n]
        if pol!="default" and not sensitivity:continue
        for K in k_values:
            rr=2 if stage=="pilot" else 3
            if K>n or K<rr:continue
            for method in ("D1","D2","D3","D4") if pol=="default" and not sensitivity else ("D1",):
                body=p["rows"][:K]
                t=time.perf_counter()
                chosen,steps=take(body,p["distance"][:K],method,rr,p["seed"],p["target_id"],lam)
                dt=time.perf_counter()-t
                tim[method,K]+=dt
                selected=measure(p,chosen,K)
                operations.append(dict(target=p["target_id"],seed=p["seed"],K=K,method=method,policy=pol,**selected,
                    quality_fallback=sum(s["reason"]=="quality-fallback" for s in steps)))
                picked={v["candidate"]:v for v in steps}
                for j,r in enumerate(body):
                    choices.append(dict(target=p["target_id"],seed=p["seed"],K=K,method=method,policy=pol,draw=r["draw"],id=r["id"],
                        selected=j in chosen,rank=chosen.index(j)+1 if j in chosen else None,valid=r["valid"],
                        P0=r["P0"],score=r["score"],reason=picked[j]["reason"] if j in picked else
                        ("invalid_or_unavailable" if not r["valid"] else "lower_priority_in_frozen_rule"),
                        selection_score=picked[j]["selection_score"] if j in picked else None))
    return operations,choices,tim

def pilot_gate():
    p=D/"pilot";pools=read(p/"pools.json")
    observed=read(M/"pilot_lease.json")
    default=[q for q in pools if q["policy"]=="default"]
    root=p/"evaluation/work"
    timing=[read(root/k/"receipt.json")["wall_s"] for k in ["p0","alignn"]]
    cpu=read(root/"geometry_receipt.json")["seconds"]+max(timing)+read(p/"metric_receipt.json")["seconds"]
    g=read(p/"generation_receipt.json")
    n=g["requests"]
    ok=read(p/"scheduler_canary.json")["status"]=="PASS" and len(default)==64 and n==512
    valid=[r for q in default for r in q["rows"] if r["valid"]]
    coverage=sum(all(r[k] is not None for k in ("P0","eform","gap")) for r in valid)/len(valid) if valid else 0.
    ok=ok and coverage>=.90 and len(valid)>=64 and observed["released"]
    avail=read(M/"identity.json")["rosters"]["test"]["count"]
    spaces=[]
    for candidates in (238,192,160,128,96,64):
        if candidates>avail:continue
        upcoming=64*9+candidates*25
        ps=1.35*cpu*upcoming/n+cpu
        gs=1.35*observed["seconds"]*upcoming/n+observed["seconds"]
        spaces.append(dict(n=candidates,projected_total_cpu_s=ps,projected_total_gpu_s=gs,go=ps<=2700 and gs<=2340))
    ntest=next((r["n"] for r in spaces if r["go"]),None)
    valid2=[q for q in default if sum(r["valid"] for r in q["rows"])>=2]
    final=dict(go=bool(ok and ntest),test_n=ntest,available=avail,assessed_scales=spaces,coverage=coverage,
               default_pool_count=len(default),default_valid=len(valid),targets_at_least_2=len(valid2),
               charged_cpu_seconds=cpu,charged_gpu_seconds=observed["seconds"],stage_request_count=n,
               use_pilot_outcome_direction=False,canary=read(p/"scheduler_canary.json"))
    save(M/"pilot_gate.json",final)
    out,why,t=experiments(pools,"pilot",.7)
    s,_,_=experiments(pools,"pilot",.7,sensitivity=True)
    save(p/"selections.json",out);save(p/"sensitivity.json",s)
    emit(p/"selection_ledger.csv",why)
    print(final,flush=True)
    return final["go"]

def validation():
    p=D/"validation"
    a=read(p/"pools.json")
    rows_=[r for o in a if o["policy"]=="default" for r in o["rows"] if r["valid"]]
    coverage=sum(all(r[k] is not None for k in ("P0","eform","gap")) for r in rows_)/len(rows_) if rows_ else 0.
    t=[]
    for l in (.5,.7,.9):
        out,_,_=experiments(a,"validation",l)
        contrasts={z:mean([r[z] for r in out if r["method"]=="D3"])-mean([r[z] for r in out if r["method"]=="D2"])
                   for z in (*QUALITY,"unique_ratio","geometry")}
        ok=all(contrasts[z]>=-.02 for z in QUALITY) and contrasts["unique_ratio"]>=0
        t.append(dict(lam=l,feasible=ok,min_quality=min(contrasts[z] for z in QUALITY),delta=contrasts))
    biggest=max(t,key=lambda x:(x["feasible"],x["delta"]["geometry"] if x["feasible"] else x["min_quality"],
                               x["delta"]["geometry"],x["lam"]))
    out,w,clock=experiments(a,"validation",biggest["lam"])
    save(p/"selections.json",out)
    emit(p/"selection_ledger.csv",w)
    v=read(M/"pilot_gate.json")
    formal=coverage>=.9 and bool(v["go"])
    lock=dict(formal_go=formal,test_n=v["test_n"],lam=biggest["lam"],calibration=t,coverage=coverage,
           experiment_protocol=protocol(),validation_pool_sha256=sha(p/"pools.json"),
           selection_source_sha256=sha(__file__))
    save(M/"validation_lock.json",lock)
    print(lock,flush=True)
    return formal

def formal():
    p=D/"test"
    v=read(M/"validation_lock.json")
    assert v["formal_go"] and v["experiment_protocol"]==protocol() and v["selection_source_sha256"]==sha(__file__)
    out,why,time=experiments(read(p/"pools.json"),"test",v["lam"],ks=[4,6,8])
    save(p/"selections.json",out)
    emit(p/"selection_ledger.csv",why)
    save(p/"selection_timing.json",[dict(method=m,K=k,seconds=t) for (m,k),t in sorted(time.items())])
    print("Selected",len(out),"groups with",len(why),"candidate rows",flush=True)
    return True

if __name__=="__main__":
    ok={"pilot":pilot_gate,"validation":validation,"test":formal}[sys.argv[1]]()
    raise SystemExit(not ok)
