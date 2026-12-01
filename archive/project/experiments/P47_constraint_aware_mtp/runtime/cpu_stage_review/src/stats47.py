"""Single-checkpoint paired inference with fresh deduplication on every bootstrap."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import warnings

import numpy as np
from pymatgen.core import Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

import stats46 as history
from stats46 import effect, outcomes, quantile
from study47 import DATA, PLAN, data, dump, key, root


def properties(arm,dec):
    loc=root(arm)/dec
    rows=data(loc/"outcomes.json")
    c,t,s=Counter(),Counter(),Counter()
    score=Counter()
    all_valid=Counter()
    for r in rows:
        if not r["eligible"]:
            continue
        s0=r["target_system"]
        t[s0]+=1
        formula=r["composition"]
        c[formula]+=1
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                struct=Structure.from_dict(data(Path(r["evidence_dir"])/r["structure_json"]))
                cls=str(SpacegroupAnalyzer(struct,symprec=.1,angle_tolerance=5.).get_crystal_system())
        except Exception as e:
            cls=f"UNAVAILABLE:{type(e).__name__}"
        s[cls]+=1
        all_valid[cls]+=1
        if r.get("eform_proxy") is not None:
            score[cls]+=1
    failures=0
    for row in rows:
        n=row["n_nodes"] if row["first_eos"] is None else row["first_eos_nodes"]
        covered=row["covered"] if row["first_eos"] is None else row["first_eos_covered"]
        failures+=n==0 or covered<n
    return dict(arm=arm,decode=dec,coverage_fail=failures,composition=c,target_system=t,
                reconstructed_crystal_system=s,proxy_scored_by_crystal_system=score)


def prop_job(x):
    return properties(*x)


def verdict(merged, cells, p, cost):
    main=merged["A6-A2:C0"]["unique"]
    c2=merged["A6-A2:C2"]["unique"]
    plus=merged["A6-A1:C2"]["unique"]
    directs=["C0","C2"]
    controls=["A3","A4","A5"]
    checks={
        "C0_min_and_lower":main["delta"]>=.03 and main["ci"][0]>0,
        "C2_noninferiority":c2["ci"][0]>=-.02,
        "C2_superior_MLE":plus["ci"][0]>0,
        "C0_novelty":merged["A6-A2:C0"]["novel"]["ci"][0]>=-.02,
        "C2_novelty":merged["A6-A2:C2"]["novel"]["ci"][0]>=-.02,
        "cost":cost<=PLAN["full_cost_max_ratio"]}
    pointwise=[main["delta"]>=.03,c2["delta"]>=-.02,plus["delta"]>0,
               all(merged[f"A6-A2:{d}"]["novel"]["delta"]>=-.02 for d in directs)]
    stalls=[]
    if main["ci"][1]<.03:
        stalls.append("C0 与标准 MTP 的区间上界低于 +3 pp")
    if c2["ci"][1]<-.02 or plus["ci"][1]<=0:
        stalls.append("C2 收益护栏明确失守")
    for d in directs:
        for a in ("A1","A2"):
            g=merged[f"A6-{a}:{d}"]["geometry_ratio"]
            checks[f"geometry_{a}_{d}"]=g["ci"][0]>=.9
            pointwise.append(g["delta"]>=.9)
        proxy=merged[f"A6-A1:{d}"]["proxy_mae"]
        covered=all((cells[a,d]["rate_proxy_coverage"] or 0)>=.9 for a in ("A6","A1"))
        checks[f"proxy_{d}"]=covered and proxy["ci"][1]<=.05
        pointwise.append(covered and proxy["delta"]<=.05)
        if covered and proxy["ci"][0]>.05:
            stalls.append(f"{d} 代理误差伤害区间整体越界")
        n=merged[f"A6-A2:{d}"]["novel"]
        if n["ci"][1]<-.02:
            stalls.append(f"{d} 新颖性损失区间整体越界")
        ratio=cells["A6",d]["reasonable_unique_min"]/cells["A2",d]["reasonable_unique_min"]
        checks[f"throughput_{d}"]=ratio>=.9
    for a in controls:
        e=merged[f"A6-{a}:C0"]["unique"]
        f=merged[f"A6-{a}:C2"]["unique"]
        checks[f"mechanism_{a}"]=e["delta"]>0 and p[a]["holm"]<.05 and f["delta"]>=-.02
        if (e["ci"][1]<0 and f["delta"]<=.02) or all(x["ci"][0]>=-.02 and x["ci"][1]<=.02 for x in (e,f)):
            stalls.append(f"{a} 证明优势或预注册范围内等价")
    status="STOP" if stalls else "GO" if all(checks.values()) else "CONDITIONAL GO" if all(pointwise) else "STOP"
    return dict(status=status,checks=checks,stops=stalls,cost_ratio=cost,
                reason="未达到进入独立 Seed 复核的主效应及护栏组合" if status=="STOP" and not stalls else None)


def main():
    history.PLAN={**history.PLAN,**PLAN,"bootstrap_seed":PLAN["stats_seed"]}
    roster=data(DATA/"roster.json")
    g=sorted(set(q["crystal_group"] for q in roster))
    rng=np.random.default_rng(key("paired generation bootstrap"))
    b=rng.multinomial(len(g),np.full(len(g),1/len(g)),size=PLAN["bootstrap"])
    elem=[(a,d) for a in (*PLAN["arms"],"A6T") for d in ("C0","C2")]
    cells={}
    mx={}
    for a,d in elem:
        p=root(a)/d
        cells[a,d],mx[a,d]=outcomes(p,42,a,d,g,b)
        print("Statistics",a,d,cells[a,d]["unique"],flush=True)
    contrasts={}
    pvals={}
    for a in ("A0","A1","A2","A3","A4","A5"):
        for d in ("C0","C2"):
            out={}
            for k,v in mx["A6",d].items():
                other=mx[a,d][k]
                stat,ds=effect(v,other,k)
                out[k]=stat
                if k=="unique" and d=="C0" and a in ("A3","A4","A5"):
                    pvals[a]={"p":float((1+np.sum(ds-np.mean(ds)>=stat["delta"]))/(1+len(ds)))}
            l,r=mx["A6",d]["geometry"],mx[a,d]["geometry"]
            q=l[1]/r[1]
            out["geometry_ratio"]=dict(delta=l[0]/r[0],ci=quantile(q))
            contrasts[f"A6-{a}:{d}"]=out
    adjusted=0.
    for i,(a,q) in enumerate(sorted(pvals.items(),key=lambda kv:kv[1]["p"])):
        adjusted=max(adjusted,(3-i)*q["p"])
        q["holm"]=min(1.,adjusted)
    for d in ("C0","C2"):
        contrasts[f"A6T-A2:{d}"]={k:effect(v,mx["A2",d][k],k)[0] for k,v in mx["A6T",d].items()}
    rec=data(root("A6")/"receipt.json")
    cost=(rec["counts"]["step_s"]+rec["setup_s"])/rec["time_match"]["baseline_active_s"]
    decision=verdict(contrasts,cells,pvals,cost)
    with ProcessPoolExecutor(max_workers=6) as pool:
        p=list(pool.map(prop_job,elem))
    for q in p:
        cells[q["arm"],q["decode"]]["coverage_fail"]=q["coverage_fail"]
    dump(DATA/"property_distributions.json",p)
    dump(DATA/"results.json",dict(cells=list(cells.values()),contrasts=contrasts,mechanism_holm=pvals,decision=decision))
    print(decision,flush=True)


if __name__=="__main__":
    main()
