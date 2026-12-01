"""Target-cluster inference and deployment-cost analysis for the frozen selectors."""
from collections import Counter,defaultdict
import math
import time
import numpy as np
from scipy.stats import binomtest,norm
from io111 import *
from select111 import FEATURES,QUALITY

C=("D2-D1","D3-D2","D4-D3","D4-D2")

def agg(r,metric):
    groups=defaultdict(list)
    for a in r:
        groups[a["target"]].append(a[metric])
    return {k:mean(x) for k,x in groups.items()}

def mean(a):
    a=[float(x) for x in a if x is not None and np.isfinite(x)]
    return float(np.mean(a)) if a else None

def effect(a,b,seed=1112026):
    ids=sorted(set(a)&set(b))
    work=[(a[j],b[j]) for j in ids if a[j] is not None and b[j] is not None]
    if not work:return dict(n=0,mean_base=None,mean_new=None,delta=None,ci95=None,relative=None,relative_ci95=None,
                        noninferiority_lcb=None,permutation_p=None,target_delta_sd=None,mde80=None)
    arr=np.array(work,dtype=float)
    n=len(arr); old=arr[:,0]; new=arr[:,1]; d=new-old
    g=np.random.default_rng(seed)
    re=g.integers(n,size=(10000,n))
    r0,r1=old[re].mean(1),new[re].mean(1)
    z=r1-r0
    a0,b0=float(old.mean()),float(new.mean())
    ratio=(z[r0>1e-12]/r0[r0>1e-12])
    perm=(np.abs((g.integers(0,2,size=(10000,n))*2-1)@d/n)>=abs(d.mean())-1e-14).sum()
    sd=float(np.std(d,ddof=1)) if n>1 else None
    return dict(n=n,mean_base=a0,mean_new=b0,delta=float(d.mean()),ci95=np.quantile(z,[.025,.975]).tolist(),
      target_delta_sd=sd,mde80=float((norm.ppf(.975)+norm.ppf(.8))*sd/np.sqrt(n)) if sd is not None else None,
      noninferiority_lcb=float(np.quantile(z,.05/8)),relative=(b0-a0)/a0 if a0>1e-12 else None,
      relative_ci95=np.quantile(ratio,[.025,.975]).tolist() if len(ratio) else None,permutation_p=(int(perm)+1)/10001)

def actual_match(data,a,b,outcome,pool):
    # Output-rank alignment is an auxiliary slot diagnostic. No independence is asserted.
    state=Counter()
    for lab in data[a].keys()&data[b].keys():
        for l,r in zip(data[b][lab]["selected_ids"],data[a][lab]["selected_ids"],strict=True):
            state[bool(pool[l][outcome]),bool(pool[r][outcome])]+=1
    n=state[True,False]+state[False,True]
    return dict(only_base=state[True,False],only_new=state[False,True],both=state[True,True],neither=state[False,False],
      mcnemar_slot_p=float(binomtest(state[True,False],n).pvalue) if n else 1.)

def holm(rs,field="permutation_p"):
    running=0.
    for i,x in enumerate(sorted(rs,key=lambda r:r[field])):
        running=max(running,min(1.,(len(rs)-i)*x[field]))
        x["holm"]=running

def cohort(rows_):
    return {(r["target"],r["seed"]):r for r in rows_}

def row_summary(rs):
    out={k:mean([r[k] for r in rs]) for k in FEATURES}
    def sum_(k):
        return sum(r[k] for r in rs)
    comp=Counter(r["target"] for r in rs for is_ok in r["selected_valid"] if is_ok)
    total=sum(comp.values())
    return out|dict(blocks=len(rs),target_count=len({r["target"] for r in rs}),requested_slots=sum(len(r["selected_valid"]) for r in rs),
       valid_slots=sum_( "condition_success_n"),e3_count_across_blocks=sum_( "e3_unique"),raw_cif_count_across_blocks=sum_( "cif_unique"),
       reference_compositions=len({r["target"] for r in rs}),realized_compositions=len(comp),
       composition_hhi=sum((v/total)**2 for v in comp.values()) if total else None,
       eform_predictions=sum_("eform_n"),gap_predictions=sum_("gap_n"),
       fallback_count=sum(r.get("quality_fallback",0) for r in rs),
       geometry_conditional_groups=sum(r["unique_conditional_geometry"] is not None for r in rs),
       covered_comp_blocks=sum(r["condition_success_n"]>0 for r in rs),
       eform_hit_valid=sum(r["eform_hit_if_valid"]*r["condition_success_n"] for r in rs if r["condition_success_n"])/total if total else None,
       gap_hit_valid=sum(r["gap_hit_if_valid"]*r["condition_success_n"] for r in rs if r["condition_success_n"])/total if total else None,
       joint_valid=sum(r["joint_hit_if_valid"]*r["condition_success_n"] for r in rs if r["condition_success_n"])/total if total else None)

def main():
    began=time.monotonic()
    src=D/"test"
    plan=read(M/"validation_lock.json")
    assert plan["formal_go"] and plan["experiment_protocol"]==protocol()
    labels=read(M/"test_targets.json")[:plan["test_n"]]
    info={r["target_id"]:r for r in labels}
    roster=read(src/"selections.json")
    raw=read(src/"pools.json")
    candidates={r["id"]:r for o in raw for r in o["rows"]}
    assert len({x["composition"] for x in labels})==len(labels)
    n=len(labels); n_test=n*3
    groups=defaultdict(list)
    for r in roster:groups[r["K"],r["method"]].append(r)
    summary=[dict(K=k,method=m,**row_summary(rs)) for (k,m),rs in sorted(groups.items())]
    eff=[]
    slices=[]
    byseed=[]
    for k in (4,6,8):
        g={m:groups[k,m] for m in ("D1","D2","D3","D4")}
        pairs={m:cohort(v) for m,v in g.items()}
        assert all({x[0] for x in m}==set(info) for m in pairs.values())
        assert len(pairs["D1"])==n_test==len(pairs["D4"])
        base={m:{y:agg(a,y) for y in FEATURES} for m,a in g.items()}
        props=[]
        for label in C:
            x,y=label.split("-")
            for f in FEATURES:
                r=dict(K=k,contrast=label,metric=f,**effect(base[y][f],base[x][f]))
                if f in QUALITY:r.update(actual_match(pairs,x,y,f,candidates))
                if f=="geometry":props.append(r)
                eff.append(r)
        assert len(props)==4;holm(props)
        for seed in (11101,11102,11103):
            for m in ("D1","D2","D3","D4"):
                byseed.append(dict(K=k,seed=seed,method=m,**row_summary([r for r in g[m] if r["seed"]==seed])))
        if k==8:
            for attr,v in [
                ("formation_energy",{j:("<=-1.5" if q["target"]<=-1.5 else "<=-.75" if q["target"]<=-.75 else ">-.75") for j,q in info.items()}),
                ("bandgap_ref",{j:("<=.1" if q["reference_gap"]<=.1 else "<=1.5" if q["reference_gap"]<=1.5 else ">1.5") for j,q in info.items()}),
                ("crystal_system",{j:q["system"] for j,q in info.items()}),
                ("element_count",{j:str(len(set(q["atom_symbols"]))) for j,q in info.items()})]:
                for level in sorted(set(v.values())):
                    stratum={j for j,a in v.items() if a==level}
                    for label in ("D3-D2","D4-D2"):
                        a,b=label.split("-")
                        for f in ("geometry",*QUALITY):
                            slices.append(dict(attribute=attr,value=level,contrast=label,metric=f,**effect(
                                {j:val for j,val in base[b][f].items() if j in stratum},
                                {j:val for j,val in base[a][f].items() if j in stratum})))
    emit(src/"arm_summary.csv",summary);emit(src/"paired_effects.csv",eff)
    emit(src/"per_seed.csv",byseed);emit(src/"stratified_effects.csv",slices)
    # Pilot temperature and nucleus probe restrict to the same target-and-RNG block as defaults.
    alt=read(D/"pilot/sensitivity.json")
    ap={k:[x for x in alt if x["policy"]==k] for k in ("nucleus","temperature","default")}
    sens=[]
    for arm in ("nucleus","temperature"):
        for f in FEATURES:
            sens.append(dict(policy=arm,metric=f,**effect(agg(ap["default"],f),agg(ap[arm],f))))
    emit(D/"pilot/knob_effects.csv",sens)
    # All selected row costs charge the complete candidate pool, not just the selector's CPU.
    lease=read(M/"test_lease.json")
    gen=read(src/"generation_receipt.json")["timings"]
    cpu=src/"evaluation/work"
    geom=read(cpu/"geometry_receipt.json")
    metrics=read(src/"metric_receipt.json")
    prop=[read(cpu/i/"receipt.json") for i in ("p0","alignn")]
    selection={(r["method"],r["K"]):r["seconds"] for r in read(src/"selection_timing.json")}
    stages_cpu=geom["seconds"]+max(q["wall_s"] for q in prop)+metrics["seconds"]
    # All stages directly measured together; arm/k share is explicitly accounted by row fraction.
    poolgen=sum(r["wall_s"] for r in gen if r["mode"]=="default")
    g0=sum(r["wall_s"] for r in gen if r["mode"]=="greedy")
    prefill=g0+poolgen
    freqs={(o["target_id"],o["seed"]):max(r["completion_s"] for r in o["rows"]) for o in raw if o["policy"]=="default"}
    costs=[]
    r0=next(r for r in summary if r["method"]=="D0")
    for rec in summary:
        m,k=rec["method"],rec["K"]
        nrows=n if m=="D0" else n_test*k
        if m=="D0":
            gh=(g0/prefill)*lease["seconds"]; generation=g0
            latency=[r["completion_s"] for o in raw if o["policy"]=="greedy" for r in o["rows"]]
        else:
            gh=(poolgen/prefill)*lease["seconds"]*k/8
            generation=poolgen*k/8
            latency=list(freqs.values()) if k==8 else [max(x["completion_s"] for x in o["rows"][:k]) for o in raw if o["policy"]=="default"]
        cpu_s=stages_cpu*nrows/read(src/"generation_receipt.json")["requests"]
        serial=generation+cpu_s+selection.get((m,k),0.)
        uniq=rec["e3_count_across_blocks"]
        val=rec["valid_slots"]
        costs.append(dict(K=k,method=m,requests=nrows,output_slots=rec["requested_slots"],
            generation_s=generation,allocated_gpu_h=gh/3600,allocated_cpu_wall_s=cpu_s,selection_s=selection.get((m,k),0.),
            estimated_serial_wall_s=serial,valid_cif_per_min=val/serial*60,unique_cif_per_min=uniq/serial*60,
            gpu_s_per_valid=gh/val if val else None,gpu_s_per_unique=gh/uniq if uniq else None,
            p50_target_candidate_s=float(np.median(latency)),p95_target_candidate_s=float(np.quantile(latency,.95)),
            measured_generation=(m=="D0" or k==8),
            latency_contract="observed target last arrival among first K, common full execution queue"))
    for a in costs:
        g=next(q for q in summary if q["K"]==a["K"] and q["method"]==a["method"])
        a["geometry"]=g["geometry"];a["joint"]=g["joint"];a["valid"]=g["valid"]
        a["eform"]=g["eform_hit"];a["gap"]=g["gap_hit"]
    def dominates(a,b):
        x=[a["geometry"]>=b["geometry"],a["joint"]>=b["joint"],a["gpu_s_per_unique"]<=b["gpu_s_per_unique"]]
        strict=a["geometry"]>b["geometry"] or a["joint"]>b["joint"] or a["gpu_s_per_unique"]<b["gpu_s_per_unique"]
        return all(x) and strict
    for a in costs:
        a["dominated_by"]=[f"{b['method']}/K{b['K']}" for b in costs if a is not b and dominates(b,a)]
        a["pareto"]=not a["dominated_by"]
        a["equal_k_pareto"]=not any(dominates(b,a) for b in costs if b["K"]==a["K"] and b is not a)
    emit(src/"cost_pareto.csv",costs)
    save(src/"report_matrix.json",dict(test_targets=n,blocks=n_test,arms=summary,effects=eff,sensitivity=sens,cost=costs,
                                      computation_wall=time.monotonic()-began))
if __name__=="__main__":main()
