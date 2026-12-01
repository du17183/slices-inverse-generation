"""Complete paired factorial estimates and prespecified contrast families."""
from itertools import product
from math import sqrt
import sys

import numpy as np
from scipy.stats import t

from core113 import *
from select113 import G
from select111 import QUALITY

CORE=(*QUALITY,"geometry","unique_ratio")
FINAL=(*CORE,"parsed","native","relax","eform_mae","gap_mae","nearest","median_pairwise",
       "angle_geometry","unique_conditional_geometry","geometry_clusters","max_cluster_share","e3_coverage")
POOL=(*FINAL,"eligible_n","pool_mean_P0_MAE")
CODES=tuple(G)
BITS=np.asarray([[int(x) for x in c[1:]] for c in CODES])
SIGNS=2*BITS-1


def coeff(**kw):
    vector=np.array([kw.get(c,0) for c in CODES], dtype=float)
    assert np.isclose(vector.sum(),0)
    return vector


def contrasts():
    result={}
    for ls, name in [((0,),"PRA"),((1,),"K2"),((2,),"D4"),((0,1),"PRA×K2"),
                     ((0,2),"PRA×D4"),((1,2),"K2×D4"),((0,1,2),"PRA×K2×D4")]:
        result[name]=np.prod(SIGNS[:,ls],axis=1)/2**(3-len(ls))
    comparisons=(("G001","G000"),("G011","G010"),("G101","G100"),("G111","G110"),
                 ("G111","G101"),("G111","G011"),("G110","G000"),("G101","G011"))
    for a,b in comparisons:
        result[f"{a}-{b}"]=coeff(**{a:1,b:-1})
    result["PRA×K2 at D2"]=coeff(G110=1,G100=-1,G010=-1,G000=1)
    result["PRA×K2 at D4"]=coeff(G111=1,G101=-1,G011=-1,G001=1)
    return result


def asfinite(value):
    return None if not np.isfinite(value) else float(value)


def intervals(data, weight, weights):
    # data[seed,target,cell]; preserve the complete cell set and average available seeds per target.
    used=np.where(weight!=0)[0]
    x=data[:,:,used]
    ok=np.isfinite(x).all(axis=2)
    first=np.sum(np.nan_to_num(x)*np.minimum(weight[used],0)*-1,axis=2)
    second=np.sum(np.nan_to_num(x)*np.maximum(weight[used],0),axis=2)
    n=ok.sum(0)
    good=n>0
    if not np.any(good):
        return dict(n_targets=0)
    delta=second-first
    v=np.zeros(len(n)); v[good]=np.sum(delta*ok,axis=0)[good]/n[good]
    prev=np.zeros(len(n)); prev[good]=np.sum(first*ok,axis=0)[good]/n[good]
    baseline=prev[good].mean()
    draw_n=EMAIL_REDACTED(float)
    boot=np.divide(weights@v,draw_n,out=np.full(len(weights),np.nan),where=draw_n>0)
    ci=np.nanquantile(boot,[.025,.975]); improved=v[good].mean()
    bb=np.divide(weights@prev,draw_n,out=np.full(len(weights),np.nan),where=draw_n>0)
    rel=np.divide(boot,bb,out=np.full(len(weights),np.nan),where=bb>0)
    by=[asfinite(np.mean(values[mask])) if mask.any() else None for values,mask in zip(delta,ok,strict=True)]
    ci_seed=None
    if len(by)>1 and all(z is not None for z in by):
        half=t.ppf(.975,len(by)-1)*np.std(by,ddof=1)/sqrt(len(by))
        ci_seed=[float(np.mean(by)-half), float(np.mean(by)+half)]
    return dict(n_targets=int(good.sum()),n_target_seed=int(ok.sum()),effect=float(improved),baseline=float(baseline),ci95=ci.tolist(),
                relative=float(improved/baseline) if baseline>0 else None,
                relative_ci95=np.nanquantile(rel,[.025,.975]).tolist() if np.isfinite(rel).any() else None,
                by_seed=by,seed_ci95=ci_seed,
                simultaneous4_lcb=float(np.nanquantile(boot,.05/4)),
                simultaneous8_lcb=float(np.nanquantile(boot,.05/8)))


def summaries(root,pools,data,raw,gen,stage):
    groups=[]
    c=read(root/"selection_timing.json")
    total_sampling=sum(sum(x["sampling_seconds"] for x in a["chunks"]) for a in gen["timings"])
    lease=read(M/("test_completed_lease.json" if stage=="test" else "pilot_lease.json"))
    endpoint=read(root/"evaluation/work/geometry_receipt.json")
    cpu_times={k:read(root/f"evaluation/work/{k}/receipt.json")["wall_s"] for k in ("p0","alignn")}
    cpu_times["p96"]=endpoint["seconds"]
    cpu_times["metrics"]=read(root/"metric_receipt.json")["seconds"]
    cpu_time=sum(cpu_times[k] for k in ("p96","metrics"))+max(cpu_times[k] for k in ("p0","alignn"))
    for code,(arm,select) in G.items():
        ds=[r for r in data if r["group"]==code]
        gs=[a for a in gen["timings"] if a["model"]["method"]==arm]
        rr=[r for r in raw if r["policy"]==arm]
        wall=sum(sum(x["sampling_seconds"] for x in a["chunks"]) for a in gs)
        wall_full=sum(a["wall_s"] for a in gs)
        unique=sum(r["e3_unique"] for r in ds)
        valid=sum(r["valid"]*r["R"] for r in ds)
        n=len(ds)*3
        # Throughput charges full K to each selectable system; no double counting in the project ledger.
        gpu_h=wall/3600
        allocated_lease=lease["gpu_h"]*wall/total_sampling
        # SLI2Cry/property/geometry run shared across matched systems; use an explicit amortized pipeline proxy.
        allocated_cpu_s=cpu_time*len(rr)/len(raw)
        allocated_gpu_s=allocated_lease*3600
        groups.append(dict(group=code,model=arm,method=select,n_targets=len({x["target"] for x in ds}),
                           n_pools=len(ds),n_slots=n,candidates=len(rr),valid_n=round(valid),unique_n=unique,
                           sampled_tokens=sum(x["logical_tokens"]-len(x["prompt"]) for x in rr),
                           physical_decode_rows=sum(x["physical_rows"] for a in gs for x in a["chunks"]),
                           batch_iterations=sum(x["token_iterations"] for a in gs for x in a["chunks"]),
                           end_to_end_amortized_wall_s=allocated_gpu_s+allocated_cpu_s+c[code],
                           end_to_end_amortized_s_per_pool=(allocated_gpu_s+allocated_cpu_s+c[code])/len(ds),
                           gpu_service_wall_s=wall,gpu_generation_plus_probes_model_s=wall_full,
                           gpu_service_h=gpu_h,allocated_lease_gpu_h=allocated_lease,
                           conditional_mean_request_service_latency_s=float(np.mean([x["completion_s"] for x in rr])),
                           conditional_p95_request_service_latency_s=float(np.quantile([x["completion_s"] for x in rr],.95)),
                           selector_s=c[code],selector_s_per_pool=c[code]/len(ds),
                           max_peak_allocated_bytes=max(a["peak_allocated_bytes"] for a in gs if a["peak_allocated_bytes"] is not None),
                           max_peak_reserved_bytes=max(a["peak_reserved_bytes"] for a in gs if a["peak_reserved_bytes"] is not None),
                           reasonable_cif_per_gpu_min=valid*60/wall,unique_cif_per_gpu_h=unique/gpu_h,
                           unique_cif_per_allocated_lease_gpu_h=unique/allocated_lease,
                           valid_gpu_s_per_cif=wall/valid if valid else None,
                           unique_gpu_s_per_cif=wall/unique if unique else None,
                           reasonable_cif_per_amortized_pipeline_min=valid*60/(allocated_gpu_s+allocated_cpu_s+c[code]),
                           unique_cif_per_amortized_pipeline_min=unique*60/(allocated_gpu_s+allocated_cpu_s+c[code]),
                           **{field:mean([r[field] for r in ds]) for field in FINAL},
                           **{f"{f}_finite_slots":sum(x[f"{f}_n"] for x in ds) for f in ("eform","gap")},
                           **{f:mean([r[f] for r in ds]) for f in ("eligible_n","quality_fallback","maxmin","quality_anchor")}))
    by_seed=[]
    for code in G:
        for seed in sorted({x["seed"] for x in data}):
            rs=[x for x in data if x["group"]==code and x["seed"]==seed]
            by_seed.append(dict(group=code, seed=seed, n_pools=len(rs), slots=len(rs)*3,
                           **{metric:mean([r[metric] for r in rs]) for metric in FINAL}))
    emit(root/"eight_cell_by_training_seed.csv",by_seed)
    emit(root/"eight_cell_summary.csv",groups)
    save(root/"eight_cell_summary.json",groups)
    save(root/"cost_receipt.json",dict(lease=lease,cpu_stage_seconds=cpu_times,
               evaluator_parallel_critical_path_estimate_s=cpu_time,total_gpu_service_s=total_sampling,
               cpu_cost_attribution="Amortized equally per submitted raw request. End-to-end model latency measured as aggregate pipeline estimate."))
    return groups


def mean(rows):
    v=[r for r in rows if r is not None]
    return float(np.mean(v)) if v else None


def run(stage):
    root=D/stage
    data=read(root/"eight_group_selection.json")
    pools=read(root/"pools.json")
    raw=read(root/"generated.json")
    gen=read(root/"generation_receipt.json")
    group=summaries(root,pools,data,raw,gen,stage)
    roster=sorted({r["target"] for r in data})
    seeds=sorted({r["seed"] for r in data})
    by={(a["seed"],a["target"],a["group"]):a for a in data}
    assert len(by)==len(roster)*len(seeds)*8
    boots=np.random.default_rng(1132026).multinomial(len(roster),np.repeat(1/len(roster),len(roster)),size=20000).astype(float)
    v={metric:np.array([[[by[s,t,c][metric] for c in CODES] for t in roster] for s in seeds],dtype=float) for metric in FINAL}
    effects=[dict(contrast=c,metric=metric,**intervals(v[metric],vector,boots))
             for c,vector in contrasts().items() for metric in FINAL]
    save(root/"paired_effects.json",effects)
    emit(root/"paired_effects.csv",effects)
    emit(root/"factorial_contrast_coefficients.csv",[dict(contrast=c,**dict(zip(CODES,v.tolist()))) for c,v in contrasts().items()])
    table={}
    pool_measures=rows(root/"pool_by_target_seed.csv")
    bypool={(int(p["seed"]),p["target"],p["model"]):p for p in pool_measures}
    poolcom=[]
    for model in ARMS:
        rr=[p for p in pool_measures if p["model"]==model]
        table[model]=dict(pools=len(rr),requests=8*len(rr),eligibility_bins=Counter(int(p["eligible_n"]) for p in rr),
            actual_prediction_coverage={m:sum(int(p[m+"_n"]) for p in rr) for m in ("eform","gap")},
            **{m:mean([float(p[m]) for p in rr if p[m]!=""]) for m in POOL})
    for met in POOL:
        cs=[[[float(r[met]) if r[met]!="" else np.nan for r in [bypool[s,t,c] for c in ARMS]]
             for t in roster] for s in seeds]
        cs=np.array(cs,dtype=float)
        for a,b in [("PRA-K2","K2"),("PRA-K2","PRA"),("PRA-K2","MLE"),("PRA","MLE"),("K2","MLE")]:
            v0=np.asarray([(0 if c not in (a,b) else (1 if c==a else -1)) for c in ARMS])
            poolcom.append(dict(contrast=a+"-"+b,metric=met,**intervals(cs,v0,boots)))
    save(root/"pool_summary.json",table)
    emit(root/"pool_summary.csv",[dict(model=model,**vals) for model,vals in table.items()])
    emit(root/"pool_paired_effects.csv",poolcom)
    diagnostics=[]
    for p in sorted(root.glob("*_teacher.json")):
        seed,arm,_=p.stem.split("_")
        targets=read(p)
        for r in targets:
            y=np.asarray(r["reference_t1"])
            top=np.asarray(r["t1_top1"])
            ix=np.asarray(r["endpoint_positions"],dtype=np.int64)
            aux=r["t2_top1"]
            ptr=r["pointer_top1"]
            diagnostics.append(dict(model=arm,seed=int(seed),target=r["target_id"],
                   reference_endpoint_n=len(ix),main_endpoint_correct=int((top[ix]==y[ix]).sum()),
                   pure_pointer_correct=None if ptr is None else int(sum(str(int(val))==tokens[int(y[i])] for val,i in zip(ptr,ix))),
                   auxiliary_n=0 if aux is None else len(aux),auxiliary_correct=None if aux is None else int(
                            (np.asarray(aux)==y[1:]).sum())))
    emit(root/"teacher_diagnostics.csv",diagnostics)
    e={(r["contrast"],r["metric"]):r for r in effects}
    main=e["G111-G110","geometry"]
    unique=e["G111-G110","unique_ratio"]
    bounds={q:e["G111-G110",q]["simultaneous4_lcb"] for q in QUALITY}
    ni=all(a>=-.02 for a in bounds.values())
    unacceptable=any(e["G111-G110",q]["ci95"][1]<-.02 for q in QUALITY)
    geometry=main["relative"] is not None and main["relative"]>=.1 and main["ci95"][0]>0
    uq=unique["ci95"][0]>=0
    comparisons={}
    for other in ("G101","G011"):
        curve={f:e["G111-"+other,f] for f in CORE}
        geo=curve["geometry"];uni=curve["unique_ratio"]
        comparisons[other]=dict(practical_advantage=bool((geo["relative"] is not None and geo["relative"]>=.1 and geo["ci95"][0]>0) or
              (uni["effect"]>=.02 and uni["ci95"][0]>0)),quality8={q:curve[q]["simultaneous8_lcb"] for q in QUALITY},
              curves=curve)
    cells={a["group"]:a for a in group}
    # Test a simpler alternative directly. Both upper bounds must exclude a meaningful gain for G111.
    replaceable=[]
    for other,info in comparisons.items():
        curves=info["curves"]
        if (curves["geometry"]["relative_ci95"] is not None and curves["geometry"]["relative_ci95"][1]<.1 and
            curves["unique_ratio"]["ci95"][1]<.02 and
            all(curves[q]["ci95"][1]<.02 for q in QUALITY)):
            replaceable.append(other)
    train_cost={a:sum(r["complete_training_clock_s"] for r in historical(a)) for a in ARMS}
    costs={o:dict(extra_training_s=train_cost["PRA-K2"]-train_cost[cells[o]["model"]],
          extra_sampling_s=cells["G111"]["gpu_service_wall_s"]-cells[o]["gpu_service_wall_s"]) for o in ("G101","G011")}
    redundancy=any(costs[o]["extra_training_s"]>0 or costs[o]["extra_sampling_s"]>0 for o in replaceable)
    verdict=("STOP" if unacceptable or redundancy else "GO" if geometry and uq and ni else
             "CONDITIONAL GO" if geometry else "STOP")
    save(root/"decision.json",dict(verdict=verdict if stage=="test" else "PILOT ONLY",quality_noninferior=ni,quality_lcb=bounds,
          clear_quality_loss=unacceptable,geometry=geometry,unique_gate=uq,geometry_effect=main,unique_effect=unique,
          comparisons=comparisons,replaceable_by=replaceable,extra_cost_over_two_way=costs,
          three_way_geometry=e["PRA×K2×D4","geometry"],
          three_way_joint=e["PRA×K2×D4","joint"],
          status="PASS",targets=len(roster),seeds=seeds))
    print(stage,verdict,len(effects),flush=True)


def historical(model):
    return [read(P93/f"runs/{seed}/training/{model}/step_2000.json") for seed in SEEDS]


if __name__=="__main__":
    codes=read((P108/read(M/"experiment_lock.json")["config"]["files"]["vocabulary"]).resolve())
    tokens={int(v):k for k,v in codes.items()}
    run(sys.argv[1])
