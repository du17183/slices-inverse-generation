"""Paired request-group inference and separate between-training-seed summaries."""
import csv
from collections import Counter, defaultdict

import numpy as np
from scipy.stats import t

from common52 import DATA, DESIGN, PLAN, REPORT, RUNS, derived, dump, load
import stats46

stats46.PLAN={**stats46.PLAN, **PLAN, **DESIGN, "gen_count":500}

def equal_seed(values,within=None):
    x=np.asarray(values,dtype=float)
    assert len(x)==3
    mean=float(x.mean())
    half=float(t.ppf(.975,2)*x.std(ddof=1)/np.sqrt(3))
    bounds=[mean-half,mean+half]
    if within is None:
        return dict(delta=mean,seed_values=x.tolist(),ci=bounds,t_ci=bounds,nested_ci=None)
    rng=np.random.default_rng(DESIGN["bootstrap_seed"]+22)
    w=rng.integers(3,size=(DESIGN["bootstrap"],3))
    k=rng.integers(DESIGN["bootstrap"],size=w.shape)
    nested=stats46.quantile(np.stack(within)[w,k].mean(1))
    return dict(delta=mean,seed_values=x.tolist(),ci=[min(nested[0],bounds[0]),max(nested[1],bounds[1])],
                t_ci=bounds,nested_ci=nested)

def ranking_results():
    fields=("nll","top1","recall5","strict_pair_accuracy","spearman")
    out={}; curve={}; delta={}
    for seed in DESIGN["seeds"]:
        for arm in ("T0","T1"):
            loc=RUNS/"train"/str(seed)/arm
            p=loc/"receipt.json"
            if not p.exists(): continue
            run=load(p)
            updates=[__import__("json").loads(x) for x in (loc/"updates.jsonl").read_text().splitlines()]
            assert len(updates)==PLAN["updates"]
            gradient=np.asarray([r["grad_norm"] for r in updates])
            trend=[]
            for part in np.array_split(np.arange(len(updates)),4):
                trend.append({k:{"mean":float(np.mean([updates[i][k] for i in part])),
                                  "sd":float(np.std([updates[i][k] for i in part],ddof=1))}
                              for k in ("ntp","top","grad_norm")})
            curve[f"{seed}-{arm}"]={"counts":run["counts"],"wall_s":run["wall_s"],"initial":run["initial"],
                 "peak_allocated_bytes":run["peak_allocated_bytes"],"peak_reserved_bytes":run["peak_reserved_bytes"],
                 "target_cpu_construct_s":run["target_cpu_construct_s"],"curve":run["curve"],
                 "gradient_p50_p95_max":list(np.quantile(gradient,[.5,.95,1])),
                 "gradient_nonfinite":int((~np.isfinite(gradient)).sum()),"training_quarters":trend}
            p=loc/f"step_{DESIGN['selection_update']}"/"validation.json"
            out[seed,arm]=load(p)
        if (seed,"T1") not in out or (seed,"T0") not in out: continue
        a,b=(out[seed,k] for k in ("T1","T0"))
        assert [r["group"] for r in a["per_group"]]==[r["group"] for r in b["per_group"]]
        gg=len(a["per_group"])
        rng=np.random.default_rng(derived("validation",seed))
        w=rng.multinomial(gg,np.full(gg,1/gg),size=DESIGN["bootstrap"])
        alpha=.025
        m={}
        for role in a["metrics"]:
            x,y=(np.asarray([r["metrics"][role] for r in d["per_group"]]) for d in (a,b))
            role_res={}
            for key,(column,den) in zip(fields,((1,0),(2,0),(3,4),(5,6),(7,8)),strict=True):
                newest=a["metrics"][role][key]; prior=b["metrics"][role][key]
                if newest is None or prior is None:
                    continue
                with np.errstate(divide="ignore",invalid="ignore"):
                    delta_data=(w@x[:,column])/(w@x[:,den])-(w@y[:,column])/(w@y[:,den])
                if key=="strict_pair_accuracy":
                    delta_data*=.5
                role_res[key]=dict(delta=newest-prior,ci=stats46.quantile(delta_data))
            m[role]=role_res
        delta[str(seed)]=m
    combined={}
    if len(delta)==3:
        for role in delta["42"]:
            combined[role]={k:equal_seed([delta[str(s)][role][k]["delta"] for s in DESIGN["seeds"]])
                            for k in delta["42"][role] if all(k in delta[str(s)][role] for s in DESIGN["seeds"])}
    dump(DATA/"ranking_analysis.json",dict(seeds=delta,aggregate=combined,training=curve))

def generation_results():
    cells={}; boots={}; paired={}; summary=[]
    compositions=[]
    controls=load(DATA/"frozen_inputs.json")["controls"]
    for seed in DESIGN["seeds"]:
        groups=sorted({r["crystal_group"] for r in load(DATA/f"requests_{seed}.json")})
        w=np.random.default_rng(derived("request-bootstrap",seed)).multinomial(len(groups),np.ones(len(groups))/len(groups),
                                                                            size=DESIGN["bootstrap"])
        rr={}
        for arm in DESIGN["arms"]:
            for decode in ("C0","C2"):
                loc=RUNS/"generation"/str(seed)/arm/decode
                if not (loc/"outcomes.json").exists():
                    continue
                row,b=stats46.outcomes(loc,seed,arm,decode,groups,w)
                requests=load(loc/"outcomes.json")
                rr[arm,decode]=requests
                sel=[r for r in requests if r["eligible"]]
                dur=load(loc/"decode_timing.json")
                row.update(tokens_per_gpu_s=sum(k["calculated_row_tokens"] for k in dur["blocks"])/dur["seconds"],
                           requested_training_seed=seed,training_match_all=sum(r["training_match"] for r in requests),
                           checkpoint_training_seed=controls[str(seed)].get(arm,{}).get("train_seed",seed),
                           training_match_reasonable=sum(r["training_match"] for r in sel),
                           eligible_proxy_mae=row["rate_proxy_mae"],
                           probability_seed_fixed=True)
                matches=np.array([[sum(r["training_match"] and r["eligible"] for r in requests if r["crystal_group"]==g)
                                   for g in groups]])
                b["training_match"]=(float(matches.sum()/500),w@matches[0]/500)
                cells[seed,arm,decode],boots[seed,arm,decode]=row,b
                fin=load(loc/"cpu_complete.json")
                job=next((j for j in gpu_ledger() if j["job"] in (f"sample_{seed}_{arm}",f"controls_{seed}_{arm}")),None)
                row["latency_from_gpu_arm_launch_s"]=fin["unix_end"]-job["started_unix"] if job else None
                pp=Counter(r.get("composition","unknown") for r in sel)
                compositions.extend(dict(seed=seed,arm=arm,decode=decode,composition=k,count=v) for k,v in sorted(pp.items()))
                summary.append(row)
        for d in ("C0","C2"):
            for other in ("T0","Frozen","MLE","K2","W3"):
                a=(seed,"T1",d)
                b=(seed,other,d)
                if a not in cells or b not in cells:
                    continue
                x,y=(rr[arm,d] for arm in ("T1",other))
                assert [r["request_id"] for r in x]==[r["request_id"] for r in y]
                main=defaultdict(list)
                for r,q in zip(x,y,strict=True):
                    if r["eligible"] and q["eligible"] and r["eform_proxy"] is not None and q["eform_proxy"] is not None:
                        main[r["crystal_group"]].append(abs(r["eform_proxy"]-PLAN["target"])-abs(q["eform_proxy"]-PLAN["target"]))
                n=np.array([len(main[g]) for g in groups],dtype=int)
                values=np.array([sum(main[g]) for g in groups])
                with np.errstate(divide="ignore",invalid="ignore"):
                    draws=(w@values)/(w@n)
                paired[seed,other,d]=dict(n=int(n.sum()),group_count=int((n>0).sum()),delta=float(values.sum()/n.sum()) if n.sum() else None,
                                       ci=stats46.quantile(draws))
    cmp={}; combined={}
    keys=("unique","novel","geometry","angular","proxy_mae","proxy_hit_all","reasonable","syntax","parsed","reconstruction","training_match")
    for other in ("T0","Frozen","MLE","K2","W3"):
        for d in ("C0","C2"):
            within=defaultdict(list)
            pool=defaultdict(list)
            name=f"T1-{other}:{d}"
            for s in DESIGN["seeds"]:
                if (s,"T1",d) not in boots or (s,other,d) not in boots:
                    continue
                a,b=(boots[s,k,d] for k in ("T1",other))
                mapping={}
                for k in keys:
                    obj,draws=stats46.effect(a[k],b[k],k)
                    mapping[k]=obj
                    if obj["delta"] is not None and obj["ci"] is not None:
                        pool[k].append(obj["delta"])
                        within[k].append(draws)
                mapping["geometry_ratio"]=float(a["geometry"][0]/b["geometry"][0])
                mapping["common_property"]=paired[s,other,d]
                cmp[f"{s}:{name}"]=mapping
            combined[name]={k:equal_seed(values,within[k]) for k,values in pool.items() if len(values)==3}
    dump(DATA/"generation_analysis.json",dict(cells=summary,comparison_by_seed=cmp,aggregate=combined,
        expected_cells=36,actual_cells=len(summary),compositions=compositions))
    if summary:
        with (REPORT/"P52_experiment_summary.csv").open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(summary[0]))
            w.writeheader()
            w.writerows(summary)

def gpu_ledger():
    import json
    p=DATA/"gpu_ledger.jsonl"
    if not p.exists(): return []
    return [json.loads(l) for l in p.read_text().splitlines()]

if __name__=="__main__":
    ranking_results()
    generation_results()
