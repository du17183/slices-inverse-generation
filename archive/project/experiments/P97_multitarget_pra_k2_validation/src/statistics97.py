"""Analyze all four targets, with paired sample groups and separate training-seed uncertainty."""
from collections import Counter,defaultdict
from functools import lru_cache
from itertools import combinations
import math

import numpy as np
from scipy.stats import spearmanr, t as student_t, wasserstein_distance
from common97 import *

display=lambda x:"PRA-MLE" if x=="PRA" else x
METRICS={"alignn_joint":"ALIGNN_joint","p0_joint":"P0_joint","reasonable":"ALIGNN_reasonable",
         "unique":"ALIGNN_unique","novel":"ALIGNN_novel","both_class_joint":"BOTH_joint"}
COMPARISONS=(("PRA-K2","K2"),("PRA-K2","PRA"),("PRA-K2","MLE"),("PRA","MLE"),("K2","MLE"),("K2","PRA"))


def get_point(r,key):
    e,p=METRICS[key].split("_",1)
    return r["measures"][e]["points"][p]


def ci(x):
    a=np.asarray(x,dtype=float)
    mu=float(a.mean())
    s=float(a.std(ddof=1))
    w=float(student_t.ppf(.975,len(a)-1))*s/math.sqrt(len(a))
    return dict(mean=mu,sd=s,CI=[mu-w,mu+w])


@lru_cache(maxsize=80)
def draws(seed,arm,ti,field):
    key=cell_id(seed,arm,ti)
    with np.load(T/"analysis"/(key+"_bootstrap.npz"),allow_pickle=False) as pack:
        return np.asarray(pack[METRICS[field]],dtype=float)


def contrast(data):
    out=[]
    for left,right in COMPARISONS:
        for field in METRICS:
            for target in list(range(4))+["macro"]:
                ti=list(range(4)) if target=="macro" else [target]
                own=[float(np.mean([get_point(data[s,left,j],field) for j in ti])) for s in SEEDS]
                ref=[float(np.mean([get_point(data[s,right,j],field) for j in ti])) for s in SEEDS]
                d=np.asarray(own)-np.asarray(ref)
                b=np.asarray([np.mean([draws(s,left,j,field)-draws(s,right,j,field) for j in ti],axis=0) for s in SEEDS])
                assert b.shape==(3,4000)
                adjusted=b-b.mean(1)[:,None]+d[:,None]
                a=adjusted.mean(0)
                rng=np.random.default_rng(uid("training-seed-bootstrap"))
                pairs=rng.integers(0,3,size=(4000,3))
                hi=adjusted[pairs,np.arange(4000)[:,None]].mean(1)
                stat=ci(d)
                out.append(dict(contrast=f"{display(left)}−{display(right)}",metric=field,
                                target="macro" if target=="macro" else TARGETS[target],seed_deltas=d.tolist(),
                                **stat,relative_pct=100*stat["mean"]/float(np.mean(ref)) if np.mean(ref)>0 else None,
                                seed_positive=int(np.sum(d>0)),seed_negative=int(np.sum(d<0)),
                                paired_request95=np.quantile(a,[.025,.975]).tolist(),
                                hierarchical95=np.quantile(hi,[.025,.975]).tolist(),
                                per_seed_paired_request95=np.quantile(adjusted,[.025,.975],axis=1).T.tolist(),bootstrap_reps=4000))
    return out


def response(y):
    x=np.asarray(TARGETS)
    v=np.asarray(y)
    coeff=np.polyfit(x,v,1)
    estimate=x*coeff[0]+coeff[1]
    total=float(np.sum((v-v.mean())**2))
    r=1-float(np.sum((v-estimate)**2))/total if total else None
    corr=float(spearmanr(x,v).statistic) if total else None
    return dict(slope=float(coeff[0]),intercept=float(coeff[1]),R2=r,Spearman=corr)


def profile(data,tapes):
    rows=[]
    pairs=[]
    for s in SEEDS:
        for a in ARMS:
            for p in ("ALIGNN","P0"):
                values=[]
                for j in range(4):
                    m=data[s,a,j]["measures"][p]
                    values.append(np.asarray([r[p] for r in tapes[s,a,j] if r["reasonable"] and r[p] is not None]))
                    assert len(values[-1])==m["n_measured"]
                if any(v.size==0 for v in values):
                    results=dict(slope=None,intercept=None,R2=None,Spearman=None)
                else:
                    results=response([float(v.mean()) for v in values])
                cut=np.r_[-np.inf,np.linspace(-6,2,33),np.inf]
                for i,j in combinations(range(4),2):
                    u,v=values[i],values[j]
                    if not len(u) or not len(v):
                        continue
                    h=np.histogram(u,bins=cut)[0]/len(u)
                    g=np.histogram(v,bins=cut)[0]/len(v)
                    pairs.append(dict(seed=s,arm=display(a),proxy=p,target_a=TARGETS[i],target_b=TARGETS[j],
                         overlap=float(np.minimum(h,g).sum()),wasserstein=float(wasserstein_distance(u,v)),n_a=len(u),n_b=len(v)))
                mean=lambda xs:float(np.mean(xs)) if all(x is not None for x in xs) else None
                rows.append(dict(seed=s,arm=display(a),proxy=p,**results,
                        sample_sizes=[len(v) for v in values],target_means=[float(v.mean()) if v.size else None for v in values],
                        target_medians=[float(np.median(v)) if v.size else None for v in values],
                        target_mae=[data[s,a,j]["measures"][p].get("mae") for j in range(4)],
                        macro_MAE=mean([data[s,a,j]["measures"][p].get("mae") for j in range(4)]),
                        macro_hit_measured=mean([100*data[s,a,j]["measures"][p]["n_hits"]/len(v) if v.size else None for j,v in enumerate(values)]),
                        macro_joint=mean([data[s,a,j]["measures"][p]["points"]["joint"] for j in range(4)])))
    return rows,pairs


def refs(text):
    if not text:
        return []
    from pymatgen.core import Element
    symbols={str(e) for e in Element}
    words=text.split()
    st=next((i for i,w in enumerate(words) if w in symbols),None)
    end=next((i for i,w in enumerate(words) if w.isascii() and w.isdecimal()),None)
    if st is None or end is None or st>=end:
        return []
    out=[]
    for i in range(end,len(words)-2,3):
        if not words[i].isdecimal() or not words[i+1].isdecimal():
            return []
        for j in range(2):
            k=int(words[i+j])
            if not 0<=k<end-st:
                return []
            out.append(i+j-st-k)
    return out


def per_cell(data,tapes):
    cells=[]
    proxy=[]
    for (s,a,j),r in data.items():
        c=r["counts"]
        g=r["generation_blocks"]
        w=[t["held_segment_s"]/BATCH for t in g]
        depth=[dist for q in tapes[s,a,j] if q["reasonable"] for dist in refs(q["raw"])]
        total_h=sum(q["BOTH_hit"] is True for q in tapes[s,a,j])
        m=r["measures"]
        cells.append(dict(seed=s,arm=display(a),case=r["case"],target=TARGETS[j],requests=N,
             ALIGNN_joint=m["ALIGNN"]["points"]["joint"],P0_joint=m["P0"]["points"]["joint"],both_raw_hit_pct=100*total_h/N,
             reasonable_pct=m["ALIGNN"]["points"]["reasonable"],reasonable_unique_pct=m["ALIGNN"]["points"]["unique"],
             common_novel_pct=m["ALIGNN"]["points"]["novel"],expanded_union_novel_pct=m["ALIGNN"]["expanded_novel"],
             native_pass=c["native"],native_unknown=c["native_unknown"],family=c["nonCIF_params"],
             E2=c["E2"],E3=c["E3"],structure_duplicate_pct=100*(c["reasonable"]-c["E3"])/c["reasonable"] if c["reasonable"] else None,
             E2_unresolved=c["e2_unknown"],nodes=c["nodes"],composition_count=c["unique_compositions"],geometry_diversity=c["geometry_diversity"],
             long_reference_count=sum(d>96 for d in depth),edge_endpoint_count=len(depth),
             long_reference_fraction=sum(d>96 for d in depth)/len(depth) if depth else None,reference_distance_p95=float(np.quantile(depth,.95)) if depth else None,
             CIF_written=sum(bool(q["cif_sha256"]) for q in tapes[s,a,j]),status=c["status"],
             mean_amortized_gen_s=float(np.mean(w)),p95_amortized_gen_s=float(np.quantile(w,.95)),
             CUDA_s=sum(t["gpu_event_s"] for t in g),loop_wall_s=sum(t["held_segment_s"] for t in g),
             max_KV_bytes=max(t["kv_bytes"] for t in g),max_pointer_cache_bytes=max(t["additional_cache_bytes"] for t in g),
             gpu_peak_allocated_bytes=r["peak_gpu_bytes"],p96_reconstruction_worker_s=c["reconstruction_s"],
             ALIGNN_prediction_worker_s=c["proxy_s"]["ALIGNN"],P0_prediction_worker_s=c["proxy_s"]["P0"],
             matcher_wall_s=r["struct_match_wall_s"],card=r["leased_card"]))
        for p in ("ALIGNN","P0","BOTH"):
            d=m[p]
            proxy.append(dict(seed=s,arm=display(a),target=TARGETS[j],proxy=p,n=N,reasonable=c["reasonable"],
                reasonable_unique=c["E3"],n_measured=d["n_measured"],n_unsupported=d["n_unsupported"],
                conditional_hit_reasonable=d["hit_given_reasonable"],conditional_hit_unique=d["hit_given_unique"],
                conditional_hit_novel=d["hit_given_novel"],n_novel=d["n_novel_classes"],
                n_novel_hit=d["n_novel_hit"],n_hits=d["n_hits"],joint_pct=d["points"]["joint"],raw_prediction_mean=d.get("mean"),
                raw_prediction_median=d.get("median"),p10=d.get("p10"),p90=d.get("p90"),mae=d.get("mae"),bias=(d["mean"]-TARGETS[j]) if "mean" in d else None,
                paired_proxy_n=r["disagreement"]["n"],paired_hit_pattern=r["disagreement"]["hit_pattern"],
                paired_mean_abs_difference=r["disagreement"]["mean_abs_difference"]))
    return cells,proxy


def aggregate(cells):
    table=[]
    for arm in map(display,ARMS):
        for target in TARGETS:
            here=[v for v in cells if (v["arm"],v["target"])==(arm,target)]
            assert len(here)==3
            cols=("ALIGNN_joint","P0_joint","both_raw_hit_pct","reasonable_pct","reasonable_unique_pct","common_novel_pct",
                  "expanded_union_novel_pct","E2","E3","CIF_written","native_pass","native_unknown","family","composition_count",
                  "geometry_diversity","long_reference_fraction","structure_duplicate_pct")
            out=dict(arm=arm,target=target,requests=3*N)
            for q in cols:
                values=[r[q] for r in here]
                if any(v is None for v in values):
                    out[q]=None
                else:
                    summary=ci(values)
                    out[q]=summary["mean"]
                    out[q+"_seed_sd"]=summary["sd"]
                    out[q+"_seed_CI95"]=summary["CI"]
            table.append(out)
    return table


def main():
    verify(M/"formal_requests.sha256")
    data={}
    tapes={}
    for seed in SEEDS:
        for a in ARMS:
            for i in range(4):
                key=cell_id(seed,a,i)
                d=read(T/"analysis"/(key+".json"))
                t=read(T/"analysis"/(key+"_requests.json"))
                assert len(t)==d["counts"]["n"]==N
                data[seed,a,i]=d
                tapes[seed,a,i]=t
    per,proxy=per_cell(data,tapes)
    agg=aggregate(per)
    effects=contrast(data)
    res,pairs=profile(data,tapes)
    seed=[]
    for s in SEEDS:
        for a in ARMS:
            match=[r for r in per if r["seed"]==s and r["arm"]==display(a)]
            d=dict(seed=s,arm=display(a),requests=4*N)
            for key in ("ALIGNN_joint","P0_joint","reasonable_pct","reasonable_unique_pct","common_novel_pct","expanded_union_novel_pct"):
                arr=[r[key] for r in match]
                d[key+"_targets"]=arr
                d[key+"_macro"]=float(np.mean(arr))
                d[key+"_target_sd"]=float(np.std(arr,ddof=1))
            seed.append(d)
    emit(R/"P97_per_target_results.csv",agg)
    emit(R/"P97_per_seed_results.csv",seed)
    emit(R/"P97_condition_response.csv",res)
    emit(R/"P97_structure_results.csv",per)
    emit(R/"P97_proxy_results.csv",proxy)
    emit(R/"P97_pairwise_target_overlap.csv",pairs)
    emit(R/"P97_paired_contrasts.csv",effects)
    emit(R/"P97_experiment_summary.csv",per)
    emit(T/"P97_request_index.csv",(dict(r,seed=s,arm=display(a),target=TARGETS[i]) for (s,a,i),t in tapes.items() for r in t))
    names=Counter(r["status"] for t in tapes.values() for r in t)
    assert sum(names.values())==9600
    dump(M/"analysis_summary.json",dict(count=9600,status_counts=names,main=next(e for e in effects if e["contrast"]=="PRA-K2−K2" and e["metric"]=="alignn_joint" and e["target"]=="macro"),
          by_seed=seed,by_target=agg,responses=res,contrasts=effects))
    print("P97 statistics complete",names,flush=True)


if __name__=="__main__":
    main()
