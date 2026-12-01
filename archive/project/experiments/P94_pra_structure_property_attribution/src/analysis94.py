"""Summarize existing P92 and P93 data without forward calls or new structures."""
from collections import Counter, defaultdict
from io import BytesIO
import json
from math import sqrt
from pathlib import Path

import numpy as np
from scipy.stats import t

from integrity import ARMS, EXP, HOME, LABEL, PROXIES, SEEDS, SOURCES, P76, criteria, dump, index, read, save_input_index, tracked, write_csv

CMP=(("PRA","MLE"),("PRA-K2","K2"),("K2","MLE"),("PRA-K2","PRA"))
STAGES=("request_started","normal_readout","syntax","parse","native","full","reasonable","unique","novel")
FACTORS={
    "PRA":(-.5,-.5,.5,.5),"K2":(-.5,.5,-.5,.5),"PRA×K2":(1,-1,-1,1),
    "PRA−MLE":(-1,0,1,0),"PRA-K2−K2":(0,-1,0,1),"K2−MLE":(-1,1,0,0),"PRA-K2−PRA":(0,0,-1,1),
}
MEASURES={
    "reasonable":("ALIGNN","reasonable"),"unique":("ALIGNN","unique"),"novel":("ALIGNN","novel"),
    "ALIGNN_joint":("ALIGNN","joint"),"P0_joint":("P0","joint"),
}


def rate(n,d):
    return n/d if d else None


def fail_list(r):
    ret=[]
    for positive,k in ((r["has_eos"],"NO_EOS"),(not r["dead_prefix"],"C2_DEAD_PREFIX"),
                       (r["normal_readout"],"READOUT_NOT_OK")):
        if not positive:
            ret.append(k)
    if r["raw_native_observed"] and r["syntax"] and not r["parse"]:
        ret.append("PARSER_FAIL")
    if r["raw_native_observed"] and r["parse"] and not r["native"]:
        ret.append("NATIVE_GRAPH_REJECT")
    if r["raw_native_observed"] and r["native"] and not r["full"]:
        ret.append("CIF_RECONSTRUCTION_FAIL")
    if r["full"] and not r["reasonable"]:
        ret.append("GEOMETRY_UNREASONABLE")
    if not r["raw_native_observed"]:
        ret.append("WATCHDOG_STAGE_UNKNOWN")
    if r["reasonable"] and not r.get("unique"):
        ret.append("DUPLICATE_E3")
    if r.get("unique") and r["ref"]["common"] is not None:
        ret.append("REFERENCE_MATCH_E3")
    if r["reasonable"] and r["match_unknown"]:
        ret.append("MATCH_UNRESOLVED")
    for p in PROXIES:
        if r["reasonable"] and r[p] is None:
            ret.append(p+"_PREDICTION_MISSING")
        elif r["reasonable"] and not criteria(r,p):
            ret.append(p+"_ROW_PROXY_MISS")
        if r.get("novel") and not r.get(p+"_class_hit"):
            ret.append(p+("_NOVEL_CLASS_MISS" if r.get(p+"_class_has_prediction") else "_NOVEL_CLASS_UNSCORED"))
    return ret


def compact(c,r):
    keys=("edition","seed","arm","case","index","request","id","model_sha","rng","system","target","raw",
          "status","readout_status","has_eos","first_eos","dead_prefix","request_started","normal_readout","syntax",
          "parse","native","full","reasonable","nodes","cif_natoms","formula","cif","structure","raw_receipt","prediction_receipt",
          "assoc","e2_group","rep","ref_unknown","match_unknown","ALIGNN","P0","score_error","reconstruct_error",
          "reference_DFT_status","normalized_structure_sha","raw_native_observed")
    row={k:r.get(k) for k in keys}
    row.update(ref_common=r["ref"]["common"],unique=bool(r.get("unique")),novel=bool(r.get("novel")))
    for p in PROXIES:
        row[p+"_row_hit"]=criteria(r,p)
        row[p+"_class_has_prediction"]=r.get(p+"_class_has_prediction")
        row[p+"_class_hit"]=r.get(p+"_class_hit")
        row[p+"_joint"]=bool(r.get(p+"_joint"))
    return row


def failure_reason(r):
    if r["status"]!="RECONSTRUCTION_FAIL":
        return r["status"]
    error=r["reconstruct_error"] or ""
    if "not aligned" in error:
        return "ARRAY_SHAPE_NOT_ALIGNED"
    if "TypeError" in error:
        return "TYPE_ERROR"
    if "LinAlgError" in error:
        return "LINEAR_ALGEBRA_ERROR"
    return error.split("(",1)[0] or "ERROR_TEXT_ABSENT"


def recon_strata(rows):
    counts=defaultdict(lambda:Counter(total=0,full=0))
    for r in rows:
        if not r["native"]:
            continue
        dup=r["graph_duplicates"]
        length=r["tokens"]
        groups=(("graph_duplicates","0" if dup==0 else "1–4" if dup<5 else "≥5"),
                ("tokens","≤128" if length<=128 else "129–256" if length<=256 else "≥257"),
                ("nodes","≤4" if r["nodes"]<=4 else "5–8" if r["nodes"]<=8 else "≥9"))
        for k in groups:
            c=counts[k]
            c["total"]+=1
            c["full"]+=int(r["full"])
    return [dict(dimension=k,group=v,**q) for (k,v),q in sorted(counts.items())]


def pipeline(c):
    rows=c["rows"]
    k={stage:sum(bool(r.get(stage)) for r in rows) for stage in STAGES}
    assert all(prev>=v for prev,v in zip(k.values(),list(k.values())[1:]))
    funnel=[]
    previous=len(rows)
    for stage,n in k.items():
        funnel.append(dict(stage=stage,n=n,total=len(rows),previous=previous,pp=pct(n,len(rows)),conditional=pct(n,previous)))
        previous=n
    for p in PROXIES:
        hit=sum(r.get(p+"_joint",False) for r in rows)
        funnel.append(dict(stage=p+"_joint",n=hit,total=len(rows),previous=k["novel"],pp=pct(hit,len(rows)),conditional=pct(hit,k["novel"])))
    status=Counter(r["status"] for r in rows)
    flags=Counter(b for r in rows for b in fail_list(r))
    return dict(funnel=funnel,flags=flags,status=status,
        reconstruction_reasons=Counter(failure_reason(r) for r in rows if not r["full"]),
        reconstruction_strata=recon_strata(rows),
        elapsed_EOS_summary=dict(no_eos=flags["NO_EOS"],mean_eos=mean([r["first_eos"] for r in rows if r["has_eos"]]),
                                 sum_c2_rejected_top1=sum(r["rejected_top1"] for r in rows),sum_masked_steps=sum(r["masked_steps"] for r in rows),
                                 duplicate_edge_tokens=sum(r["graph_duplicates"] for r in rows)))


def pct(a,b):
    q=rate(a,b)
    return None if q is None else 100*q


def mean(a):
    return float(np.mean(a)) if len(a) else None


def sd(a):
    return float(np.std(a,ddof=1)) if len(a)>1 else None


def prop_distrib(rows,p):
    left=[r for r in rows if r["reasonable"] and r[p] is not None]
    e=np.array([r[p] for r in left],dtype=float)
    diff=np.array([r[p]-r["target"] for r in left],dtype=float)
    uniq=[r for r in rows if r.get("unique")]
    novel=[r for r in uniq if r.get("novel")]
    hits=sum(criteria(t,p) for t in rows)
    a=sum(r.get(p+"_class_hit",False) for r in uniq)
    b=sum(r.get(p+"_class_hit",False) for r in novel)
    return dict(requests=len(rows),reasonable=sum(r["reasonable"] for r in rows),n_scored=len(e),raw_hits=hits,
        unique=len(uniq),novel=len(novel),unique_scored=sum(r[p+"_class_has_prediction"] for r in uniq),
        novel_scored=sum(r[p+"_class_has_prediction"] for r in novel),
        unique_hit=a,novel_hit=b,raw_hit_all=pct(hits,len(rows)),unique_hit_conditional=pct(a,len(uniq)),novel_hit_conditional=pct(b,len(novel)),
        joint=pct(b,len(rows)),values_mean=mean(e),median=float(np.median(e)) if len(e) else None,sd=sd(e),
        quantiles=np.quantile(e,[.05,.25,.5,.75,.95]).tolist() if len(e) else [],bias=mean(diff),mae=mean(np.abs(diff)),
        under=int((diff<-.35).sum()),in_window=int((np.abs(diff)<=.35).sum()),over=int((diff>.35).sum()))


def disagree(rows,name,mode="endpoint"):
    c=Counter()
    for r in rows:
        if mode=="endpoint":
            a,b=(None if r[p] is None else criteria(r,p) for p in PROXIES)
        else:
            a,b=(r[p+"_class_hit"] if r[p+"_class_has_prediction"] else None for p in PROXIES)
        if a is None or b is None:
            c["missing_pair"]+=1
        else:
            c["both" if a and b else "ALIGNN_only" if a else "P0_only" if b else "neither"]+=1
    n=len(rows)-c["missing_pair"]
    return dict(subset=name,n=len(rows),both=c["both"],ALIGNN_only=c["ALIGNN_only"],P0_only=c["P0_only"],neither=c["neither"],
                missing_pair=c["missing_pair"],disagreement_pct_scored=pct(c["ALIGNN_only"]+c["P0_only"],n))


def joint_split(a,b,p):
    n1,n0=(sum(bool(r.get("novel")) for r in v)/len(v) for v in (a,b))
    h1,h0=(rate(sum(bool(r.get(p+"_joint")) for r in v),sum(bool(r.get("novel")) for r in v)) for v in (a,b))
    new=n1*h1-n0*h0
    attr=(h1-h0)*(n1+n0)/2
    s=(n1-n0)*(h1+h0)/2
    assert abs(new-attr-s)<1e-12
    return dict(delta_pp=100*new,structure_pp=100*s,conditional_hit_pp=100*attr,
                novel_rate_left_pct=n1*100,novel_rate_right_pct=n0*100,hit_conditional_left_pct=h1*100,hit_conditional_right_pct=h0*100)


def shape_bucket(sh):
    return sh["size_bin"],sh["train_formula_bin"],sh["arity_bin"]


def propensity(rows,bucket,p,stratify):
    by=defaultdict(lambda:[0,0])
    for r in rows:
        if r.get("novel"):
            key=stratify(bucket[r["id"]])
            by[key][0]+=1
            by[key][1]+=int(r[p+"_joint"])
    return by


def description_match(a,b,bucket,p,stratify):
    x,y=(propensity(z,bucket,p,stratify) for z in (a,b))
    keys=sorted(set(x)&set(y))
    groups={k:(x[k],y[k]) for k in keys}
    sum_n=sum(z+w for (z,_),(w,_) in groups.values())
    return dict(common_cells=len(keys),left_supported=sum(x[k][0] for k in keys),
                right_supported=sum(y[k][0] for k in keys),left_unsupported=sum(x[k][0] for k in x.keys()-set(keys)),
                right_unsupported=sum(y[k][0] for k in y.keys()-set(keys)),common_pct_pp=(
                  sum((h/z-j/w)*(z+w) for (z,h),(w,j) in groups.values())*100/sum_n if sum_n else None),
                cells=[dict(level=k,left=x[k],right=y[k]) for k in keys])


def average_shape(rows,shape):
    cn=[shape[r["id"]] for r in rows]
    fields=("cif_atoms","raw_graph_nodes","graph_nodes","graph_edges","mean_degree","max_degree","axis_count","structural_events")
    a={k:mean([z[k] for z in cn if k in z]) for k in fields}
    return dict(a,n=len(rows),n_graphs=sum(z["parseable_graph"] for z in cn),
                formulas=len({z["formula"] for z in cn}),n_arity=Counter(z["arity_bin"] for z in cn),
                n_frequency=Counter(z["train_formula_bin"] for z in cn),n_size=Counter(z["size_bin"] for z in cn))


def cross_ids(c,certificates,who):
    ids={}
    for v,x in certificates["comparisons"].items():
        if x["E3"]["entries"]:
            for e in x["E3"]["entries"]:
                if e["id"] in who:
                    ids.setdefault(e["id"],{})[v]=e["structural_category"]
    return ids


def paired_gain(a,b,shape,st):
    assert len(a)==len(b) and all(l["request"]==r["request"] for l,r in zip(a,b,strict=True))
    events=defaultdict(list)
    levels=Counter()
    for l,r in zip(a,b,strict=True):
        for key in (*STAGES,*[p+"_joint" for p in PROXIES]):
            old,new=bool(r.get(key)),bool(l.get(key))
            if old==new:
                continue
            changed=l if new else r
            outcome="gain" if new else "loss"
            events[key].append(dict(request=l["request"],who=changed["id"],direction=outcome))
            if key in ("reasonable","unique","novel"):
                s=shape[changed["id"]]
                for typ in ("size_bin","train_formula_bin","arity_bin"):
                    levels[(key,typ,s[typ],outcome)]+=1
                if key in ("unique","novel"):
                    assert changed["id"] in st
    return dict(transitions=dict(events),counts=[dict(stage=k,dimension=d,stratum=x,direction=p,n=v) for (k,d,x,p),v in sorted(levels.items())])


def uncertainty(points,draw=None):
    v=float(np.mean(points))
    q=float(np.std(points,ddof=1))
    margin=t.ppf(.975,len(points)-1)*q/sqrt(len(points))
    z=dict(each=list(map(float,points)),mean=v,sd=q,seed_ci=[v-margin,v+margin])
    if draw is not None:
        d=draw.mean(axis=0)
        z["request_ci"]=np.quantile(d-d.mean()+v,[.025,.975]).tolist()
    return z


def factorial(by,pointers):
    boot={}
    cells={}
    for seed in SEEDS:
        items=by[93][seed]
        with np.load(BytesIO(tracked(SOURCES[93]/"runs"/str(seed)/"test/analysis/boot_tapes.npz")),allow_pickle=False) as x:
            for a,c in items.items():
                tag=c["case"]
                for k,(p,m) in MEASURES.items():
                    boot[seed,a,k]=x[f"{tag}/{p}/{m}"]
        for a,c in items.items():
            ext={k:c["metrics"][p][name] for k,(p,name) in MEASURES.items()}
            ref=next(r for r in pointers if r["seed"]==seed and r["arm_code"]==a and r["dimension"]=="distance" and r["stratum"]==">96")
            cells[seed,a]=dict(ext,long_ref=100*ref["ntp_top1"],decode_ms=1000*c["prior"]["decode_s"]/len(c["rows"]))
    output={}
    for key in (*MEASURES,"long_ref","decode_ms"):
        comparisons={}
        for label,contrast in FACTORS.items():
            points=[sum(w*cells[seed,a][key] for w,a in zip(contrast,ARMS,strict=True)) for seed in SEEDS]
            draw=None if key not in MEASURES else np.array([
                 sum(w*boot[seed,a,key] for w,a in zip(contrast,ARMS,strict=True)) for seed in SEEDS])
            comparisons[label]=uncertainty(points,draw)
        output[key]=comparisons
    old=read(SOURCES[93]/"manifests/final_decision.json")
    for new,k in (("ALIGNN_joint","alignn"),("P0_joint","p0"),("novel","novel"),("unique","unique")):
        for factor,ref in (("PRA×K2","次要 · 交互"),("PRA-K2−K2","主比较 · PRA-K2−K2")):
            q=old["effects"][ref][k]
            now=output[new][factor]
            assert np.allclose(q["seeds"],now["each"]) and np.allclose(q["seed_ci"],now["seed_ci"])
    return output


def costs(c):
    time=c["timing"]
    train=read(SOURCES[93]/"runs"/str(c["seed"])/"training"/c["arm_code"]/"done.json")
    tem=time["times"]
    wall=sum(z["held_segment_s"] for z in tem)
    gpu=sum(z["gpu_event_s"] for z in tem)
    assert abs(c["prior"]["decode_s"]-wall)<1e-8
    count=lambda k:sum(bool(r.get(k)) for r in c["rows"])
    n=len(c["rows"])
    return dict(seed=c["seed"],arm=c["arm"],params=train["parameters"],pointer_params=train["pointer_parameters"],mtp_params=train["head_parameters"],
        n=n,total_wall=time["wall_s"],decode_wall=wall,event_seconds=gpu,decode_ms=wall*1000/n,case_ms=time["wall_s"]*1000/n,
        cpu_mask_seconds=sum(z["mask_cpu_s"] for z in tem),cpu_update_seconds=sum(z["update_cpu_s"] for z in tem),
        peak_gib=time["peak_allocated_bytes"]/2**30,pointer_cache_bytes=max(z["additional_cache_bytes"] for z in tem),
        train_cuda_s=train["totals"]["gpu_event_s"],train_tokens=train["totals"]["tokens"],aux_tokens=train["totals"]["auxiliary_tokens"],
        cpu_recon_aggregate_s=sum(r["reconstruct_cpu"] for r in c["rows"] if r["reconstruct_cpu"] is not None),
        cpu_recon_times_missing=sum(r["reconstruct_cpu"] is None for r in c["rows"]),decode_reasonable_unique_per_min=60*count("unique")/wall,
        decode_alignn_joint_per_hour=3600*count("ALIGNN_joint")/wall,decode_p0_joint_per_hour=3600*count("P0_joint")/wall,
        case_reasonable_unique_per_min=60*count("unique")/time["wall_s"],case_alignn_joint_per_hour=3600*count("ALIGNN_joint")/time["wall_s"],
        case_p0_joint_per_hour=3600*count("P0_joint")/time["wall_s"])


def main():
    index()
    cert=json.loads((HOME/"manifests/structure_certificates.json").read_text())
    pointers=json.loads((HOME/"manifests/pointer_summary.json").read_text())["summaries"]
    by={92:defaultdict(dict),93:defaultdict(dict)}
    pct_report=[]
    per_req=[]
    failures=[]
    strat=[]
    disagreement=[]
    matched_alternatives=[]
    effects=[]
    pair_req=[]
    cost=[]
    for c in json.loads((HOME/"manifests/endpoint_audit.json").read_text()):
        seed,a,edition=c["seed"],c["arm_code"],c["edition"]
        rows=c["rows"]
        z=dict(edition=edition,seed=seed,arm=c["arm"],case=c["case"])
        pct_report.append(dict(z,**pipeline(c),property={p:prop_distrib(rows,p) for p in PROXIES},graph=c["prior"]["graph"],
                               validation_nll=c["config"].get("validation",{}).get("nll")))
        if edition==93:
            cost.append(costs(c))
        per_req.extend(compact(c,r) for r in rows)
        failures.extend(dict(z,request=r["request"],sample_id=r["id"],status=r["status"],statuses=fail_list(r),
                             error=r["reconstruct_error"],reconstruction_reason=failure_reason(r),proxy_explanation=r["score_error"]) for r in rows)
        if a not in ARMS:
            continue
        by[edition][seed][a]=c
        detail=cert[f"{edition}/{seed}"]
        shapes=detail["shape"]
        for setname in ("reasonable","unique","novel"):
            bunch=[r for r in rows if r.get(setname)]
            for dim in ("overall","size_bin","train_formula_bin","arity_bin"):
                bins=defaultdict(list)
                for r in bunch:
                    bins[shapes[r["id"]][dim] if dim!="overall" else "all"].append(r)
                for order,subset in sorted(bins.items()):
                    stat=average_shape(subset,shapes)
                    strat.append(dict(z,stage=setname,stratum=dim,group=order,total_requests=len(rows),
                                   **stat,e2_groups=len({r["e2_group"] for r in subset if r["e2_group"] is not None}),
                                   e3_frozen_reps=sum(bool(r.get("unique")) for r in subset),
                                   ALIGNN_raw_hits=sum(criteria(r,"ALIGNN") for r in subset),P0_raw_hits=sum(criteria(r,"P0") for r in subset),
                                   ALIGNN_joint=sum(r.get("ALIGNN_joint",False) for r in subset),P0_joint=sum(r.get("P0_joint",False) for r in subset)))
            w=disagree(bunch,setname,"endpoint" if setname=="reasonable" else "class")
            disagreement.append(dict(z,**w))
    for edition,selected in by.items():
        for seed,cells in selected.items():
            certif=cert[f"{edition}/{seed}"]
            pairs=CMP if edition==93 else (("PRA","MLE"),("K2","MLE"))
            for a,b in pairs:
                names=certif["comparisons"][f"{a}-{b}"]
                label=f"{LABEL[a]}−{LABEL[b]}"
                r,s=(cells[q]["rows"] for q in (a,b))
                witness={v["id"]:v for v in names["E3"]["entries"]}
                g=paired_gain(r,s,certif["shape"],witness)
                pair_req.append(dict(edition=edition,seed=seed,pair=label,**g))
                compare={"edition":edition,"seed":seed,"pair":label}
                for side,rows in ((0,r),(1,s)):
                    entries=[e for e in witness.values() if e["side"]==side]
                    cats=Counter(q["structural_category"] for q in entries)
                    sizes=Counter()
                    if sum(cats.values())!=sum(bool(q.get("unique")) for q in rows):
                        raise AssertionError("cross-arm E3 representative count mismatch")
                    for rr in rows:
                        if not rr.get("unique"):
                            continue
                        k=witness[rr["id"]]["structural_category"]
                        actual=certif["shape"][rr["id"]]
                        if k.startswith("NEW_"):
                            sizes[actual["size_bin"]]+=1
                    matched_alternatives.append(dict(compare,side=side,E3_direct=names["E3"]["counts"][side],
                        E2_direct=names["E2"]["counts"][side],E3_1to1=names["E3"]["max_one_to_one"],
                        E2_1to1=names["E2"]["max_one_to_one"],categories=cats,new_certified_size=sizes))
                    for typ in ("all","novel"):
                        certnew=[x for x in rows if x.get("unique") and (typ=="all" or x.get("novel")) and
                                 witness[x["id"]]["outcome"] in ("NO_MATCH","OTHER_ARM_ABSENT_COMPOSITION")]
                        matched=[x for x in rows if x.get("unique") and (typ=="all" or x.get("novel")) and witness[x["id"]]["outcome"]=="MATCH"]
                        side_name=LABEL[a if side==0 else b]
                        disagreement.append(dict(compare,arm=side_name,side=side,**disagree(certnew,typ+"_cross_arm_new_E3","class")))
                        disagreement.append(dict(compare,arm=side_name,side=side,**disagree(matched,typ+"_cross_arm_covered_E3","class")))
                for p in PROXIES:
                    split=joint_split(r,s,p)
                    q=description_match(r,s,certif["shape"],p,shape_bucket)
                    same=description_match(r,s,certif["shape"],p,lambda x:x["formula"])
                    effects.append(dict(compare,proxy=p,decomposition=split,strata_overlap=q,exact_formula_overlap=same,
                        gained_reasonable_proxy_hits=sum(criteria(x,p) and not y["reasonable"] for x,y in zip(r,s)),
                        lost_reasonable_proxy_hits=sum(criteria(y,p) and not x["reasonable"] for x,y in zip(r,s))))
    lookup={r["id"]:r for r in per_req}
    for row in disagreement:
        assert sum(row[k] for k in ("both","ALIGNN_only","P0_only","neither","missing_pair"))==row["n"]
    for p in (P76/"reports/P76R_evaluator_validation.md",P76/"reports/P76R_admission_decision.md",
              EXP/"P76X_bsp_exploratory_pilot/reports/P76X_final_decision.md",
              EXP/"P86_large_scale_transformer_innovation_search/src/generate86.py",
              EXP/"P30_constrained_curriculum/src/sample30.py",
              EXP.parent/"scripts/evaluate.py",
              EXP/"P82_large_scale_conditional_control_replication/reports/P82_multitarget_condition_control.md",
              SOURCES[93]/"reports/P93_equal_budget_results.md",SOURCES[93]/"sources/models92.py",
              SOURCES[93]/"src/entry.py",SOURCES[93]/"logs/gpu_budget.json",SOURCES[93]/"reports/P93_historical_PRA_attribution.md",
              SOURCES[92]/"reports/P92_final_decision.md",SOURCES[92]/"reports/P92_training_results.md",
              SOURCES[92]/"reports/P92_generation_results.md",SOURCES[92]/"reports/P92_P89_integration.md"):
        tracked(p)
    f=factorial(by,pointers)
    write_csv(HOME/"reports/P94_recomputed_per_request_results.csv",per_req)
    write_csv(HOME/"reports/P94_failure_attribution.csv",failures)
    write_csv(HOME/"reports/P94_structure_stratification.csv",strat)
    write_csv(HOME/"reports/P94_proxy_disagreement.csv",disagreement)
    dump(HOME/"manifests/aggregation.json",dict(pipeline=pct_report,strata=strat,disagreement=disagreement,matched=matched_alternatives,
              effects=effects,factorial=f,cost=cost,paired_requests=pair_req))
    save_input_index(HOME/"manifests/P94_statistical_inputs.csv")
    print("AGGREGATION COMPLETE",len(lookup),len(strat),len(disagreement),flush=True)


if __name__=="__main__":
    main()
