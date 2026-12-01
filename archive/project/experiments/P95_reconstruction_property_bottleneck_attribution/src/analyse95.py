"""Recompute the longitudinal funnel and frozen property metrics; all data are historical."""
from collections import Counter,defaultdict
from itertools import product
from statistics import mean
import numpy as np

from common95 import *

FLAGS=("generation","parser","native","compatible_matrix","arc_solve","initialized_geometry","optimization_reached_endpoint",
       "final_cif","not_collapsed","relax_converged","reasonable","unique","novel")
NAMES=dict(generation="SLICES正常读出",parser="Parser",native="原生图",compatible_matrix="相容弧矩阵",
           arc_solve="弧求解",initialized_geometry="几何初值",optimization_reached_endpoint="完成精修并返回终态",
           final_cif="最终CIF",not_collapsed="精修未报告塌缩",relax_converged="已证BFGS终态收敛",
           reasonable="合理",unique="合理唯一",novel="共同库外合理唯一")
PAIRS=(("PRA-MLE","MLE"),("PRA-K2","K2"),("PRA-K2","PRA-MLE"),("K2","MLE"))
PROXIES=("ALIGNN","P0")


def label(r):
    z=r["failure_attribution"]
    if z=="OTHER_RUNTIME_EXCEPTION":
        tr=r.get("traceback") or ""
        if "get_metric_tensor" in tr and "NoneType" in (r["reconstruct_error"] or ""):
            return "LATTICE_BASIS_NONE"
        if "line 1816" in tr:
            return "GFN_TARGET_RETURN_NONE_DOMAIN_LOG" if "math domain error" in (r["error_log_tail"] or "") else "GFN_TARGET_RETURN_NONE"
    return z


def finite(x):
    return x is not None and np.isfinite(x)


def stages(r):
    entered=r["native"]
    partial_complete=r["status"]=="NO_REFINED_ENDPOINT"
    matrix_observed=r["full"] or partial_complete
    matrix_bad=r["failure_attribution"] in ("OTHER_MATRIX_SHAPE","P74_ARC_RHS_MISMATCH")
    known_init_fail=r["failure_attribution"]=="LINEAR_ALGEBRA" and "in cholesky" in (r["traceback"] or "")
    yes=lambda q:"PASS" if q else "FAIL"
    if not entered:
        phases={k:"NOT_REACHED" for k in FLAGS[3:10]}
        if r["status"]=="WATCHDOG_TIMEOUT":
            phases={k:"UNKNOWN" for k in FLAGS[3:10]}
    else:
        phases=dict(compatible_matrix="PASS" if matrix_observed else "FAIL" if matrix_bad else "UNKNOWN",
             arc_solve="PASS" if matrix_observed else "FAIL" if matrix_bad else "UNKNOWN",
             initialized_geometry="PASS" if matrix_observed else "FAIL" if matrix_bad or known_init_fail else "UNKNOWN",
             optimization_reached_endpoint=yes(r["full"]) if matrix_observed else "UNKNOWN",
             final_cif=yes(r["full"]),not_collapsed="FAIL" if label(r)=="OPTIMIZATION_CELL_COLLAPSE" else
                    "PASS" if r["full"] else "UNKNOWN",
             relax_converged=yes(r["relax_converged"]) if r["relax_converged"] is not None else "UNKNOWN")
    return dict(generation=yes(r["normal_readout"]),parser="UNKNOWN" if r["status"]=="WATCHDOG_TIMEOUT" else
               yes(r["parse"]) if r["syntax"] else "NOT_REACHED",
               native="UNKNOWN" if r["status"]=="WATCHDOG_TIMEOUT" else yes(r["native"]) if r["parse"] else "NOT_REACHED",
               **phases,reasonable=yes(r["reasonable"]),unique=yes(r.get("unique",False)),novel=yes(r.get("novel",False)))


def bin_nodes(n):
    return "UNKNOWN" if n is None else "≤4" if n<=4 else "5–8" if n<=8 else "≥9"


def bin_edges(n):
    return "UNKNOWN" if n is None else "≤30" if n<=30 else "31–70" if n<=70 else "≥71"


def classes(r):
    yield "overall","all"
    yield "nodes",bin_nodes(r.get("nodes_exact"))
    yield "edges",bin_edges(r.get("edges_exact"))
    yield "components",str(r.get("quotient_components") or "UNKNOWN")
    yield "voltage_axes",str(r["axis_count"]) if "axis_count" in r else "UNKNOWN"
    yield "cycle_voltage_rank",str(r["pooled_voltage_rank"]) if "pooled_voltage_rank" in r else "UNKNOWN"
    yield "zero_voltage_loop","UNKNOWN" if "zero_voltage_self_loops" not in r else str(bool(r["zero_voltage_self_loops"]))


def cell(rows_):
    native=[r for r in rows_ if r["native"]]
    dis=[r for r in native if r.get("quotient_components",0)>1]
    conn=[r for r in native if r.get("quotient_components")==1]
    assert len(dis)+len(conn)==len(native)
    raw=[r for r in rows_ if r.get("nodes_exact") is not None]
    outputs=[r for r in rows_ if r.get("reasonable")]
    return dict(n=len(rows_),syntax=sum(r["syntax"] for r in rows_),parse=sum(r["parse"] for r in rows_),native=len(native),
          full=sum(r["full"] for r in rows_),reasonable=len(outputs),unique=sum(bool(r.get("unique")) for r in rows_),
          novel=sum(bool(r.get("novel")) for r in rows_),
          connected=len(conn),connected_full=sum(r["full"] for r in conn),disconnected=len(dis),
          disconnected_full=sum(r["full"] for r in dis),structural_unknown=sum(bool(r["match_unknown"]) for r in rows_),
          topology_errors=dict(Counter(label(r) for r in dis)),lift_infinite=sum(r["periodic_lift_components"]=="COUNTABLY_INFINITE" for r in dis),
          failed_array_sizes=len({r["raw"] for r in native if label(r)=="P74_ARC_RHS_MISMATCH"}),
          axis_rank3=sum(r["axis_count"]==3 and r["pooled_voltage_rank"]<3 for r in native),
          errors=dict(Counter(label(r) for r in rows_)),larger_share=sum(r["cif_natoms"]>=9 for r in outputs)/len(outputs) if outputs else None,
          long_reconstruction=sum(not r["raw_native_observed"] for r in rows_))


def hit(r,p):
    return finite(r[p]) and abs(r[p]-r["target"])<=.35


def distribution(rs,p):
    subset=[r for r in rs if r["reasonable"] and finite(r[p])]
    values=np.array([r[p] for r in subset])
    diff=np.array([r[p]-r["target"] for r in subset])
    uniq=[r for r in rs if r.get("unique")]
    novel=[r for r in uniq if r.get("novel")]
    nh=sum(r[p+"_class_hit"] for r in novel)
    uh=sum(r[p+"_class_hit"] for r in uniq)
    numerics=dict(mean_e=float(values.mean()),median_e=float(np.median(values)),sd_e=float(values.std(ddof=1)),
                 e_quantiles=np.quantile(values,[.05,.25,.5,.75,.95]).tolist(),
                 error_quantiles=np.quantile(diff,[.05,.25,.5,.75,.95]).tolist(),
                 mae=float(np.abs(diff).mean()),signed_error=float(diff.mean()),
                 absolute_error_quantiles=np.quantile(abs(diff),[.05,.25,.5,.75,.95]).tolist(),
                 under_window=int(sum(diff<-.35)),over_window=int(sum(diff>.35)),raw_hits=int(sum(abs(diff)<=.35)))
    return dict(n=len(rs),reasonable=len([r for r in rs if r["reasonable"]]),scored=len(subset),unique=len(uniq),novel=len(novel),
         unique_hit=uh,novel_hit=nh,unique_hit_pct=uh*100/len(uniq),novel_hit_pct=nh*100/len(novel),joint_pct=nh*100/len(rs),**numerics)


def disagree(rows_,mode):
    c=Counter()
    for r in rows_:
        if mode=="endpoint":
            a,b=(hit(r,p) if finite(r[p]) else None for p in PROXIES)
        else:
            a,b=(r[p+"_class_hit"] if r[p+"_class_has_prediction"] else None for p in PROXIES)
        c["missing" if a is None or b is None else "both" if a and b else "ALIGNN_only" if a else "P0_only" if b else "neither"]+=1
    assert sum(c.values())==len(rows_)
    den=len(rows_)-c["missing"]
    return dict(n=len(rows_),paired_scored=den,**{k:c[k] for k in ("both","ALIGNN_only","P0_only","neither","missing")},
          disagree_pct=(c["ALIGNN_only"]+c["P0_only"])*100/den if den else None,
          both_pct_all=c["both"]*100/len(rows_) if rows_ else None)


def gain_table(a,b,p):
    x0,x1=[sum(bool(r.get("novel")) for r in c)/len(c) for c in (b,a)]
    h0,h1=[sum(bool(r.get(p+"_joint")) for r in c)/sum(bool(r.get("novel")) for r in c) for c in (b,a)]
    v=(x1-x0)*(h1+h0)/2
    h=(h1-h0)*(x1+x0)/2
    delta=x1*h1-x0*h0
    assert abs(v+h-delta)<1e-12
    return dict(delta_pp=100*delta,structure_volume_pp=100*v,conditional_hit_pp=100*h,base_hit_conditional=100*h0,candidate_hit_conditional=100*h1)


def main():
    rr=read(HOME/"manifests/history_rows.json")
    cs=defaultdict(list)
    for r in rr: cs[r["edition"],r["seed"],r["arm"]].append(r)
    bins=[]
    audit=[]
    errors=[]
    dist=[]
    diss=[]
    gains=[]
    stats={}
    for (ed,seed,arm),zs in sorted(cs.items()):
        context=dict(edition=ed,seed=seed,arm=arm)
        metrics=cell(zs)
        stats[f"{ed}/{seed}/{arm}"]=metrics
        counters=defaultdict(list)
        for r in zs:
            r["failure_subtype"]=label(r)
            r["stage_receipts"]=stages(r)
            if label(r)!="FINAL_CIF":
                errors.append(r)
            for g in classes(r):
                counters[g].append(r)
        for (dim,group),rs in sorted(counters.items()):
            timed=[q["reconstruct_wall"] for q in rs if finite(q["reconstruct_wall"])]
            failures=dict(Counter(label(r) for r in rs if not r["full"]))
            for k in FLAGS:
                ct=Counter(r["stage_receipts"][k] for r in rs)
                den=ct["PASS"]+ct["FAIL"]
                bins.append(dict(context,strata=dim,bucket=group,phase=k,phase_label=NAMES[k],requests=len(rs),
                    observed_pass=ct["PASS"],observed_fail=ct["FAIL"],not_reached=ct["NOT_REACHED"],unknown=ct["UNKNOWN"],
                    observed_denominator=den,conditional_observed_pct=100*ct["PASS"]/den if den else None,
                    all_requests_success_pct=100*ct["PASS"]/len(rs),case_cpu_wall_median_s=float(np.median(timed)) if timed else None,
                    timed_requests=len(timed),observed_failures_all=failures))
        for name,rs,mode in (
           ("reasonable",[r for r in zs if r["reasonable"]],"endpoint"),("unique",[r for r in zs if r.get("unique")],"E3_class"),
           ("novel",[r for r in zs if r.get("novel")],"E3_class")):
            diss.append(dict(context,pair=None,subset=name,mode=mode,**disagree(rs,mode)))
        for p in PROXIES:
            dist.append(dict(context,proxy=p,**distribution(zs,p)))
    certify=read(P[94]/"manifests/structure_certificates.json")
    for seed in [9201,*SEEDS]:
        ed=92 if seed==9201 else 93
        for a,b in PAIRS:
            if (ed,seed,a) not in cs or (ed,seed,b) not in cs:continue
            x,y=(cs[ed,seed,k] for k in (a,b))
            assert [r["request"] for r in x]==[r["request"] for r in y]
            changes={
                "request_gain_novel":[r for r,q in zip(x,y,strict=True) if r.get("novel") and not q.get("novel")],
                "request_loss_novel":[q for r,q in zip(x,y,strict=True) if q.get("novel") and not r.get("novel")],
            }
            find={"PRA-MLE":"PRA","PRA-K2":"PRA-K2","K2":"K2","MLE":"MLE"}
            cert=certify[f"{ed}/{seed}"]
            comp=cert["comparisons"][find[a]+"-"+find[b]]["E3"]["entries"]
            lookup={e["id"]:e["outcome"] for e in comp}
            changes["E3_unmatched_candidate_novel"]=[
                 r for r in x if r.get("novel") and lookup[r["id"]] in ("NO_MATCH","OTHER_ARM_ABSENT_COMPOSITION")]
            for subset,rs in changes.items():
                shape=[cert["shape"][r["id"]] for r in rs]
                diss.append(dict(edition=ed,seed=seed,arm=a,pair=f"{a}−{b}",subset=subset,mode="E3_class",**disagree(rs,"E3_class"),
                    size_bins=dict(Counter(v["size_bin"] for v in shape)),composition_freq=dict(Counter(v["train_formula_bin"] for v in shape)),
                    e2_classes_n=len({r["e2_group"] for r in rs if r["e2_group"] is not None}),
                    examples=[dict(sample=r["id"],formula=r["formula"],size=r["cif_natoms"],
                         proxy_hits={p:r[p+"_class_hit"] for p in PROXIES}) for r in rs]))
            for p in PROXIES:
                gains.append(dict(edition=ed,seed=seed,pair=f"{a}−{b}",proxy=p,**gain_table(x,y,p)))
    pointer=[]
    for seed in [9201,*SEEDS]:
        for a in (("MLE","K2","PRA") if seed==9201 else ("MLE","K2","PRA","PRA-K2")):
            file=P[93]/"manifests/references"/str(seed)/f"{a}.json"
            assert digest(file)==archive(93)[str(file.relative_to(P[93]))]
            q=read(file)
            pointer.append(dict(seed=seed,arm="PRA-MLE" if a=="PRA" else a,**q["condition_swap"]))
    emit(HOME/"reports/P95_recomputed_funnel.csv",bins)
    emit(HOME/"reports/P95_reconstruction_error_catalog.csv",errors)
    emit(HOME/"reports/P95_property_distribution_results.csv",dist)
    emit(HOME/"reports/P95_evaluator_disagreement.csv",diss)
    dump(HOME/"manifests/analysis_results.json",dict(cells=stats,funnel=bins,property=dist,disagreement=diss,gains=gains,condition=pointer))
    print("ANALYSIS COMPLETE",len(bins),len(dist),len(diss),flush=True)


if __name__=="__main__":main()
