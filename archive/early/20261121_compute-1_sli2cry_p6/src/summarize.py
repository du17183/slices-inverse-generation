"""Summarize independent source counters and paired experiments."""
import csv
from collections import Counter
import json
from pathlib import Path
import shutil

import numpy as np

from profile_stage2 import ROOT, CONFIG, load_rows, dump


def table(path, rows):
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with path.open("x",newline="") as f:
        out=csv.DictWriter(f,fieldnames=fields)
        out.writeheader()
        out.writerows(rows)


def ds(vals):
    v=np.asarray(vals,dtype=float)
    return dict(n=v.size,mean=float(v.mean()),median=float(np.median(v)),
                p95=float(np.quantile(v,.95)),maximum=float(v.max()),sum=float(v.sum()))


def profile():
    p=ROOT/"profiling"
    a=load_rows(p/"baseline_raw.jsonl")
    assert len(a)==500
    walked=[r for r in a if r["status"]!="FAILED"]
    solved=[r for r in a if r["status"]=="SOLVER"]
    for r in a:
        if r.get("obj_count"):
            r["mean_objective_us"]=1e6*r["obj_s"]/r["obj_count"]
            r["mean_gradient_us"]=1e6*r["numerical_gradient_s"]/r["observed_njev"]
            r["finite_diff_objective_share"]=r["obj_diff_s"]/r["lbfgs_s"]
            r["gradient_wrapper_share"]=r["numerical_gradient_s"]/r["lbfgs_s"]
            # Work outside the inner objective, excluding shim bookkeeping
            # only approximately when functions are very short.
            r["optimizer_excluding_objective_s"]=r["lbfgs_s"]-r["obj_s"]
        if r["status"]!="FAILED":
            r["target_extraction_excluding_neighbors_helper_s"] = r["target_s"]-r["neighbors_s"]-r["gfnff_s"]
    table(p/"baseline.csv",a)
    with (p/"P6_Profiling_Baseline.csv").open("x") as f:
        f.write((p/"baseline.csv").read_text())
    table(p/"stage_breakdown.csv",[
        {k:r.get(k) for k in ("id","status","n","n_elements","n_edges","system","max_degree","dimension",
        "historical_nit","stage1_s","barycentric_excluding_targets_s","neighbors_s","target_s","gfnff_s",
        "target_extraction_excluding_neighbors_helper_s","stage2_s","lbfgs_s","stage12_s","row_wall_s",
        "cpu_s","worker_peak_rss_kib","supercell_atoms","max_supercell_degree","truncated_atoms","dropped_incidences")}
        for r in a])
    table(p/"objective_calls.csv",[{k:r.get(k) for k in ("id","status","dimension","obj_count","scipy_nfev",
        "obj_s","obj_diff_count","obj_diff_s","mean_objective_us","finite_diff_objective_share","final_objective")}
        for r in a])
    traces=load_rows(p/"gradient_event_raw.jsonl")
    sizes={r["id"]:r["dimension"] for r in solved}
    table(p/"gradient_calls.csv",[{"id":v["id"],"dimension":sizes[v["id"]],"event":i,**g}
         for v in traces for i,g in enumerate(v["events"],1)])
    for v in traces:
        assert all(g["scipy_ngev"]==i for i,g in enumerate(v["events"],1))
    total_s = sum(x["stage12_s"] for x in walked)
    raw_load=load_rows(ROOT/"profiling/input_manifest.json") if False else None
    out={"statuses":dict(Counter(x["status"] for x in a)), "baseline_warns":dict(Counter(str(x["warnflag"]) for x in solved)),
         "failure_ids":[x["id"] for x in a if x["status"]=="FAILED"],
         "shape": {k:ds([r[k] for r in a]) for k in ("n","n_elements","n_edges","max_degree","worker_peak_rss_kib","cpu_s")},
         "systems":dict(Counter(r["system"] for r in a)),
         "profile_successful":{k:ds([r[k] for r in walked]) for k in ("stage1_s","barycentric_excluding_targets_s",
                 "neighbors_s","target_s","gfnff_s","target_extraction_excluding_neighbors_helper_s","stage2_s","stage12_s")},
         "solver":{k:ds([r[k] for r in solved]) for k in ("dimension","lbfgs_s","obj_s","obj_diff_s","obj_count",
                 "obj_diff_count","observed_njev","mean_objective_us","mean_gradient_us","numerical_gradient_s",
                 "nit","finite_diff_objective_share","gradient_wrapper_share","final_objective")},
         "shares_by_total": {"GFNFF_over_stage12":sum(r["gfnff_s"] for r in walked)/total_s,
                              "GFNFF_targets_over_stage12":sum(r["target_s"] for r in walked)/total_s,
                              "LBFGSB_over_stage12":sum(r["lbfgs_s"] for r in solved)/total_s,
                              "stage2_over_stage12":sum(r["stage2_s"] for r in walked)/total_s,
                              "FD_objectives_over_LBFGSB":sum(r["obj_diff_s"] for r in solved)/sum(r["lbfgs_s"] for r in solved),
                              "FD_gradient_wrapper_over_LBFGSB":sum(r["numerical_gradient_s"] for r in solved)/sum(r["lbfgs_s"] for r in solved)},
         "calls_per_gradient_equals_dimension":sum(g["calls"]==sizes[v["id"]] for v in traces for g in v["events"]),
         "all_gradient_events":sum(len(v["events"]) for v in traces),
         "cases_nfev_identity":sum(r["obj_count"]==(r["dimension"]+1)*r["observed_njev"] for r in solved),
         "cases_nfev_counter_synced":sum(r["obj_count"]==r["scipy_nfev"] for r in solved),
         "cases_njev_counter_synced":sum(r["observed_njev"]==r["scipy_njev"] for r in solved)}
    good=[r for r in a if "truncated_atoms" in r]
    out["gf_neighbors"]={"structures_checked":len(good),
          "structures_with_any_truncated_atom":sum(r["truncated_atoms"]>0 for r in good),
          "supercell_representatives":sum(r["supercell_atoms"] for r in good),
          "overfull_representatives":sum(r["truncated_atoms"] for r in good),
          "dropped_incidence":sum(r["dropped_incidences"] for r in good),
          "max_degree_seen":max(r["max_supercell_degree"] for r in good),
          "affected":[[r["id"],r["max_supercell_degree"],r["truncated_atoms"],r["dropped_incidences"]] for r in good if r["truncated_atoms"]],
          "by_original_degree":[{"lo":lo,"hi":hi,"n":sum(lo<=r["max_degree"]<=hi for r in good),
            "affected":sum(lo<=r["max_degree"]<=hi and r["truncated_atoms"]>0 for r in good)}
             for lo,hi in ((0,7),(8,12),(13,19),(20,99))]}
    dump(p/"profiling_summary.json",out)


def compare():
    op=ROOT/"optimization"
    grads=load_rows(ROOT/"gradients/gradient_raw.jsonl")
    table(ROOT/"gradients/gradient_validation.csv",grads)
    sd=load_rows(ROOT/"gradients/gradient_details.jsonl")
    table(ROOT/"gradients/sparse_structure.csv",sd)
    go={}
    for name in ("analytic","autodiff","mixed"):
        rows=[r for r in grads if r["backend"]==name]
        ss=[r for r in rows if r["status"]=="PASS"]
        go[name]={"counts":dict(Counter(r["status"] for r in rows)), "metrics":{
            k:ds([r[k] for r in ss]) for k in ("relative_l2","gradient_mae","max_absolute_error","objective_abs_error","cosine")}}
    dump(ROOT/"gradients/gradient_summary.json",{"by_backend":go,
         "sparsity":{k:ds([r[k] for r in sd]) for k in
         ("matrix_t_density","active_residual_jacobian_density","avg_nonzeros_per_residual","active_repulsion_pairs","repulsion_pairs")}})
    sol=load_rows(op/"optimize_raw.jsonl")
    traces=[x for group in load_rows(op/"optimize_details.jsonl") for x in group]
    n=CONFIG["prototype_n"]
    assert len(sol)==6*n
    arm0={r["id"]:r for r in sol if r["arm"]=="B0"}
    assert len(arm0)==n
    rng=np.random.default_rng(CONFIG["seed"])
    idx=rng.integers(0,n,size=(CONFIG["quality_gate"]["bootstrap"],n))
    out={}
    for arm in ("B0","B1","B2","B3","B4","B5"):
        rs=sorted((r for r in sol if r["arm"]==arm),key=lambda r:r["id"])
        complete=[r for r in rs if r["status"]=="FINISHED" and arm0[r["id"]]["status"]=="FINISHED"]
        stats={}
        if not complete:
            out[arm]={"finished":0,"total":n,"failure_ids":[r["id"] for r in rs]}
            continue
        reference=arm0 if arm!="B5" else {r["id"]:r for r in sol if r["arm"]=="B2"}
        k="stage2_measured_solver_handoff_s"
        ratio=np.array([arm0[r["id"]][k]/r[k] for r in complete])
        same_start_e2e=[]
        worsens=[]
        for r in complete:
            base=arm0[r["id"]]
            q=r["native_recomputed_objective"]-base["native_recomputed_objective"]
            r["delta_final_objective_vs_B0"]=q
            r["relative_change_final_objective_vs_B0"]=q/max(1e-6,abs(base["native_recomputed_objective"]))
            r["objective_guard_worse"]=bool(q>max(1e-6,.01*abs(base["native_recomputed_objective"])))
            r["speedup_vs_B0"]=base[k]/r[k]
            r["iteration_difference_vs_B0"]=r["nit"]-base["nit"]
            if reference[r["id"]]["status"]=="FINISHED":
                r["iteration_difference_vs_unscaled"]=r["nit"]-reference[r["id"]]["nit"]
            if r["objective_guard_worse"]:
                worsens.append(r["id"])
        for metric in ("endpoint_matches_native","endpoint_matches_reference","solver_converged"):
            binary=np.array([int(r.get(metric,False))-int(arm0[r["id"]].get(metric,False)) for r in rs])
            stats[metric]={"n_success":sum(r.get(metric,False) for r in rs),
                           "count_total":n,"delta_vs_B0":float(binary.mean()),
                           "ci95":np.quantile(binary[idx].mean(1),[.025,.975]).tolist()}
        if len(ratio)==n:
            stats["speedup_stage2_median_ci95"]=np.quantile(np.median(ratio[idx],axis=1),[.025,.975]).tolist()
        diffs=np.array([arm0[r["id"]][k]-r[k] for r in complete])
        out[arm]= dict(stats, finished=len(complete),total=n,objective_guard_worse=worsens,
            failure_ids=[r["id"] for r in rs if r["status"]!="FINISHED"],
            speedup_stage2=ds(ratio), wall_delta_stage2=ds(diffs),
            iterations_delta_vs_unscaled=ds([r["iteration_difference_vs_unscaled"] for r in complete if
                                             "iteration_difference_vs_unscaled" in r]),
            native_exact_endpoint_x_count=sum(r.get("x_l2_diff_to_native")==0 for r in rs),
            by_complexity=[{"atoms_low":lo, "atoms_high":lo+4,
                            "n":sum(lo<=r["n_atoms"]<lo+5 for r in rs),
                            "speedup_median":float(np.median([r["speedup_vs_B0"] for r in complete if lo<=r["n_atoms"]<lo+5])),
                            "native_matches":sum(r["endpoint_matches_native"] for r in complete if lo<=r["n_atoms"]<lo+5),
                            "reference_matches":sum(r["endpoint_matches_reference"] for r in complete if lo<=r["n_atoms"]<lo+5)}
                           for lo in (1,6,11,16)],
            scalar={k:ds([r[k] for r in complete]) for k in ("f_eval","g_eval","fg_eval","nit","native_recomputed_objective",
                "relative_change_final_objective_vs_B0","optimizer_wall_s","optimizer_preparation_s","stage2_measured_solver_handoff_s",
                "optimizer_cpu_s","shortest_periodic_ang","volume_ang3","x_projected_gradient","worker_peak_rss_kib",
                "objective_eval_s","gradient_wrapper_s")})
    table(op/"convergence.csv",[{k:v for k,v in r.items() if k!="endpoint"} for r in sol])
    table(op/"optimizer_iterations.csv",traces)
    table(op/"vectorization.csv",[{k:v for k,v in r.items() if k!="endpoint"} for r in sol if r["arm"] in ("B0","B1")])
    table(op/"preconditioning.csv",[{k:v for k,v in r.items() if k!="endpoint"} for r in sol if r["arm"] in ("B2","B5")])
    table(ROOT/"gradients/gradient_comparison.csv",[{k:v for k,v in r.items() if k!="endpoint"} for r in sol if r["arm"] in
                                                  ("B0","B2","B3","B4")])
    dump(op/"optimization_summary.json",out)


if __name__=="__main__":
    import argparse
    cli=argparse.ArgumentParser()
    cli.add_argument("mode",choices=("baseline","compare"))
    if cli.parse_args().mode=="baseline":
        profile()
    else:
        compare()

