"""Paired quality, rejection, fallback and timing tables with all cases retained."""
import csv
import json
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
from scipy.stats import beta

from p7_common import ROOT,jsonl,read_json,write_json

SPEC=read_json(ROOT/"sgal/configs/benchmark.json")
TH=read_json(ROOT/"calibration/threshold_lock.json")["fit"]
COHORT=read_json(ROOT/"calibration/cohort_manifest.json")


def table(path,rows):
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with path.open("x",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def desc(v,rng=None):
    y=np.asarray(v,dtype=float)
    if not len(y):
        return {"n":0}
    d={"n":len(y),"mean":float(y.mean()),"median":float(np.median(y)),
       "sd":float(np.std(y,ddof=1)) if len(y)>1 else 0.,"p95":float(np.quantile(y,.95)),
       "sum":float(y.sum()),"min":float(y.min()),"max":float(y.max())}
    if rng is not None:
        k=rng.integers(0,len(y),size=(SPEC["statistics"]["bootstrap_samples"],len(y)))
        draws=y[k]
        d["CI95_mean"]=np.quantile(draws.mean(1),[.025,.975]).tolist()
        d["CI95_median"]=np.quantile(np.median(draws,axis=1),[.025,.975]).tolist()
    return d


def cp(k,n):
    return [float(beta.ppf(.025,k,n-k+1)) if k else 0.,
            float(beta.ppf(.975,k+1,n-k)) if k<n else 1.]


def has_collision(r):
    g=r.get("guard_metrics",{})
    return bool(g and g["ratio"]<TH["ratio_floor"]-1e-10)


def evaluate_one(name,folder):
    spec=COHORT[name]
    by={r["id"]:r for r in spec}
    data=list(jsonl(folder/"runs.jsonl"))
    assert len(data)==6*len(spec)
    assert {r["id"] for r in data}==set(by)
    group=defaultdict(dict)
    for r in data:
        group[r["id"]][r["arm"]]=r
    summary={}; details=[]
    rng=np.random.default_rng(SPEC["seed"])
    for arm in SPEC["arms"]:
        out=[]
        for ident in sorted(by):
            base=group[ident]["B0"];trial=group[ident][arm]
            valid="diagnostics" in trial and "diagnostics" in base
            r={"id":ident,"arm":arm,"n":by[ident]["n"],"nvar":trial.get("nvar"),
               "formula":by[ident]["formula"],"system":by[ident]["system"],
               "hard_stratum":by[ident].get("hard_stratum",""),
               "native_status":base["status"],"status":trial["status"],
               "converged":trial["converged"],"matched_native":trial.get("endpoint_native_match",False),
               "matched_reference":trial.get("endpoint_reference_match",False),
               "guard_pass":trial.get("endpoint_guard_pass",False),
               "native_value_parity":trial.get("native_value_parity",False),
               "native_fallback_reason":trial.get("fallback_reason"),
               "objective_calls":trial.get("counts",{}).get("f"),
               "gradient_calls":trial.get("counts",{}).get("g"),
               "native_3point_gradient_in_SGAL":trial.get("counts",{}).get("gradient_fd_fallback"),
               "iterations":trial.get("nit"),
               "cpu_s":trial.get("cpu_s"),"stage2_wall_s":trial.get("stage2_wall_s"),
               **{f"events_{k}":v for k,v in trial.get("counts",{}).items() if k not in ("f","g")}}
            reasons=[]
            if valid:
                a=base["diagnostics"];b=trial["diagnostics"]
                d=b["minimum_periodic_A"]-a["minimum_periodic_A"]
                e=b["value"]-a["value"]
                pe=e/max(1e-6,abs(a["value"]))
                r|={**{k:b.get(k) for k in ("minimum_periodic_A","angle_rms_degrees","bond_length_rms_A",
                       "angle_inner_product_rms_A2","minimum_metric_eigen_A2","volume_A3",
                       "fixed_periodic_linear_residual","analytic_projected_gradient","analytical_gradient_norm")},
                    "native_value":a["value"],"objective":b["value"],"objective_delta":e,"objective_delta_rel":pe,
                    "min_periodic_delta_A":d,"stage2_speed_ratio":base["stage2_wall_s"]/trial["stage2_wall_s"],
                    "stage12_speed_shared":base["stage1_plus_stage2_shared_wall_s"]/trial["stage1_plus_stage2_shared_wall_s"],
                    "x_max_abs_diff_to_native":trial["x_max_abs_diff_to_native"],
                    "guard_online_distance_error_A":trial["online_vs_native_distance_error_A"]}
                if e>max(1e-6,.01*abs(a["value"])):
                    reasons.append("OBJECTIVE_REGRESSION")
                if d < -max(.03,.05*a["minimum_periodic_A"]):
                    reasons.append("PERIODIC_CONTACT_REGRESSION")
                if has_collision(trial) and not has_collision(base):
                    reasons.append("NEW_RATIO_COLLISION")
                if not trial["converged"] and base["converged"]:
                    reasons.append("LOST_CONVERGENCE")
                if not trial["endpoint_reference_match"] and base["endpoint_reference_match"]:
                    reasons.append("LOST_REFERENCE_MATCH")
                if not trial["native_value_parity"]:
                    reasons.append("NATIVE_OBJECTIVE_PARITY_FAIL")
            else:
                reasons.append("MISSING_ENDPOINT")
            r["quality_failures"]=";".join(reasons)
            out.append(r)
        n=len(out)
        keys=("objective_calls","gradient_calls","iterations","objective","minimum_periodic_A",
              "objective_delta_rel","min_periodic_delta_A","guard_online_distance_error_A","cpu_s",
              "stage2_wall_s","stage2_speed_ratio","stage12_speed_shared")
        stat={k:desc([x[k] for x in out if x.get(k) is not None],rng)
              for k in keys}
        guards=Counter(reason for o in out for reason in o["quality_failures"].split(";") if reason)
        fallback=sum(o["native_fallback_reason"] is not None for o in out)
        sub=defaultdict(list)
        for o in out:
            k=o["hard_stratum"] or f"{(o['n']-1)//5*5+1}-{(o['n']-1)//5*5+5} atoms"
            sub[k].append(o)
        summary[arm]={"n":n,"stats":stat,"quality_failures_by_reason":dict(guards),
             "quality_failed_ids":[o["id"] for o in out if o["quality_failures"]],
             "num_converged":sum(o["converged"] for o in out),
             "num_end_guard_passed":sum(o["guard_pass"] for o in out),
             "num_native_match":sum(o["matched_native"] for o in out),
             "num_ref_match":sum(o["matched_reference"] for o in out),
             "num_native_fallback":fallback,"fallback_rate":fallback/n,"fallback_ci95":cp(fallback,n),
             "fallback_reasons":dict(Counter(o["native_fallback_reason"] for o in out if o["native_fallback_reason"])),
             "event_totals":{k:sum(o.get(k,0) for o in out) for k in
               sorted({key for o in out for key in o if key.startswith("events_")})},
             "subgroups":{k:{"n":len(v),"quality_fails":sum(bool(o["quality_failures"]) for o in v),
                 "fallback_n":sum(o["native_fallback_reason"] is not None for o in v),
                 "matched_ref":sum(o["matched_reference"] for o in v),
                 "stage2_speed":desc([o["stage2_speed_ratio"] for o in v if "stage2_speed_ratio" in o],rng),
                 "stage12_shared_speed":desc([o["stage12_speed_shared"] for o in v if "stage12_speed_shared" in o],rng)}
                for k,v in sub.items()}}
        details+=out
    table(ROOT/"statistics"/f"{name}_per_structure.csv",details)
    return summary


def integrated(name,folder):
    rng=np.random.default_rng(SPEC["seed"])
    data=list(jsonl(folder/"integrated_b0_b5.jsonl"))
    assert len(data)==len(COHORT[name])
    brief=[]
    for r in data:
        row={k:v for k,v in r.items() if k not in ("B0","B5")}
        for tag in ("B0","B5"):
            row.update({tag+"_"+k:v for k,v in r[tag].items() if k in
                ("status","wall_s","cpu_s","native_fallback","objective_native","f_eval")})
        if r["both_handoff"]:
            row["speedup"]=r["B0"]["wall_s"]/r["B5"]["wall_s"]
        brief.append(row)
    table(ROOT/"statistics"/f"{name}_integrated.csv",brief)
    success=[r for r in data if r["both_handoff"]]
    b=np.array([r["B0"]["wall_s"] for r in success])
    t=np.array([r["B5"]["wall_s"] for r in success])
    costs={tag:desc([r[tag]["cpu_s"] for r in success],rng) for tag in ("B0","B5")}
    return {"n":len(data),"both_handoff":len(success),"same_x0":sum(r["same_x0"] for r in data),
            "num_matching":sum(r["match"] for r in data),
            "native_fallback_n":sum(bool(r["B5"].get("native_fallback")) for r in data),
            "cpu_times":costs,"B0_wall_s":desc(b,rng),"B5_wall_s":desc(t,rng),
            "paired_speedup":desc(b/t,rng),"ratio_of_sum":float(b.sum()/t.sum()),
            "wall_delta_paired_s":desc(t-b,rng),"max_worker_rss_kib":max(r["worker_peak_rss_kib"] for r in data)}


def main():
    folders={"validation":ROOT/"calibration","paired_48":ROOT/"paired_48",
             "independent_hard":ROOT/"independent_hard_cases"}
    collect={key:evaluate_one(key,folder) for key,folder in folders.items()}
    collect["integrated"]={key:integrated(key,folder) for key,folder in folders.items() if key!="validation"}
    write_json(ROOT/"statistics/summary.json",collect)


if __name__=="__main__":
    main()

