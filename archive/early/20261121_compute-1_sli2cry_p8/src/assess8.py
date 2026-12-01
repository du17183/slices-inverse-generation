"""Compute paired speed and quality, preserving failed inputs and exact denominators."""
import csv
from collections import Counter,defaultdict

import numpy as np
from scipy.stats import beta,binomtest

from common8 import P8,SPEC,csvout,jsonl,read_json,write_json
from escape8 import limits

ARMS=["B0","B1","B2","B3","B4","B5"]
RNG=np.random.default_rng(SPEC["seed"])


def stats(x,boot=True):
    x=np.asarray(x,dtype=float)
    if not len(x):
        return {"n":0}
    vals={"n":len(x),"mean":float(x.mean()),"median":float(np.median(x)), "sd":float(np.std(x,ddof=1)) if len(x)>1 else 0.,
          "sum":float(np.sum(x)),"p95":float(np.quantile(x,.95)),"max":float(np.max(x))}
    if boot:
        # 20,000 structure-level draws. Each x is already paired within structure.
        idx=RNG.integers(0,len(x),(SPEC["decision"]["bootstrap"],len(x)))
        b=x[idx]
        vals["mean_ci95"]=np.quantile(b.mean(1),[.025,.975]).tolist()
        vals["median_ci95"]=np.quantile(np.median(b,axis=1),[.025,.975]).tolist()
    return vals


def exact(k,n):
    return [(float(beta.ppf(.025,k,n-k+1)) if k else 0.),
            (float(beta.ppf(.975,k+1,n-k)) if k<n else 1.)]


def relative_bad(r,b):
    flags=[]
    tol=max(1e-6,.01*abs(b["native_f"]))
    dt=max(.03,.05*b["periodic_A"])
    if r["native_f"]>b["native_f"]+tol:
        flags.append("RAW_OBJECTIVE")
    if r["periodic_A"]<b["periodic_A"]-dt:
        flags.append("MIN_CONTACT")
    if b["contact_norm"]>=limits()["ratio_floor"] and r["contact_norm"]<limits()["ratio_floor"]:
        flags.append("NEW_COLLISION_RATIO")
    if b["converged"] and not r["converged"]:
        flags.append("LOST_SOLVER_CONVERGENCE")
    if b["reference_match"] and not r["reference_match"]:
        flags.append("LOST_REFERENCE_MATCH")
    if b["native_match"] and not r["native_match"]:
        flags.append("LOST_NATIVE_MATCH")
    return flags


def paired_rates(b,c):
    a=np.asarray(b,dtype=int)
    z=np.asarray(c,dtype=int)
    dif=z-a
    plus=int(np.sum(dif>0));minus=int(np.sum(dif<0))
    return {"n":len(dif),"B2":int(a.sum()),"B4":int(z.sum()),"B4_only":plus,"B2_only":minus,
            "B4_minus_B2":stats(dif),
            "mcnemar_exact_p":float(binomtest(plus,plus+minus,.5).pvalue) if plus+minus else 1.}


def evaluate(group,name,folder):
    results=list(jsonl(folder/(name+"_arms.jsonl")))
    identities={r["id"]:r for r in group}
    assert len(results)==6*len(group) and len({(r["id"],r["arm"]) for r in results})==len(results)
    by=defaultdict(dict)
    for r in results:
        by[r["id"]][r["arm"]]=r
    output=[];s={}
    entry={arm:{} for arm in ARMS}
    for arm in ARMS:
        for ident in sorted(identities):
            r=by[ident][arm];b=by[ident]["B0"];a=by[ident]["B1"]
            row={"id":ident,"arm":arm,"status":r["status"],"n":r["n"],"system":r["system"],
                 "subgroup":identities[ident].get("hard_stratum",f"{(r['n']-1)//5*5+1}-{(r['n']-1)//5*5+5}_atoms")}
            if r["status"] not in ("DONE",):
                row["quality_flags"]="NO_ENDPOINT"
            else:
                flags=relative_bad(r,b)
                counts=r["counts"]
                h=a.get("hessian_truth") or {}
                improve=a["native_f"]-r["native_f"]>=max(1e-6,.01*abs(a["native_f"]))
                row|={k:r.get(k) for k in ("nvar","nit","native_f","periodic_A","bond_A",
                        "angle_deg","angle_ip_A2","metric_lambda_min","gradient_norm","projected_grad_inf",
                        "periodic_linear_residual","volume_A3","guard_pass","contact_norm","reference_match",
                        "native_match","x_diff_native_inf","reason","fallback_reason","converged","escaped",
                        "stage2_wall_s","cpu_s","detection_s","escape_s","curvature_detected")}
                row|={"F_total":counts.get("F_analytic",0)+counts.get("F_native_scalar",0),
                      "G_total":counts.get("G_analytic",0)+counts.get("G_native",0),
                      "HVP":counts.get("HVP",0),"Lanczos":counts.get("lanczos_iterations",0),
                      "restarts":counts.get("restart",0),"stage2_speed":b["stage2_wall_s"]/r["stage2_wall_s"],
                      "stage12_shared_speed":b["stage12_shared_s"]/r["stage12_shared_s"],
                      "native_F_change":r["native_f"]-b["native_f"],
                      "analytic_F_change":r["native_f"]-a["native_f"],
                      "periodic_change_A":r["periodic_A"]-b["periodic_A"],
                      "Hessian_truth_state":h.get("state"),"Hessian_truth_negative":h.get("negative"),
                      "Hessian_lambda":h.get("lambda_min"),"quality_flags":";".join(flags),
                      "approved_success":bool(improve and not flags and r["converged"] and r["guard_pass"])}
            output.append(row);entry[arm][ident]=row
        values=list(entry[arm].values())
        avail=[q for q in values if q["status"]=="DONE"]
        neg=[q for q in avail if q["curvature_detected"] is not None and q["Hessian_truth_state"]=="OK"]
        fallback=sum(bool(q.get("fallback_reason")) for q in values)
        n=len(values)
        group_detect=defaultdict(list)
        for r in values:
            group_detect[r["subgroup"]].append(r)
        keys=("stage2_speed","stage12_shared_speed","native_F_change","analytic_F_change","periodic_change_A","F_total","G_total","HVP",
              "Lanczos","detection_s","escape_s","nit","stage2_wall_s","cpu_s","native_f","periodic_A","gradient_norm","bond_A",
              "angle_deg","metric_lambda_min")
        s[arm]={"n":n,"available":len(avail),"quality_failed":{r["id"]:r["quality_flags"]
                    for r in values if r.get("quality_flags") and r["status"]=="DONE"},
            "missing": [r["id"] for r in values if r["status"]!="DONE"],
            "guard_passed":sum(q["guard_pass"] for q in avail),"reference_match":sum(q["reference_match"] for q in avail),
            "native_match":sum(q["native_match"] for q in avail),"converged":sum(q["converged"] for q in avail),
            "escaped":sum(q["escaped"] for q in avail),"approved_success":sum(q["approved_success"] for q in avail),
            "success_ids":[q["id"] for q in avail if q["approved_success"]],
            "fallback":fallback,"fallback_ci95_total":exact(fallback,n),
            "fallback_reasons":dict(Counter(r["fallback_reason"] for r in avail if r["fallback_reason"])),
            "attempt_reasons":dict(Counter(str(r["reason"]) for r in avail)),
            "curvature_truth_rows_valid_overlap":len(neg),
            "detector_missing_at_trusted_negative":[q["id"] for q in avail if q["Hessian_truth_negative"] and q["curvature_detected"] is None],
            "detector":dict(Counter(f"truth_{q['Hessian_truth_negative']}_est_{q['curvature_detected']}" for q in neg)),
            "terminal_reference":dict(Counter((q["Hessian_truth_state"] or "NONE")+":"+str(q["Hessian_truth_negative"]) for q in avail)),
            "metrics":{k:stats([q[k] for q in avail if q.get(k) is not None],boot=k not in
                       ("native_f","gradient_norm","bond_A","angle_deg","metric_lambda_min")) for k in keys},
            "subgroups":{k:{"n":len(v),"n_available":sum(z["status"]=="DONE" for z in v),
                          "quality_fail":sum(bool(z["quality_flags"]) and z["status"]=="DONE" for z in v),
                          "fallback":sum(bool(z.get("fallback_reason")) for z in v),
                          "approved_success":sum(bool(z.get("approved_success")) for z in v),
                          "performance":stats([z["stage2_speed"] for z in v if "stage2_speed" in z])}
                         for k,v in sorted(group_detect.items())}}
    # Each scientific missing case is included in this intent-to-test comparison.
    ordered=sorted(identities)
    s["B4_vs_B2"]=paired_rates([entry["B2"][i].get("approved_success",False) for i in ordered],
                              [entry["B4"][i].get("approved_success",False) for i in ordered])
    csvout(P8/"statistics"/(name+"_paired.csv"),output)
    return s


def rate_integrated(name,folder,n):
    d=list(jsonl(folder/(name+"_integrated.jsonl")))
    assert len(d)==n
    raw=[];states={}
    for r in d:
        row={k:v for k,v in r.items() if k!="arms"}
        for arm,s in r["arms"].items():
            for k,v in s.items():
                if k in ("status","wall_s","cpu_s","fallback","task","nit","escaped","nfev"):
                    row[arm+"_"+k]=v
            if s["status"]=="HANDOFF" and r["arms"]["B0"]["status"]=="HANDOFF":
                row[arm+"_speed"]=r["arms"]["B0"]["wall_s"]/s["wall_s"]
        raw.append(row)
    csvout(P8/"statistics"/(name+"_integrated.csv"),raw)
    for k in d[0]["arms"]:
        v=[r for r in d if r["arms"]["B0"]["status"]==r["arms"][k]["status"]=="HANDOFF"]
        all_good=sum(r["arms"][k]["status"]=="HANDOFF" for r in d)
        cpu=[r["arms"][k]["cpu_s"] for r in d]
        t=[r["arms"][k]["wall_s"] for r in d]
        old=[r["arms"]["B0"]["wall_s"] for r in d]
        states[k]={"n":len(d),"n_paired_handoff":len(v),"n_handoff":all_good,"same_x0":sum(r["same_origin_in_handoff"] for r in v),
                   "native_match":sum(bool(r["matches"][k]) for r in v),
                   "fallback_n":sum(bool(r["arms"][k].get("fallback")) for r in d),
                   "wall_s_all_attempted":stats(t),"cpu_s_all_attempted":stats(cpu),
                   "ratio_sum_all_attempted":sum(old)/sum(t),
                   "stage12_measured_speed":stats([r["arms"]["B0"]["wall_s"]/r["arms"][k]["wall_s"] for r in v])}
    return states


def main():
    from common8 import P7
    old=read_json(P7/"calibration/cohort_manifest.json")
    protocol={"p6_48":(old["paired_48"],P8/"paired_results"),"p7_40":(old["independent_hard"],P8/"paired_results"),
              "new_40":(read_json(P8/"independent_hard_cases/manifest.json"),P8/"independent_hard_cases")}
    out={k:evaluate(g,k,f) for k,(g,f) in protocol.items()}
    out["integrated"]={k:rate_integrated(k,f,len(g)) for k,(g,f) in protocol.items()}
    write_json(P8/"statistics/summary.json",out)
if __name__=="__main__":
    main()

