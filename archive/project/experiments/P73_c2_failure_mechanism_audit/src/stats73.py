"""Paired request-group statistics and intersection-by-stage ledger."""
from collections import Counter, defaultdict
import math
import time

import numpy as np

from common73 import *
from constraints import Grammar
from mask30 import Masks, Prefix

REPS = 4000
SEED = 73327001
WILSON_Z = 1.959963984540054


def wilson(count, total):
    p = count / total
    z = WILSON_Z
    center = (p+z*z/(2*total))/(1+z*z/total)
    half = z*math.sqrt((p*(1-p)+z*z/(4*total))/total)/(1+z*z/total)
    return [max(0., center-half), min(1., center+half)]


def stage_summary(records):
    rows = []
    for arm in ARMS:
        aa = [r for r in records if r["arm"] == arm]
        reject = sum(r["first_failure"] != "PASS" for r in aa)
        hits = Counter(r["first_failure"] for r in aa)
        labels = Counter(tag for r in aa for tag in r["tags"])
        for k in [*STAGES[:-1], "PASS", "UNIQUE", "DUPLICATE"]:
            n = hits[k] if k not in {"UNIQUE", "DUPLICATE"} else sum(
                r["S8"] == {"UNIQUE":"UNIQUE_REPRESENTATIVE", "DUPLICATE":"E3_DUPLICATE"}[k] for r in aa)
            lo, hi = wilson(n, len(aa))
            rows.append(dict(arm=arm, metric_type="PRIMARY_STAGE" if k in STAGES else "OUTPUT",
                        metric=k, count=n, denominator=len(aa), fraction=n/len(aa), wilson_lo=lo, wilson_hi=hi,
                        first_failure_count=n if k in STAGES else None,
                        share_failures=n/reject if k in STAGES else None))
        for k,n in sorted(labels.items()):
            lo,hi=wilson(n,len(aa))
            rows.append(dict(arm=arm, metric_type="SECONDARY_TAG", metric=k, count=n,
                        denominator=len(aa), fraction=n/len(aa), wilson_lo=lo,wilson_hi=hi))
    tabular("reports/P73_failure_stage_statistics.csv",rows)
    return rows


def pair(records):
    g = Grammar(vocabularies()[0])
    masks = Masks(g)
    gens = {r["sample_id"]:r for r in lines(H / "manifests/C0_C2_original_generation.jsonl.gz")}
    rq = defaultdict(dict)
    for r in records:
        rq[r["request_id"]][r["arm"]] = r

    exact = Counter()
    group = defaultdict(list)
    output = []
    for request, obj in rq.items():
        assert set(obj)==set(ARMS)
        a,b=(obj[i] for i in ARMS)
        assert all(a[k] == b[k] for k in ("request_id","group","task","train_seed","sample_seed","system","target"))
        x,y=a["first_failure"]=="PASS",b["first_failure"]=="PASS"
        pair_type={(True,True):"BOTH_OK",(False,True):"C2_ONLY",(True,False):"C0_ONLY",(False,False):"BOTH_FAILED"}[x,y]
        group[a["group"]].append((a,b,pair_type))
        exact[pair_type,a["first_failure"],b["first_failure"]] += 1
        row = dict(request_id=request, group=a["group"], task=a["task"], seed=a["train_seed"],
                   pair_type=pair_type,C0=a["first_failure"], C2=b["first_failure"], C0_status=a["original_status"],
                   C2_status=b["original_status"], C0_reason=a["terminal_reason"], C2_reason=b["terminal_reason"],
                   C0_id=a["sample_id"], C2_id=b["sample_id"])
        if pair_type=="C0_ONLY":
            ga,gb=(gens[z["sample_id"]] for z in (a,b))
            first=next(i for i,(u,v) in enumerate(zip(ga["token_ids"],gb["token_ids"],strict=True)) if u!=v)
            state=Prefix(g)
            for token in gb["token_ids"][:first]:
                state.append(g.itos[token])
            masks_here=masks.allowed_ids(state,WINDOW-first)
            row.update(first_divergence=first, C0_token=g.itos[ga["token_ids"][first]],
                       C2_token=g.itos[gb["token_ids"][first]], C0_token_allowed=ga["token_ids"][first] in masks_here,
                       first_divergence_phase=state.phase, C2_eos=b["first_eos"], C2_terminal_native=b.get("native_reason"),
                       C2_components=b.get("graph_components"))
        output.append(row)
    assert len(output)==1500 and len(group)==135
    tabular("paired_analysis/pairs.csv",output)
    tabular("paired_analysis/stage_cross_table.csv",[
        dict(comparison=k,C0=a,C2=b,requests=n) for (k,a,b),n in sorted(exact.items())])
    return output, group


def bootstrap(group):
    stages = STAGES[:-1]
    fields = ["requests","C0_reasonable","C2_reasonable","BOTH_OK","C2_ONLY","C0_ONLY","BOTH_FAILED",
              *[a+"_"+s for a in ARMS for s in stages]]
    data = []
    strata = defaultdict(list)
    for g,rows in sorted(group.items()):
        block = Counter()
        strata[rows[0][0]["task"],rows[0][0]["train_seed"]].append(len(data))
        for a,b,group_type in rows:
            block.update({"requests":1, group_type:1})
            for r in (a,b):
                k = "reasonable" if r["first_failure"]=="PASS" else r["first_failure"]
                block[r["arm"]+"_"+k] += 1
        data.append([block[k] for k in fields])
    data = np.asarray(data)
    rng = np.random.default_rng(SEED)
    draws = []
    groups = np.zeros((REPS,len(data)),int)
    j0=0
    for block in strata.values():
        groups[:,j0:j0+len(block)] = rng.choice(block, (REPS,len(block)), replace=True)
        j0 += len(block)
    lhs=np.vstack([data.sum(axis=0),data[groups].sum(axis=1)])
    allmetrics={k:lhs[:,j] for j,k in enumerate(fields)}
    n=allmetrics["requests"]
    contrasts={q: allmetrics[q]/n for q in fields[1:]}
    for k in (*stages,"reasonable"):
        contrasts["delta_"+k]=contrasts["C2_"+k]-contrasts["C0_"+k]
    contrasts.update(recovery_given_C0_failed=allmetrics["C2_ONLY"]/(n-allmetrics["C0_reasonable"]),
                     new_failure_given_C0_success=allmetrics["C0_ONLY"]/allmetrics["C0_reasonable"])
    for i in range(REPS):
        draws.append(dict(rep=i,**{k:int(v[i+1]) for k,v in allmetrics.items()},
                   **{k+"_rate":float(v[i+1]) for k,v in contrasts.items()}))
    tabular("statistics/group_bootstrap.csv",draws)
    np.savez_compressed(H/"statistics/bootstrap_groups.npz", ids=np.asarray(sorted(group)), index=groups)
    return {k:dict(point=float(v[0]),low=float(np.quantile(v[1:],.025)),
                   high=float(np.quantile(v[1:],.975))) for k,v in contrasts.items()}


def backend(records):
    """Describe complete-graph downstream evidence without evaluating any structure anew."""
    logs = {r["sample_id"]:r["worker_log"] for r in lines(H/"failure_funnel/failure_logs.jsonl.gz")}
    rows=[]
    graph_rejects=[]
    stage2=[]
    for r in records:
        if r.get("native_replay") is False:
            graph_rejects.append({k:r.get(k) for k in ("sample_id","arm","source","first_eos","native_reason",
                                "native_return_line","graph_nodes","graph_edges","graph_cycle_count",
                                "graph_components","graph_axis_support","native_caught")})
        if r["first_failure"] in {"S5","S6","S7"}:
            log=logs.get(r["sample_id"],"")
            rows.append({k:r.get(k) for k in ("sample_id","arm","first_failure","terminal_reason","graph_components",
                            "graph_nodes","graph_cycle_count","error","relax_converged","rule_volume","rule_no_collision",
                            "worker_log")} | dict(cocycle_warning="could not find a linearly independent cocycle basis" in log,
                                                    collapse_line=next((l for l in log.splitlines() if "cell collapsed to" in l),None)))
        if r["first_failure"] in {"S1","S2","S3","S4"}:
            stage2.append({k:r.get(k) for k in ("sample_id","arm","first_failure","first_eos","token_replay_exclusion",
                   "parser_diagnosis","first_parser_token","parser_token_id","parser_token","native_reason","error")})
    tabular("failure_funnel/reconstruction_signatures.csv",rows)
    tabular("failure_funnel/native_checker_rejects.csv",graph_rejects)
    tabular("failure_funnel/token_and_parser_diagnostics.csv",stage2)
    c2=[r for r in records if r["arm"]=="C2"]
    matched = [r for r in c2 if r["S4"]=="PASS"]
    c2_recon=[r for r in rows if r["arm"]=="C2" and r["first_failure"]=="S5"]
    dim=[r for r in c2_recon if r["terminal_reason"]=="PERIODIC_MATRIX_DIMENSION_MISMATCH"]
    return dict(
        graph_pass=dict(Counter("disconnected" if r["graph_components"]>1 else "connected" for r in matched)),
        c2_R_differences={str(k):v for k,v in Counter((r["graph_components"],r["first_failure"]) for r in matched).items()},
        mismatch=dict(n=len(dim), disconnected=sum(r["graph_components"]>1 for r in dim),
                      cocycle_log=sum(r["cocycle_warning"] for r in dim)),
        noCIF_convergence_unknown=sum(r["relax_converged"] is None for r in c2 if not r["cif"]),
        output_nonconvergence=sum(r["relax_converged"] is False for r in c2),
        output_unknown=sum(r["cif"] is not None and r["relax_converged"] is None for r in c2))
 

def main():
    check_cpu()
    start=time.monotonic()
    r=read(H/"failure_funnel/request_records.json")
    stages=stage_summary(r)
    pairs, groups=pair(r)
    bt=bootstrap(groups)
    recon=backend(r)
    summary=dict(stages=[s for s in stages if s["metric_type"]!="SECONDARY_TAG"],
                 counts=dict(Counter(x["pair_type"] for x in pairs)),
                 bootstrap=bt, reconstruction=recon, seconds=time.monotonic()-start)
    write("statistics/results.json",summary)
    print("Statistics complete",summary["counts"],bt["delta_reasonable"],recon,flush=True)

if __name__=="__main__":
    main()
