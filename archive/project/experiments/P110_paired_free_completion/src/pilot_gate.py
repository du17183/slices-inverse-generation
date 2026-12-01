"""Admit the frozen formal dataset on engineering and budget only."""
from collections import defaultdict
from io110 import *

def main():
    g=read(D/"pilot/generation_receipt.json")
    geom=read(D/"pilot/geometry_receipt.json")
    prop=read(D/"pilot/property_receipt.json")
    lease=read(M/"pilot_gpu.json")
    plan=read(M/"plan.json")
    records=read(D/"pilot/property_records.json")
    pool=defaultdict(list)
    for q in records:
        pool[q["decode"],str(q["sampling_seed"]),q["view"]].append(q)
    coverage=[]
    for k,rs in sorted(pool.items()):
        good=[r for r in rs if r["geometry"]["valid"]]
        n=len(good)
        rate={z:sum(r["property"][z] is not None for r in good)/n if n else None for z in ("eform","gap")}
        coverage.append(dict(arm=list(k),requests=len(rs),valid=n,coverage=rate,
                             pass_rate=all(v is None or v>=.9 for v in rate.values()) and (k[0]!="C2" or n>0)))
    planned=plan["pairs"]["test"]["n"]*2*2*(1+len(plan["test_seeds"]))
    factor=planned/len(records)
    gpu=lease["seconds"]*factor*1.5
    cpu=(geom["seconds"]+prop["seconds"])*factor*1.5
    matched=lease["status"]=="PASS" and lease["released"] and g["same_prefix_repeat_bitwise"] and g["teacher_forced_future_steps"]==0 and max(
        q["max_p109_logit_error"] for q in g["resources"])<=1e-4
    ok=matched and len(records)==768 and len(pool)==8 and all(r["requests"]==96 and r["pass_rate"] for r in coverage)
    ok=ok and gpu+lease["seconds"]<=1800
    save(M/"pilot_gate.json",dict(formal_go=ok,prespecified_plan=protocol(),planned_requests=planned,
         projected_gpu_s_with_50pct_margin=gpu,projected_cpu_s_with_50pct_margin=cpu,
         valid_label_coverage_by_arm=coverage,exact_initial_contract=matched,
         reason="frozen engineering, finite predictions and resource contract only; no direction used"))
    print(read(M/"pilot_gate.json"),flush=True)
    return ok
if __name__=="__main__":raise SystemExit(not main())
