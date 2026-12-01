"""Run the six P7 arms with one context and a common endpoint monitor."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
import multiprocessing as mp
import time
import traceback

import numpy as np
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Structure

from fit_thresholds import source_rows
from optimizer import GeometryGuard,native_solve,solve_protected
from p7_common import (ROOT,P6,Stage2,bounded_three_point,datahash,delta_metrics,filehash,
                       jsonl,read_json,serial,write_json)

SPEC=read_json(ROOT/"sgal/configs/benchmark.json")
LOCK=ROOT/"calibration/threshold_lock.json"
SOURCE=None
LIMITS=None
ARMS=None


def get_lock():
    lock=read_json(LOCK)
    assert lock["contract_sha256"]==filehash(ROOT/"sgal/configs/benchmark.json")
    assert lock["cohort_sha256"]==filehash(ROOT/"calibration/cohort_manifest.json")
    assert lock["cal_input_sha256"]==filehash(ROOT/"calibration/calibration_contexts.jsonl.gz")
    return lock["fit"]


def select_solver(ctx,arm,limits,record,initial_override=None):
    if arm in ("B0","B1"):
        return native_solve(ctx,"NATIVE_FD" if arm=="B0" else "P6_ANALYTIC",record)
    kind=arm if arm!="B5" else "B4"
    result=solve_protected(ctx,kind,SPEC,limits,record,start=initial_override)
    if arm!="B5" or result["converged"]:
        return result
    reason=result["status"]
    original=native_solve(ctx,"NATIVE_FD",record)
    native_counts=original["counts"].copy()
    total=Counter(original["counts"]);total.update(result["counts"]);total["native_fallback"]=1
    original.update({"counts":dict(total),"fallback_reason":reason,"fallback_native_counts":native_counts,
                     "fallback_native_nit":original["nit"],"protected_nit_before_fallback":result["nit"],
                     "nit":original["nit"]+result["nit"],"protected_counts":result["counts"],
                     "protected_status":result["status"],
                     "protected_iterations":result["iterations"],"protected_objective_calls":result["objective_calls"],
                     "trials":result["trials"],"curvature":result["curvature"]})
    return original


def result_diagnostics(ctx, result, geo, ref, original):
    x=result["x"]
    strict=ctx.exact_diagnostics(x)
    online=geo.measure(x)
    structure=ctx.structure(x)
    m=StructureMatcher(ltol=.2,stol=.3,angle_tol=5)
    native_same=bool(m.fit(original,structure))
    reference_fit=bool(m.fit(ref,structure))
    fit=m.get_rms_dist(original,structure) if native_same else None
    original_value=strict["value"]
    compare=bool(np.isclose(original_value,result["value"],rtol=1e-10,atol=1e-8))
    model_exact_dist=abs(online["d_min_A"]-strict["minimum_periodic_A"])
    return {"diagnostics":strict,"guard_metrics":online,"endpoint_guard_pass":geo.endpoint_valid(online),
            "endpoint_native_match":native_same,"endpoint_reference_match":reference_fit,
            "matcher_rms_vs_profile":list(map(float,fit)) if fit else None,
            "native_value_parity":compare,"online_vs_native_distance_error_A":float(model_exact_dist),
            "x_max_abs_diff_to_native":float(np.max(np.abs(x-ctx.data["end"]))),
            "structure":structure.as_dict()}


def initialize(arm_list):
    global SOURCE,LIMITS,ARMS
    SOURCE=source_rows()
    LIMITS=get_lock()
    ARMS=arm_list


def stamp_rejections(ctx,r,geo):
    # For a skipped runtime geometry check, derive its distance offline. Both
    # values are retained separately, and offline work never enters solver time.
    for item in r["trials"]:
        if item["reason"] is not None and item["minimum_periodic_A"] is None:
            try:
                item["offline_minimum_periodic_A"]=geo.measure(np.asarray(item["x"]))["d_min_A"]
            except (ValueError,np.linalg.LinAlgError,RuntimeError):
                item["offline_minimum_periodic_A"]=None


def work(case):
    ident=case["id"];snapshot=case["input"]; row=case["profile"]
    if snapshot is None:
        return [dict(id=ident,arm=arm,status="MISSING_NATIVE_CONTEXT",converged=False) for arm in ARMS],{}
    source=SOURCE[ident]
    ctx=Stage2(snapshot,source["SLICES"])
    assert hashlib.sha256(source["SLICES"].encode()).hexdigest()==row["sequence_sha256"]
    geo=GeometryGuard(ctx,LIMITS)
    ref=Structure.from_str(source["ref_cif"],fmt="cif",primitive=False)
    original=Structure.from_dict(snapshot["stage2"])
    rotation=int(hashlib.sha256(ident.encode()).hexdigest()[-6:],16)%len(ARMS)
    out=[]
    logs={}
    for arm in ARMS[rotation:]+ARMS[:rotation]:
        try:
            tic=time.perf_counter(); c=time.process_time()
            result=select_solver(ctx,arm,LIMITS,True)
            solver=time.perf_counter()-tic; cpu=time.process_time()-c
            end0=time.perf_counter()
            _=ctx.structure(result["x"])
            end=time.perf_counter()-end0
            stamp_rejections(ctx,result,geo)
            logs[arm]={k:result[k] for k in result if k in (
                "iterations","objective_calls","trials","curvature","protected_iterations","protected_objective_calls")}
            short={k:v for k,v in result.items() if k not in logs[arm]}
            measured=result_diagnostics(ctx,result,geo,ref,original)
            short.update(measured,solver_wall_s=solver,cpu_s=cpu,endpoint_wall_s=end,
                 stage2_wall_s=solver+end,shared_native_stage1_s=row["stage1_s"],x=result["x"].tolist(),
                 stage1_plus_stage2_shared_wall_s=row["stage1_s"]+solver+end)
        except Exception:
            short={"status":"EXCEPTION","converged":False,"traceback":traceback.format_exc()}
        short.update(id=ident,arm=arm,n=source["n"],system=source["system"],formula=source["formula"],
              nvar=int(ctx.x0.size),x0_identity=datahash(ctx.x0),context_identity=datahash(snapshot))
        out.append(short)
    return out,logs


def main():
    pa=argparse.ArgumentParser()
    pa.add_argument("cohort",choices=("validation","paired_48","independent_hard"))
    pa.add_argument("--smoke",action="store_true")
    args=pa.parse_args()
    folder=ROOT/("calibration" if args.cohort=="validation" else ("independent_hard_cases" if args.cohort=="independent_hard" else args.cohort))
    rows=list(jsonl(folder/(args.cohort+"_contexts.jsonl.gz")))
    if args.smoke:
        folder=ROOT/"calibration/smoke";folder.mkdir()
        rows=rows[:2]
    arm_list=SPEC["arms"]
    with (folder/"runs.jsonl").open("x") as f, gzip.open(folder/"trajectory_logs.jsonl.gz","xt") as g, \
         mp.get_context("fork").Pool(4,initializer=initialize,initargs=(arm_list,)) as pool:
        begin=time.perf_counter()
        for j,(results,logs) in enumerate(pool.imap(work,rows,chunksize=1),1):
            for r in results:
                f.write(json.dumps(r,allow_nan=False,default=serial)+"\n")
            f.flush()
            g.write(json.dumps({"id":results[0]["id"],"arms":logs},allow_nan=False,default=serial)+"\n")
            g.flush()
            if j%8==0 or args.smoke or j==len(rows):
                print(j,round(time.perf_counter()-begin,2),flush=True)


if __name__=="__main__":
    main()

