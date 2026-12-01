"""Six-arm comparison plus independent offline curvature truth at analytical endpoints."""
import argparse
import gzip
import json
import multiprocessing as mp
import os
import time
import traceback

import numpy as np
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Structure
from scipy.stats import beta

from common8 import P8,P7,SPEC,Stage2,context_file,datahash,jsonl,read_json,serial,sources,write_json
from escape8 import limits,baseline
from hvp8 import Face,BranchError
from ncao8 import run
from optimizer import GeometryGuard

SOURCE=None
ARMS=("B0","B1","B2","B3","B4","B5")


def init():
    global SOURCE
    SOURCE=sources()


def geometry(ctx,r,g,reference,original):
    x=r["x"]
    obj=ctx.exact_diagnostics(x)
    q=g.measure(x)
    sm=StructureMatcher(ltol=.2,stol=.3,angle_tol=5)
    a=ctx.structure(x)
    return {"native_f":obj["value"],"periodic_A":obj["minimum_periodic_A"],
            "bond_A":obj["bond_length_rms_A"],"angle_deg":obj["angle_rms_degrees"],
            "angle_ip_A2":obj["angle_inner_product_rms_A2"],"metric_lambda_min":obj["minimum_metric_eigen_A2"],
            "gradient_norm":obj["analytical_gradient_norm"],"projected_grad_inf":obj["analytic_projected_gradient"],
            "periodic_linear_residual":obj["fixed_periodic_linear_residual"],"volume_A3":obj["volume_A3"],
            "guard_pass":g.endpoint_valid(q),"contact_norm":q["ratio"],
            "reference_match":bool(sm.fit(reference,a)),"native_match":bool(sm.fit(original,a)),
            "x_diff_native_inf":float(np.max(np.abs(x-ctx.data["end"]))),"endpoint":a.as_dict()}


def truth(ctx,x):
    c=Face(ctx,x)
    started=time.perf_counter()
    if not c.dim:
        return {"state":"NO_FREE_FACE","n_free":0,"HVP":0,"wall_s":time.perf_counter()-started}
    try:
        H=c.dense()
        ev=np.linalg.eigvalsh(H)
        roundoff=32*np.finfo(float).eps*max(1.,abs(ctx.value(x)))/(SPEC["direction"]["hvp_step_normalized"]**2)
        floor=max(1e-6,roundoff)
        state="INCONCLUSIVE_HESSIAN_SCALE" if floor>max(1.,np.linalg.norm(H,ord=2)) else "OK"
        return {"state":state,"n_free":c.dim,"lambda_min":float(ev[0]),"threshold":floor,
                "negative":bool(ev[0]<-floor) if state=="OK" else None,
                "HVP":c.counts["HVP"],"wall_s":time.perf_counter()-started}
    except BranchError as ex:
        return {"state":"UNVERIFIED_NATIVE_BRANCH","n_free":c.dim,"detail":str(ex),"HVP":c.counts["HVP"],
                "wall_s":time.perf_counter()-started}


def eval_case(case):
    rid=case["id"]
    row=case["profile"]
    raw=SOURCE[rid]
    base={"id":rid,"n":raw["n"],"system":raw["system"],"formula":raw["formula"],"source_status":row["status"]}
    snapshot=case["input"]
    if snapshot is None:
        return [base|{"arm":arm,"status":"NO_NATIVE_CONTEXT","converged":False} for arm in ARMS],{"id":rid,
                            "native_failure":row.get("exception"),"arms":{}}
    ctx=Stage2(snapshot,raw["SLICES"])
    g=GeometryGuard(ctx,limits())
    ref=Structure.from_str(raw["ref_cif"],fmt="cif",primitive=False)
    original=Structure.from_dict(snapshot["stage2"])
    which=int(rid.split("-")[-1])%len(ARMS)
    solved=[];logged={}
    for arm in ARMS[which:]+ARMS[:which]:
        try:
            t=time.perf_counter();c=time.process_time()
            result,logs=run(ctx,arm,rid,record=False)
            end=time.perf_counter()
            _=ctx.structure(result["x"])
            wall=time.perf_counter()-t
            cpu=time.process_time()-c
            # Observe within the same fitted context in a separate repeat. Full
            # traces do not enter benchmark timing.
            again,detail=run(ctx,arm,rid,record=True)
            assert np.array_equal(result["x"],again["x"])
            direction=None
            if detail and "escape" in detail and detail["escape"].get("rayleigh"):
                direction=detail["escape"]["rayleigh"]["negative"]
            if "trace" in again and isinstance(again["trace"],dict) and again["trace"].get("rayleigh"):
                direction=again["trace"]["rayleigh"]["negative"]
            logged[arm]={"result":again,"details":detail}
            meta={k:result[k] for k in ("counts","converged","task","nit","f")}
            meta={**meta,**geometry(ctx,result,g,ref,original),
                  "solver_wall_s":end-t,"stage2_wall_s":wall,"cpu_s":cpu,"input_id":datahash(ctx.x0),
                  "stage1_shared_s":row["stage1_s"],"stage12_shared_s":wall+row["stage1_s"],
                  "escape_s":result.get("escape_s",0.),"detection_s":result.get("detection_s"),
                  "fallback_reason":result.get("fallback_reason"),"reason":result.get("reason"),
                  "escaped":bool(result.get("accepted",False)),"curvature_detected":direction,
                  "x":result["x"].tolist(),"status":"DONE"}
            if arm=="B1":
                meta["hessian_truth"]=truth(ctx,result["x"])
            solved.append(base|{"arm":arm,"nvar":len(ctx.x0)}|meta)
        except Exception:
            solved.append(base|{"arm":arm,"status":"EXCEPTION","converged":False,
                                "traceback":traceback.format_exc()})
    return solved,{"id":rid,"arms":logged}


def main():
    p=argparse.ArgumentParser();p.add_argument("cohort",choices=("p6_48","p7_40","new_40"))
    args=p.parse_args()
    assert read_json(P8/"hvp/gate.json")["status"]=="PASS"
    assert read_json(P8/"configs/trigger_lock.json")["chosen"]=="analytic_terminal"
    cohort=args.cohort
    folder=P8/("independent_hard_cases" if cohort=="new_40" else "paired_results")
    cases=list(jsonl(context_file(cohort)))
    begin=time.perf_counter()
    with (folder/(cohort+"_arms.jsonl")).open("x") as f,gzip.open(folder/(cohort+"_traces.jsonl.gz"),"xt") as g, \
            mp.get_context("fork").Pool(4,initializer=init) as pool:
        for i,(rows,logs) in enumerate(pool.imap(eval_case,cases,chunksize=1),1):
            for r in rows:
                f.write(json.dumps(r,allow_nan=False,default=serial)+"\n")
            f.flush()
            g.write(json.dumps(logs,allow_nan=False,default=serial)+"\n");g.flush()
            if i%8==0 or i==len(cases):
                print(cohort,i,round(time.perf_counter()-begin,2),flush=True)
if __name__=="__main__":
    main()

