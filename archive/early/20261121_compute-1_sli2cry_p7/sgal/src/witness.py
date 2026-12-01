"""Run the frozen protection on the archived regression and known nonsmooth fixture."""
import collections
import hashlib
import json
import numpy as np

from evaluate_arms import SPEC,get_lock,select_solver,source_rows
from optimizer import GeometryGuard
from p7_common import ROOT,P6,Stage2,delta_metrics,bounded_three_point,jsonl,read_json,write_json


def main():
    frozen={s["id"]:s["input"] for s in jsonl(P6/"profiling/solver_inputs.jsonl.gz")}
    source=source_rows()
    limits=get_lock()
    root=read_json(ROOT/"root_cause/summary.json")
    assert root["go"]
    test={}
    for case in ("mp-998786","mp-754178"):
        ctx=Stage2(frozen[case],source[case]["SLICES"])
        guard=GeometryGuard(ctx,limits)
        result=[]
        for arm in SPEC["arms"]:
            r=select_solver(ctx,arm,limits,True)
            rz=ctx.exact_diagnostics(r["x"])
            result.append({"variant":arm,**r,"x":r["x"].tolist(),"endpoint":rz})
            print(case,arm,r["status"],r["counts"]["saddle_escape"],r["fallback_reason"],
                  rz["value"],rz["minimum_periodic_A"],flush=True)
        test[case]=result
        if case=="mp-998786":
            initial=np.array(root["rows"]["A1"][0]["solver_x"])
            for arm in ("B2","B3","B4"):
                r=select_solver(ctx,arm,limits,True,initial_override=initial)
                result.append({"variant":"from_archived_saddle_"+arm,**r,"x":r["x"].tolist(),
                               "endpoint":ctx.exact_diagnostics(r["x"])})
                print("archived_saddle",arm,r["status"],r["counts"]["saddle_escape"],r["fallback_reason"],
                       result[-1]["endpoint"]["value"],result[-1]["endpoint"]["minimum_periodic_A"],flush=True)
    write_json(ROOT/"root_cause/safeguard_controls.json",test)


if __name__=="__main__":
    main()

