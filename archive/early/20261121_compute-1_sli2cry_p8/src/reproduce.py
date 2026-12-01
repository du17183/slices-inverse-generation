"""Reproduce the sealed case with independent run logs in P8."""
import csv
import gzip
import json
import os
from pathlib import Path

import numpy as np

from p7_common import ROOT as P7, Stage2, datahash, jsonl, read_json, serial, write_json
from root_cause import capture
from evaluate_arms import get_lock, select_solver, source_rows

P8=Path(os.environ["P8_ROOT"])


def main():
    cfg=read_json(P8/"configs/root.json")
    old=read_json(P7/"root_cause/summary.json")
    ident=cfg["case"]
    item=next(r for r in jsonl(P7/"paired_48/paired_48_contexts.jsonl.gz") if r["id"]==ident)
    assert datahash(item["input"])==old["context_sha256"]
    ctx=Stage2(item["input"],source_rows()[ident]["SLICES"])
    assert datahash(ctx.x0)==old["x0_sha256"]
    rows=[]
    for arm in cfg["arms"]:
        for i in range(cfg["repetitions"]):
            out=capture(ctx,arm)
            xerr=float(np.max(np.abs(np.asarray(out["solver_x"])-old["rows"][arm][i]["solver_x"])))
            rec={"arm":arm,"rep":i+1,"initial_objective":out["initial_solver_f"],
                 "initial_gradient_norm":out["trace"]["gradient_calls"][0]["raw_norm"],
                 "terminal_objective":out["final_native"]["value"],"minimum_periodic_A":out["final_native"]["minimum_periodic_A"],
                 "nit":out["nit"],"F_actual":out["actual_objective_calls"],"G_requests":out["scipy_grad_calls"],
                 "task":out["task"],"x_difference_inf":xerr,"trajectory_sha":datahash(out["trace"]),
                 "LJ_trial_changes":out["FG_active_set_diff_from_initial"],"LJ_accepted_crossings":out["accepted_cutoff_crossings"]}
            # Actual accepted displacement and its normalized direction.
            last=ctx.x0
            for step in out["trace"]["accepted_steps"]:
                x=np.asarray(step["x"]);delta=x-last;norm=np.linalg.norm(delta)
                step["accepted_displacement_direction"]=(delta/norm).tolist() if norm>0 else delta.tolist()
                last=x
            with gzip.open(P8/"root_cause/traces"/f"{arm}_{i+1}.json.gz","xt") as f:
                json.dump(out,f,allow_nan=False,default=serial)
            rows.append(rec)
    with (P8/"root_cause/mp_998786_reproduction.csv").open("x",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    end={k:next(x for x in rows if x["arm"]==k) for k in cfg["arms"]}
    for arm in cfg["arms"]:
        rs=[r for r in rows if r["arm"]==arm]
        assert len({z["trajectory_sha"] for z in rs})==1 and max(z["x_difference_inf"] for z in rs)<=1e-9
        assert all(abs(z["terminal_objective"]-old["rows"][arm][0]["final_native"]["value"])<=1e-8 for z in rs)
    saddle=np.asarray(old["rows"]["A1"][0]["solver_x"])
    repair=select_solver(ctx,"B4",get_lock(),True,initial_override=saddle)
    assert repair["converged"] and repair["counts"]["saddle_escape"]>=1
    # Independent numerical projected Hessian in unscaled free native coordinates.
    i=np.flatnonzero((saddle>ctx.lo+1e-7)&(saddle<ctx.hi-1e-7))
    spectrum=[]
    for h in (1e-4,1e-5,1e-6):
        cols=[(ctx.model.analytic(saddle+h*v)[1][i]-ctx.model.analytic(saddle-h*v)[1][i])/(2*h)
              for v in np.eye(len(saddle))[i]]
        H=np.column_stack(cols);ev,V=np.linalg.eigh((H+H.T)/2)
        d=np.zeros_like(saddle);d[i]=V[:,0]
        assert all(np.all(y>=ctx.lo) and np.all(y<=ctx.hi) for y in (saddle+0.01*d,saddle-0.01*d))
        spectrum.append({"h":h,"min_eigenvalue":float(ev[0]),"direction":d.tolist(),
                        "native F along plus minus":[ctx.value(saddle+.01*d),ctx.value(saddle-.01*d)]})
    recovered=ctx.exact_diagnostics(repair["x"])
    assert max(x["min_eigenvalue"] for x in spectrum)<0 and abs(recovered["value"]-30.5573963928)<1e-6
    write_json(P8/"root_cause/reproduction_receipt.json",{"status":"PASS","repeat":15,"input_sha":datahash(item["input"]),
             "x0_sha":datahash(ctx.x0),"results":end,"strict_free_indices":i.tolist(),"spectrum":spectrum,
             "archived_saddle_escape":recovered})
    with gzip.open(P8/"root_cause/traces/p7_escape_reproduced.json.gz","xt") as f:
        json.dump(repair,f,allow_nan=False,default=serial)
    print(end,recovered["value"],recovered["minimum_periodic_A"],flush=True)


if __name__=="__main__":
    main()

