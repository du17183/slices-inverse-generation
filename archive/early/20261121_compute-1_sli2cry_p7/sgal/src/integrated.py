"""Fresh native front to Stage 3 handoff, B0 vs locked B5."""
import argparse
import contextlib
import gzip
import hashlib
import io
import json
import multiprocessing as mp
import os
import resource
from pathlib import Path
import time
import traceback

import numpy as np
from pymatgen.analysis.structure_matcher import StructureMatcher
import slices.core as core

from evaluate_arms import select_solver,get_lock,source_rows
from p7_common import ROOT,Stage2,read_json,serial,datahash

D=None
LIMIT=None
SOURCES=None
ROW=None
TRACE=None
ARM=None


def patched_fit(_fun,x,**kw):
    global TRACE
    ctx=Stage2({"start":x,"kwargs":kw},ROW["SLICES"]) if ARM=="B5" else None
    if ARM=="B0":
        # No additional prototype cache, change to the native B0, or checkpoint replay.
        x1,f,info=ORIGINAL(_fun,x,**kw)
        TRACE.update(x0_sha256=datahash(np.asarray(np.clip(x,
                    np.asarray(kw["bounds"])[:,0],np.asarray(kw["bounds"])[:,1]))),
                    objective_native=float(f),native_fallback=None,f_eval=int(info["funcalls"]),
                    native_status=info["task"])
        return x1,f,info
    r=select_solver(ctx,"B5",LIMIT,False)
    x1=r["x"]
    TRACE.update(x0_sha256=datahash(ctx.x0),objective_native=ctx.value(x1),
                 native_fallback=r["fallback_reason"],f_eval=r["counts"]["f"],native_status=r["status"])
    return x1,r["value"],{"warnflag":int(not r["converged"])}


def reached(st):
    TRACE["handoff"]=st
    TRACE["got_wall"]=time.perf_counter()
    TRACE["got_cpu"]=time.process_time()
    raise RuntimeError("SGAL integration stops at Stage 3 handoff")


def init():
    global D,ORIGINAL,LIMIT,SOURCES
    D=core.SLICES(relax_model="none")
    D.relax=D.relax_large_cell1=D.relax_large_cell2=reached
    ORIGINAL=core.fmin_l_bfgs_b
    core.fmin_l_bfgs_b=patched_fit
    SOURCES=source_rows()
    LIMIT=get_lock()


def run(entry):
    global TRACE,ROW,ARM
    ROW=SOURCES[entry["id"]]
    order=("B0","B5") if int(hashlib.sha256(ROW["id"].encode()).hexdigest()[-16:],16)%2==0 else ("B5","B0")
    out={}
    geom={}
    for ARM in order:
        TRACE={}
        np.random.seed(entry["seed"])
        capture=io.StringIO()
        start=time.perf_counter()
        cpu=time.process_time()
        try:
            with contextlib.redirect_stdout(capture),contextlib.redirect_stderr(capture):
                D.unstable_graph=False
                D.from_SLICES(ROW["SLICES"],strategy=4,fix_duplicate_edge=True)
                points,_=D.to_structures()
            if len(points)!=2 or points[-1] is not TRACE.get("handoff") or "x0_sha256" not in TRACE:
                raise ValueError("no native Stage 2 handoff or solver context")
            geom[ARM]=TRACE.pop("handoff")
            out[ARM]=TRACE|{"status":"HANDOFF","wall_s":TRACE.pop("got_wall")-start,
                            "cpu_s":TRACE.pop("got_cpu")-cpu}
            out[ARM].pop("got_wall",None);out[ARM].pop("got_cpu",None)
        except Exception:
            out[ARM]={"status":"FAILED","exception":traceback.format_exc(),"log":capture.getvalue()[-1500:]}
    both=len(geom)==2
    return {"id":ROW["id"],"order":order,"n":entry["n"],"both_handoff":both,
            "same_x0":both and out["B0"]["x0_sha256"]==out["B5"]["x0_sha256"],
            "match":bool(StructureMatcher(ltol=.2,stol=.3,angle_tol=5).fit(geom["B0"],geom["B5"])) if both else False,
            "worker_peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,**out}


def main():
    p=argparse.ArgumentParser();p.add_argument("cohort",choices=("paired_48","independent_hard"))
    a=p.parse_args()
    rows=read_json(ROOT/"calibration/cohort_manifest.json")[a.cohort]
    out=ROOT/("paired_48" if a.cohort=="paired_48" else "independent_hard_cases")
    start=time.perf_counter()
    with (out/"integrated_b0_b5.jsonl").open("x") as f, \
            mp.get_context("fork").Pool(4,initializer=init,maxtasksperchild=1) as pool:
        for i,row in enumerate(pool.imap(run,rows,chunksize=1),1):
            f.write(json.dumps(row,allow_nan=False,default=serial)+"\n")
            f.flush()
            if i%8==0 or i==len(rows):
                print(i,round(time.perf_counter()-start,2),flush=True)


if __name__=="__main__":
    main()

