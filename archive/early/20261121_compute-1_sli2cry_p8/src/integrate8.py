"""Actually rerun GFN-FF + Stage 2 with the native front-end, CPU only."""
import argparse
import contextlib
import io
import json
import multiprocessing as mp
import resource
import time
import traceback

import numpy as np
from pymatgen.analysis.structure_matcher import StructureMatcher
import slices.core as core

from common8 import P8,P7,Stage2,datahash,read_json,seed_for,serial,sources
from ncao8 import run as solve

NATIVE_FIT=core.fmin_l_bfgs_b
D=None;ARM=None;ITEM=None;RESULT=None;SOURCE=None;ARMS=None


def fit(native_func,start,**opts):
    if ARM=="B0":
        x,f,info=NATIVE_FIT(native_func,start,**opts)
        bounds=np.asarray(opts["bounds"])
        RESULT.update(origin=datahash(np.clip(start,bounds[:,0],bounds[:,1])),
                      nfev=int(info["funcalls"]),nit=int(info["nit"]),fallback=None,task=info["task"])
        return x,f,info
    ctx=Stage2({"start":start,"kwargs":opts},ITEM["SLICES"])
    s,_=solve(ctx,ARM,ITEM["id"])
    RESULT.update(origin=datahash(ctx.x0),counts=s["counts"],nit=s["nit"],fallback=s.get("fallback_reason"),
                  task=s["task"],escaped=s.get("accepted",False))
    return s["x"],s["f"],{"warnflag":int(not s["converged"])}


def reached(x):
    RESULT["geometry"]=x
    RESULT["handoff_wall"]=time.perf_counter()
    RESULT["handoff_cpu"]=time.process_time()
    raise RuntimeError("formal measurement stops at Stage 3 handoff")


def init(arms):
    global D,SOURCE,ARMS
    D=core.SLICES(relax_model="none")
    D.relax=D.relax_large_cell1=D.relax_large_cell2=reached
    core.fmin_l_bfgs_b=fit
    SOURCE=sources()
    ARMS=arms


def work(r):
    global ARM, ITEM, RESULT
    ITEM=SOURCE[r["id"]]
    k=seed_for("order:"+r["id"])%len(ARMS)
    order=ARMS[k:]+ARMS[:k]
    out={};structs={}
    for ARM in order:
        RESULT={}
        t=time.perf_counter();c=time.process_time()
        capt=io.StringIO()
        np.random.seed(r["seed"])
        try:
            with contextlib.redirect_stdout(capt),contextlib.redirect_stderr(capt):
                D.unstable_graph=False
                D.from_SLICES(ITEM["SLICES"],strategy=4,fix_duplicate_edge=True)
                a,_=D.to_structures()
            if len(a)!=2 or a[-1] is not RESULT.get("geometry") or "origin" not in RESULT:
                raise RuntimeError("native Stage 2 handoff missing")
            structs[ARM]=RESULT.pop("geometry")
            out[ARM]={"status":"HANDOFF","wall_s":RESULT.pop("handoff_wall")-t,
                      "cpu_s":RESULT.pop("handoff_cpu")-c,**RESULT}
        except Exception:
            out[ARM]={"status":"FAILED","wall_s":time.perf_counter()-t,
                      "cpu_s":time.process_time()-c,"error":traceback.format_exc(),"log":capt.getvalue()[-1500:]}
    matches={}
    m=StructureMatcher(ltol=.2,stol=.3,angle_tol=5)
    for arm in order:
        matches[arm]=bool(m.fit(structs["B0"],structs[arm])) if "B0" in structs and arm in structs else None
    same = len({out[a]["origin"] for a in out if "origin" in out})<=1
    return {"id":ITEM["id"],"preliminary_status":r.get("historical_status"),"n":r["n"],"order":order,
            "same_origin_in_handoff":same,"matches":matches,
            "worker_peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,"arms":out}


def main():
    p=argparse.ArgumentParser();p.add_argument("cohort",choices=("p6_48","p7_40","new_40"));opt=p.parse_args()
    assert read_json(P8/"hvp/gate.json")["status"]=="PASS"
    assert read_json(P8/"configs/trigger_lock.json")["chosen"]=="analytic_terminal"
    if opt.cohort=="new_40":
        manifest=read_json(P8/"independent_hard_cases/manifest.json")
        arms=["B0","B2","B4","B5"]
        folder=P8/"independent_hard_cases"
    else:
        tag="paired_48" if opt.cohort=="p6_48" else "independent_hard"
        manifest=read_json(P7/"calibration/cohort_manifest.json")[tag]
        arms=["B0","B5"]
        folder=P8/"paired_results"
    start=time.perf_counter()
    with (folder/(opt.cohort+"_integrated.jsonl")).open("x") as f, mp.get_context("fork").Pool(
            4,initializer=init,initargs=(arms,),maxtasksperchild=1) as pool:
        for i,r in enumerate(pool.imap(work,manifest,chunksize=1),1):
            f.write(json.dumps(r,allow_nan=False,default=serial)+"\n");f.flush()
            if i%8==0 or i==len(manifest):
                print(opt.cohort,i,round(time.perf_counter()-start,2),flush=True)
if __name__=="__main__":
    main()

