"""Preselect disjoint difficult cases and capture original CPU contexts."""
from collections import deque
import gzip
import json
import multiprocessing as mp
import time

import numpy as np
from pymatgen.core import Composition
from pymatgen.core.periodic_table import Element
import slices.core as core
import profile_stage2 as native_capture
from periodic_graph_validator import parse_text

from common8 import P8,P7,P6,P0,SPEC,seed_for,filehash,jsonl,read_json,serial,sources,write_json


def build():
    oldgroups=read_json(P7/"calibration/cohort_manifest.json")
    key=lambda f: Composition(f).reduced_composition.alphabetical_formula
    used={key(r["formula"]) for cohort in oldgroups.values() for r in cohort}
    inp=read_json(P6/"profiling/input_manifest.json")
    native={r["id"]:r for r in jsonl(P6/"profiling/baseline_raw.jsonl")}
    old={r["id"]:r for r in jsonl(P0/"amfr/profiling/full_stage12.jsonl")}
    src=sources()
    values=[]
    cut={int(z):float(v) for z,v,_ in core.LJ_PARAMS_LIST}
    for record in inp:
        chemical=key(record["formula"])
        if chemical in used:
            continue
        ident=record["id"]; oldrow=old[ident]; trace=native[ident]
        if trace["status"]=="BYPASS_NO_COCYCLE":
            continue
        t=oldrow.get("stage1")
        if t:
            lattice=np.asarray(t["lattice"]["matrix"])
            pos=np.asarray([x["abc"] for x in t["sites"]])
            graph=parse_text(src[ident]["SLICES"])
            done={(min(u,v),max(u,v)) for u,v,_ in graph.edges}
            z=[Element(a).Z for a in graph.symbols]
            margin=min((abs(np.linalg.norm((pos[i]-pos[j])@lattice)-cut[z[i]])
                        for i in range(len(z)) for j in range(i+1,len(z)) if (i,j) not in done),default=999.)
            cond=float(np.linalg.cond(lattice))
        else:
            margin=999.;cond=None
        values.append(record|{"chemistry_group":chemical,"stage1_cut_margin_A":margin,"stage1_cell_condition":cond,
              "historical_objective":trace.get("final_objective"),"historical_nit":trace.get("nit"),
              "historical_status":trace["status"],"historical_task":trace.get("task"),
              "not_converged":trace["status"]=="FAILED" or trace.get("warnflag",0)!=0})
    criteria={
       "historical_failure_or_long":lambda r:(-int(r["not_converged"]),-(r["historical_nit"] or -1)),
       "high_coordination":lambda r:(-r["max_degree"],),
       "cell_condition":lambda r:(-(r["stage1_cell_condition"] or -1),),
       "high_residual":lambda r:(-(r["historical_objective"] or -1),),
       "long_optimization":lambda r:(-(r["historical_nit"] or -1),),
       "near_cutoff":lambda r:(r["stage1_cut_margin_A"],)}
    qs={k:deque(sorted(values,key=lambda r:fn(r)+(seed_for(r["id"]),))) for k,fn in criteria.items()}
    out=[]
    while len(out)<SPEC["novel_hard"]:
        for k,q in qs.items():
            if len(out)==SPEC["novel_hard"]:
                break
            while q and q[0]["chemistry_group"] in used:
                q.popleft()
            r=q.popleft()
            used.add(r["chemistry_group"])
            out.append(r|{"hard_stratum":k})
    write_json(P8/"independent_hard_cases/manifest.json",out)
    print("frozen new hard",len(out),"historic failures",sum(r["historical_status"]=="FAILED" for r in out),flush=True)


def capture(job):
    src,row=job
    result,_,data=native_capture.case((src,row|{"prototype":True}))
    return {"id":src["id"],"profile":result,"input":data}


def prepare():
    cases=read_json(P8/"independent_hard_cases/manifest.json")
    src=sources()
    native_capture.init() # old module only initialized, never invokes its file-writing main
    out=P8/"independent_hard_cases/new_contexts.jsonl.gz"
    start=time.perf_counter()
    with gzip.open(out,"xt") as f, mp.get_context("fork").Pool(4,maxtasksperchild=1) as pool:
        for i,x in enumerate(pool.imap(capture,[(src[r["id"]],r) for r in cases],chunksize=1),1):
            f.write(json.dumps(x,allow_nan=False,default=serial)+"\n");f.flush()
            if i%8==0: print(i,x["id"],x["profile"]["status"],round(time.perf_counter()-start,2),flush=True)
    rows=list(jsonl(out))
    write_json(P8/"independent_hard_cases/context_receipt.json",{"n":len(rows),"n_available":sum(x["input"] is not None for x in rows),
                "sha256":filehash(out),"wall_s":time.perf_counter()-start})
if __name__=="__main__":
    import sys
    (build if sys.argv[1]=="manifest" else prepare)()

