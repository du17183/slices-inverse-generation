"""Confirm constrained saddle geometry and classify the original cutoff probes."""
import gzip
from collections import Counter

import numpy as np

from p7_common import ROOT,P6,Stage2,jsonl,read_json,write_json


def main():
    s=read_json(ROOT/"root_cause/summary.json")
    data={r["id"]:r["input"] for r in jsonl(P6/"profiling/solver_inputs.jsonl.gz")}
    ctx=Stage2(data["mp-998786"])
    result={}
    for a,d in s["rows"].items():
        x=np.asarray(d[0]["solver_x"])
        free=(x>ctx.lo+1e-7)&(x<ctx.hi-1e-7)
        records=[]
        for h in (1e-4,1e-5,1e-6):
            eps=np.eye(x.size)[free]*h
            H=np.array([(ctx.model.analytic(x+e)[1][free]-ctx.model.analytic(x-e)[1][free])/(2*h) for e in eps]).T
            val,V=np.linalg.eigh((H+H.T)/2)
            direction=np.zeros_like(x); direction[free]=V[:,0]
            sym=np.max(np.abs(H-H.T))
            values=[]
            for step in (1e-3,1e-2,4e-2,1e-1):
                values.append({"step":step, **{
                    tag:float(ctx.value(x+sign*step*direction)) if
                    np.all(x+sign*step*direction>=ctx.lo) and np.all(x+sign*step*direction<=ctx.hi) else None
                    for tag,sign in (("minus",-1),("plus",1))}})
            records.append({"h":h,"eigenvalues":val.tolist(),"max_H_asymmetry":float(sym),
                            "lowest_mode":direction.tolist(),"directional_objective":values})
        result[a]={"free":np.flatnonzero(free).tolist(),"active":np.flatnonzero(~free).tolist(),
                   "tests":records}
    # Trace precision near the start and paths on the original clamp in each side separately.
    ctx=Stage2(data["mp-754178"]); m=ctx.model
    end=ctx.data["end"]; w=ctx.hi-ctx.lo
    branch_checks=[]
    def label(x):
        mt,arcs,pos=ctx.raw_geometry(x)
        un=np.linalg.norm((pos[m.pairs[:,0]]-pos[m.pairs[:,1]])@m.scaled,axis=1)
        diag=np.sum(arcs*(arcs@mt),axis=1)
        return {
            "distance_floor":un<=1e-8,
            "lj_cutoff":np.maximum(un,1e-8)<m.cut,
            "covered_dot_floor":diag<=1e-10,
        },un
    for name,x in (("initial",ctx.x0),("near_native_endpoint",np.clip(end,ctx.lo+.001*w,ctx.hi-.001*w))):
        tags,r=label(x)
        for i in range(len(x)):
            h=3e-7*max(1.,abs(x[i]))
            for sign in (-1,1):
                xx=x.copy();xx[i]+=sign*h
                jj,y=label(xx)
                diff={k:np.flatnonzero(jj[k]!=tags[k]).tolist() for k in tags if np.any(jj[k]!=tags[k])}
                if diff:
                    branch_checks.append({"point":name,"coordinate":i,"sign":sign,"base_min_raw_A":float(r.min()),
                        "trial_min_raw_A":float(y.min()),"base_objective":ctx.value(x),"trial_objective":ctx.value(xx),
                        "below_floor_pairs":np.flatnonzero(tags["distance_floor"]).tolist(),"flips":diff,
                        "covered_floor_contributes":bool(m.kb)})
    write_json(ROOT/"root_cause/saddle_and_cutoff_audit.json",{"tangent_hessian":result,
        "original_P6_clamp_check":branch_checks,"branch_changes":dict(Counter(k for r in branch_checks for k in r["flips"]))})
if __name__=="__main__":
    main()

