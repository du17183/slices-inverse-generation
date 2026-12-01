"""Compare frozen initializers separately from the same-start ablations."""
import gzip
import json
import multiprocessing as mp
import os
from pathlib import Path
import time

import numpy as np
from pymatgen.core import Structure
from pymatgen.analysis.structure_matcher import StructureMatcher

import paired_optimize as po
from geometry import GeometryObjective
from profile_stage2 import ARCHIVE, ROOT, load_rows, dump, write_row

SCALES = None


def exact_scale(x,m,lo,hi):
    if m.kb != 0:
        raise ValueError("closed-form uniform scale only for the native default kb=0")
    _, z, g = m.unpack(x)
    a=m.c+m.t@z
    values=((a@g)[m.i]*a[m.j]).sum(axis=1)
    sq=np.dot(m.w,values*values)
    if sq<=np.finfo(float).tiny:
        return x.copy()
    s=np.dot(m.w,values*m.target)/sq
    d=x[:m.k]
    s=np.clip(s,(lo[:m.k]/d).max(),(hi[:m.k]/d).min())
    proposal=x.copy()
    proposal[:m.k]=d*s
    return np.clip(proposal,lo,hi)


def history_scale(train,exclude):
    groups={n:[] for n in (1,6,11,16)}
    metadata=[]
    for row in train:
        if row["id"] in exclude or row["split"]!="train" or row["status"]!="HANDOFF":
            continue
        first=np.asarray(row["stage1"]["lattice"]["matrix"])
        final=np.asarray(row["stage2"]["lattice"]["matrix"])
        scale=float(np.median(np.sum(final**2,axis=1)/np.sum(first**2,axis=1)))
        group=1+(row["n"]-1)//5*5
        assert scale>0
        groups[group].append(scale)
        metadata.append({"id":row["id"],"n":row["n"],"squared_length_ratio":scale})
    assert not (exclude & {r["id"] for r in metadata})
    return {j:float(np.median(v)) for j,v in groups.items() if v},metadata


def work(sample):
    ident,saved=sample["id"],sample["input"]
    args=po.arguments(saved)
    kwargs=saved["kwargs"]
    n=len(saved["stage2"]["sites"])
    lo,hi=np.asarray(kwargs["bounds"]).T
    x=np.clip(np.asarray(saved["start"]),lo,hi)
    model=GeometryObjective(args)
    m=StructureMatcher(ltol=0.2,stol=0.3,angle_tol=5)
    reference=Structure.from_str(po.REFS[ident]["ref_cif"],fmt="cif",primitive=False)
    expected=Structure.from_dict(saved["stage2"])
    result=[]
    for variant in ("midpoint","historical_scale","fixed_cocycle_exact_scale"):
        started=time.perf_counter()
        v=x.copy()
        if variant=="midpoint":
            v[:model.k]=0.5*(lo[:model.k]+hi[:model.k])
        elif variant=="historical_scale":
            group=1+(n-1)//5*5
            if group not in SCALES:
                result.append({"id":ident, "initializer":variant,"n_atoms":n,
                               "status":"BLOCKED_EMPTY_TRAINING_BIN"})
                continue
            v[:model.k]*=SCALES[group]
            v=np.clip(v,lo,hi)
        else:
            v=exact_scale(v,model,lo,hi)
        setup=time.perf_counter()-started
        end,row,_=po.optimize_arm("B2",v,args,kwargs,model,None)
        final=po.endpoint(end,args)
        result.append({"id":ident, "initializer":variant,"n_atoms":n,
                       "setup_s":setup,"native_initial_objective":po.NATIVE.func(x,*args),
                       "variant_initial_objective":po.NATIVE.func(v,*args),"changed_start":bool(np.any(x!=v)),
                       "endpoint_matches_native":bool(m.fit(expected,final)),
                       "endpoint_matches_reference":bool(m.fit(reference,final)),
                       **po.geom_metrics(final),**row})
    return result


def main():
    global SCALES
    po.init()
    with gzip.open(ROOT/"profiling/solver_inputs.jsonl.gz","rt") as f:
        snap=[json.loads(line) for line in f]
    SCALES,metadata=history_scale(load_rows(ARCHIVE/"full_stage12.jsonl"),{x["id"] for x in snap})
    out=ROOT/"optimization"
    dump(out/"initialization_training_scales.json",{"medians":SCALES,"train_only":metadata})
    with mp.get_context("fork").Pool(4) as pool,(out/"initialization_raw.jsonl").open("x") as f:
        for i,rows in enumerate(pool.imap(work,snap,chunksize=1),1):
            for row in rows:
                write_row(f,row)
            if i%12==0:
                print(i,flush=True)


if __name__=="__main__":
    main()

