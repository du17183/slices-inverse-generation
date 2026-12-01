"""Measure paired, fresh SLICES front-end to native Stage 3 handoff on CPU."""
import contextlib
import hashlib
import io
import json
import multiprocessing as mp
import time
import traceback

import numpy as np
from pymatgen.analysis.structure_matcher import StructureMatcher
import slices.core as core

from geometry import GeometryObjective
from profile_stage2 import ARCHIVE, ROOT, load_rows, write_row

ORIGINAL = core.fmin_l_bfgs_b
D = None
STATE = {}
ARM = None


def measured_objective(fn):
    def fit(func, start, **kwargs):
        STATE["x0"]=start
        t=time.perf_counter()
        params=kwargs["args"]
        if ARM=="B2":
            geometry=GeometryObjective(params)
            opt=dict(kwargs)
            opt.update(args=(),approx_grad=False)
            value=fn(geometry.analytic,start,**opt)
        elif ARM=="B0":
            value=fn(func,start,**kwargs)
        else:
            raise ValueError(ARM)
        STATE.update(opt_s=time.perf_counter()-t, objective=float(func(value[0],*params)),
                     nit=int(value[2]["nit"]),task=value[2]["task"], f_eval=int(value[2]["funcalls"]))
        return value
    return fit


def reached(st):
    STATE["end"]=st
    STATE["end_t"]=time.perf_counter()
    STATE["cpu_end"]=time.process_time()
    raise RuntimeError("P6 stage handoff")


def init():
    global D
    D=core.SLICES(relax_model="none")
    D.relax=D.relax_large_cell1=D.relax_large_cell2=reached
    core.fmin_l_bfgs_b=measured_objective(ORIGINAL)


def work(job):
    global ARM, STATE
    record,cfg=job
    order=("B0","B2") if int(hashlib.sha256(record["id"].encode()).hexdigest()[-8:],16)%2==0 else ("B2","B0")
    out={}
    for arm in order:
        ARM,STATE=arm,{}
        t=time.perf_counter()
        c=time.process_time()
        np.random.seed(cfg["seed"])
        st=io.StringIO()
        try:
            with contextlib.redirect_stdout(st),contextlib.redirect_stderr(st):
                D.unstable_graph=False
                D.from_SLICES(record["SLICES"],strategy=4,fix_duplicate_edge=True)
                stages,_=D.to_structures()
            assert len(stages)==2 and stages[-1] is STATE.get("end")
            stats=dict(STATE)
            stats["wall_s"]=stats.pop("end_t")-t
            stats["cpu_s"]=stats.pop("cpu_end")-c
            stats["x0"]=stats["x0"].tolist()
            stats["status"]="SOLVER"
            out[arm]=stats
        except Exception:
            out[arm]={"status":"FAILED","exception":traceback.format_exc(),"log":st.getvalue()[-1200:]}
    m=StructureMatcher(ltol=.2,stol=.3,angle_tol=5)
    same_input,matching=None,None
    if all(v["status"]=="SOLVER" for v in out.values()):
        same_input=np.array_equal(out["B0"]["x0"],out["B2"]["x0"])
        matching=bool(m.fit(out["B0"].pop("end"),out["B2"].pop("end")))
    else:
        for row in out.values():
            row.pop("end",None)
    return {"id":record["id"],"seed":cfg["seed"],"order":order,
            "same_x0":bool(same_input),"match":matching,**out}


def main():
    source={r["id"]:r for r in load_rows(ARCHIVE/"cohort.jsonl")}
    conf=[r for r in json.loads((ROOT/"profiling/input_manifest.json").read_text()) if r["prototype"]]
    assert len(conf)==48
    with mp.get_context("fork").Pool(4,initializer=init) as pool, \
            (ROOT/"optimization/integrated_b0_b2.jsonl").open("x") as f:
        t=time.perf_counter()
        for j,row in enumerate(pool.imap(work,[(source[r["id"]],r) for r in conf],chunksize=1),1):
            write_row(f,row)
            if j%12==0:
                print(j,round(time.perf_counter()-t,2),flush=True)


if __name__=="__main__":
    main()

