"""Audit the single objective-degradation case without selecting it away."""
import gzip
import json
import time

import numpy as np
from scipy.optimize import fmin_l_bfgs_b
from slices.core import SLICES

from geometry import GeometryObjective
from paired_optimize import arguments
from profile_stage2 import ROOT, dump, load_rows

CASE="mp-998786"
slices=SLICES(relax_model="none")

def active(m,x):
    _, z, _=m.unpack(x)
    d=(m.pc+m.pt@z)@m.scaled
    r=(d**2).sum(1)**.5
    return (np.maximum(r,1e-8)<m.cut).tolist(), (r-m.cut).tolist()


def main():
    with gzip.open(ROOT/"profiling/solver_inputs.jsonl.gz","rt") as f:
        snap=next(row["input"] for row in map(json.loads,f) if row["id"]==CASE)
    args=arguments(snap)
    opt=snap["kwargs"]
    x0=np.asarray(snap["start"])
    m=GeometryObjective(args)
    cases={
        "native_value_native_fd": (lambda x:slices.func(x,*args), True),
        "vector_value_native_fd":(m.vector,True),
        "native_value_analytic_gradient":(lambda x:(slices.func(x,*args),m.analytic(x)[1]),False),
        "vector_value_analytic_gradient":(m.analytic,False),
    }
    out=[]
    for case,(func,fd) in cases.items():
        steps=[]
        def cb(x):
            a,margins=active(m,x)
            steps.append({"n":len(steps)+1,"native_loss":float(slices.func(x,*args)),
                          "active_pairs":a,"cutoff_margins_ang":margins,"x":x.tolist()})
        combo=opt | {"args":(),"approx_grad":fd,"callback":cb}
        t=time.perf_counter()
        x,score,diag=fmin_l_bfgs_b(func,x0,**combo)
        elapsed=time.perf_counter()-t
        out.append({"case":case,"wall_s_includes_diagnostic":elapsed,"end_loss":float(slices.func(x,*args)),
                    "steps":steps,"end_active":active(m,x)[0],"task":diag["task"],"nit":diag["nit"]})
    dump(ROOT/"optimization/objective_outlier_diagnostic.json",{"id":CASE,"variants":out})


if __name__=="__main__":
    main()

