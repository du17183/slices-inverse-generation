"""Independent numerical checks on frozen hard structures, stratified by branch."""
import argparse
import math

import numpy as np

from fit_thresholds import source_rows
from optimizer import GeometryGuard
from p7_common import ROOT,Stage2,bounded_three_point,delta_metrics,jsonl,write_json
from assessment import table


def main():
    data=list(jsonl(ROOT/"independent_hard_cases/independent_hard_contexts.jsonl.gz"))
    sources=source_rows()
    rows=[]
    for case in data:
        ident=case["id"]
        if case["input"] is None:
            rows.append({"id":ident,"status":"NO_NATIVE_CONTEXT"})
            continue
        ctx=Stage2(case["input"],sources[ident]["SLICES"])
        m=ctx.model
        guard=GeometryGuard(ctx)
        rng=np.random.default_rng(int(ident.split("-")[-1])+2026112107)
        pert=ctx.lo+(ctx.hi-ctx.lo)*rng.uniform(.2,.8,len(ctx.x0))
        for label,x in ("initial",ctx.x0),("interior",pert):
            f,g=m.analytic(x)
            ref=ctx.value(x)
            def sample(h):
                jumps=set()
                def fref(y):
                    if not np.array_equal(x,y):
                        status=guard.boundary(x,y)
                        if status is not None:
                            jumps.add(status)
                    return ctx.value(y)
                grad=bounded_three_point(fref,x,ctx.lo,ctx.hi,h,base=ref)
                return grad,jumps
            coarse,cflags=sample(3e-6)
            numerical,nflags=sample(3e-7)
            errors=delta_metrics(g,numerical)
            parity=bool(np.isclose(f,ref,rtol=1e-10,atol=1e-8))
            status=("BRANCH_CROSSED" if nflags else "PASS" if parity and errors["relative_l2"]<=2e-4
                    and (errors["cosine"] is None or errors["cosine"]>=.999999) else "FAIL")
            rows.append(dict(id=ident,point=label,status=status,
                             native_f=ref,analytic_f=f,objective_parity=parity,
                             numerical_relative=delta_metrics(coarse,numerical)["relative_l2"],
                             coarse_jumps=";".join(sorted(cflags)),fine_jumps=";".join(sorted(nflags)),**errors))
    table(ROOT/"statistics/independent_gradient.csv",rows)


if __name__=="__main__":
    main()

