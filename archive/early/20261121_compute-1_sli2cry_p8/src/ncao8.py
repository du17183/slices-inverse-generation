"""Locked B5 wrapper. Attempt online protection and explicitly account for native fallback."""
from collections import Counter
import time

import numpy as np

from escape8 import baseline,escape,limits
from optimizer import GeometryGuard


def run(ctx,arm,ident,record=False):
    if arm in ("B0","B1"):
        # Same original solver and settings.
        return baseline(ctx,arm,record=record),None
    pre=baseline(ctx,"B1",record=record)
    ret=escape(ctx,pre,arm,ident,record=record)
    t=time.perf_counter()
    if arm=="B5":
        fallback=None
        try:
            g=GeometryGuard(ctx,limits())
            geom=g.measure(ret["x"])
            if not g.endpoint_valid(geom):
                fallback="TERMINAL_GEOMETRY"
        except (ValueError,np.linalg.LinAlgError):
            fallback="INVALID_OUTPUT"
        if not ret["converged"]:
            fallback=fallback or "ANALYTIC_SOLVER_STATUS"
        if not np.isfinite(ret["f"]):
            fallback=fallback or "INVALID_OBJECTIVE"
        if fallback:
            old=baseline(ctx,"B0",record=record)
            c=Counter(old["counts"])
            c.update(ret["counts"])
            c["native_fallback"]+=1
            details={"analytical_terminal":ret,"native_fallback":old}
            return old|{"base_f":ret["base_f"],"counts":dict(c),"fallback_reason":fallback,
                        "escape_s":ret["escape_s"],"detection_s":ret["detection_s"],"accepted":False,
                        "nit":old["nit"]+ret["nit"],"reason":"NATIVE_FALLBACK"}, {"base":pre,**details}
    ret["fallback_reason"]=None
    return ret,{"base":pre,"escape":ret["trace"]}

