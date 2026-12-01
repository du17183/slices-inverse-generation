"""A capacity/identity gate; the observed pilot outcome direction is not consulted."""
from math import sqrt
import sys

import numpy as np
from scipy.stats import norm

from core113 import *


def main():
    root=D/"pilot"
    a=read(root/"pools.json")
    b=read(root/"eight_group_selection.json")
    g=read(root/"generation_receipt.json")
    lease=read(M/"pilot_lease.json")
    counts=Counter((r["target_id"],r["seed"]) for r in a)
    valid=[r for p in a for r in p["rows"] if r["valid"]]
    coverage=sum(all(r[k] is not None for k in ("P0","eform","gap")) for r in valid)/max(1,len(valid))
    dt=lease["seconds"]
    projected=dt/g["requests"]*(104*3*4*8)*1.35
    by={(r["target"],r["group"]):r for r in b}
    targets=sorted({r["target"] for r in b})
    contrast=np.array([by[t,"G111"]["geometry"]-by[t,"G110"]["geometry"] for t in targets])
    sd=float(contrast.std(ddof=1))
    effect=.0053
    noncentral=effect*sqrt(104)/sd if sd else float("inf")
    power=float(norm.sf(1.96-noncentral)+norm.cdf(-1.96-noncentral))
    ready= bool(g["status"]==lease["status"]=="PASS" and lease["device_released"] and
           g["requests"]==1024 and len(counts)==32 and set(counts.values())=={4} and
           coverage>=.90 and projected+dt<=3600 and len(b)==256 and
           all(m["chunks"][0]["parity"]["max_abs"]<=1e-4 for m in g["timings"]))
    save(M/"pilot_gate.json",dict(status="PASS" if ready else "STOP", measured_GPU_seconds=dt,
         test_GPU_seconds_estimate_with_35pct=projected, available_test_GPU_seconds=3600-dt,
         n_test=104, targets=32, candidates=g["requests"], valid=len(valid), joint_prediction_coverage=coverage,
         pilot_geometry_delta_sd=sd, planned_absolute_effect=effect, normal_approx_power=power,
         min_detectable_80pct_absolute=float((norm.ppf(.975)+norm.ppf(.8))*sd/sqrt(104)),
         uses_outcome_direction=False, seed=9301))
    print(read(M/"pilot_gate.json"),flush=True)
    return ready


if __name__=="__main__":
    raise SystemExit(not main())
