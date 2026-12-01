"""Descriptive paired-cluster sensitivity planning for the observed C0 hit counts."""
from collections import Counter,defaultdict
import math

import numpy as np
from scipy.stats import norm

from common37 import RUN,DATA,read,dump


def main():
    marks={}
    for comp in ("K0","K1","K2","K3"):
        a=read(RUN/"evaluation/K4/C0/pair_ready_outcomes.json")
        b=read(RUN/"evaluation"/comp/"C0/pair_ready_outcomes.json")
        pairs=Counter()
        group=defaultdict(list)
        for l,r in zip(a,b,strict=True):
            assert (l["request_id"],l["condition_id"])==(r["request_id"],r["condition_id"])
            m,n=int(l["proxy_hit"]),int(r["proxy_hit"])
            pairs[f"{m}{n}"]+=1
            group[l["condition_id"]].append(m-n)
        assert {len(v) for v in group.values()}=={4}
        s=float(np.std([np.mean(v) for v in group.values()],ddof=1))
        factor=norm.ppf(.975)+norm.ppf(.8)
        marks[comp]=dict(observed_cells={k:pairs[k] for k in ("00","01","10","11")},
            paired_groups=len(group),group_difference_sd=s,
            illustrative_mde={str(n):factor*s/math.sqrt(n/4) for n in (128,300,500,1000)})
    dump(DATA/"proxy_hit_power_sensitivity.json",dict(
        actual="same 32 condition groups, 4 requests per group, paired proxy hit including failures",
        assumption="Normal approximation, same group dispersion and same 4 nested requests, no variance across training seeds",
        interpretation="Pilot sensitivity only, not a sample-size release decision",comparisons=marks))


if __name__=="__main__":
    main()
