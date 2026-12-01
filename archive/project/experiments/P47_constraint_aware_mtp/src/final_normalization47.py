"""Seal the fixed denominator and prove invariance of effective auxiliary weights."""
import os
import time

import numpy as np

from arch46 import Replica
from reference47 import causal
from resources47 import device
from study47 import DATA, P46, dump, data
from weights47 import seal, WeightTable


def main():
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    init=time.monotonic()
    seal()
    build=time.monotonic()-init
    baseline=data(DATA/"weight_summary.json")
    assert abs(baseline["effective_exposure_mean"]-1)<1e-6
    assert abs(baseline["static_exposure_mean"]-1)<1e-6
    d=device()
    model=Replica("M0",42).eval().to(d)
    check=causal(model,d)
    matrix=np.load(P46/"data/schedule_42.npy",allow_pickle=False)
    wt=WeightTable()
    per=[]
    for step in (0,1,57,499,998,1000,1500,1999):
        ids=matrix[step]
        T=int(wt.length[ids].max())
        w,_,v=wt.for_batch("A6",ids,T,step)
        p=wt.for_batch("A4",ids,T,step)[0]
        assert np.array_equal(np.sort(w[v]),np.sort(p[v]))
        per.append(dict(step=step,valid=int(v.sum()),shuffle_changed=int((w!=p).sum()),
                        mean=float(w[v].mean()),variance=float(w[v].var())))
    dump(DATA/"normalization_receipt.json",dict(status="PASS",cpu_weight_rebuild_s=build,
            checked_suffixes=check,shuffle_examples=per,pretraining_revision="v2"))
    print("P47 effective-weight causality and distribution PASS",flush=True)


if __name__=="__main__":
    main()
