"""Supplement initial equivalent-logit claims with real held-out sequence statistics."""
from pathlib import Path
import math
import torch
from torch.nn import functional as F

from architecture86 import build
from core86 import OUT, METHODS, dump, read, uid
from probability86 import groups

@torch.inference_mode()
def run():
    torch.set_num_threads(3)
    v=Path(read(OUT/"manifests/input_identity.json")["validation_path"])
    rows=sorted(read(v),key=lambda q:uid("initial-probability",q["group"]))[:12]
    data=groups(rows)
    ref=build("MLE").base.eval()
    record={}
    values=[ref(x,prop=p,sym=s)[0] for x,y,p,s,legal,role,miss,eos in data]
    for arm in METHODS:
        m=build(arm).base.eval()
        n=legal_count=0
        dmax=dmean=dnll=pmax=masked_pmax=0.
        for a,(x,y,p,s,legal,_,_,_) in zip(values,data,strict=True):
            b=m(x,prop=p,sym=s)[0]
            keep=y>=0
            yes=keep&legal.any(-1)
            q=(a-b).abs()[keep]
            dmax=max(dmax,float(q.max()))
            dmean+=float(q.sum())
            n+=int(keep.sum())
            dnll+=float(F.cross_entropy(b[keep],y[keep],reduction="sum")-F.cross_entropy(a[keep],y[keep],reduction="sum"))
            pmax=max(pmax,float((a[keep].softmax(-1)-b[keep].softmax(-1)).abs().max()))
            a,b=[z[yes].masked_fill(~legal[yes],-math.inf).softmax(-1) for z in (a,b)]
            legal_count+=int(yes.sum())
            masked_pmax=max(masked_pmax,float((a-b).abs().max()))
        if dmax>5e-5 or pmax>5e-5 or masked_pmax>5e-5:
            raise ArithmeticError((arm,dmax,pmax,masked_pmax))
        record[arm]=dict(precision="FP32 CPU",source_groups=[r["group"] for r in rows],positions=n,
            masked_positions=legal_count,logit_max_abs=dmax,logit_mean_abs=dmean/(n*values[0].shape[-1]),
            nll_diff=dnll/n,full_probability_max_abs=pmax,grammar_probability_max_abs=masked_pmax)
        print("IDENTITY",arm,dmax,masked_pmax,flush=True)
    dump(OUT/"manifests/initial_probability_identity.json",record)

if __name__=="__main__":
    run()
