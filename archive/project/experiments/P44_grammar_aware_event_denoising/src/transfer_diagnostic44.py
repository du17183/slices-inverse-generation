"""Read-only diagnostic for pretraining task specificity and terminal-token transfer."""
import numpy as np
from data44 import *
from stats44 import boot,pair_metric


def load(arm,phase,view):
    return sorted(data(HERE/"runs"/arm/phase/"validation_3"/f"{view}_rows.json"),key=lambda x:x["group"])


def paired(x,y,numerator,denominator,tag):
    assert [r["group"] for r in x]==[r["group"] for r in y]
    a,b=(tuple(np.array([r[k] for r in rset],dtype=float) for k in (numerator,denominator)) for rset in (x,y))
    return pair_metric(a,b,boot(len(x),tag))


def main():
    scores={}
    for arm in ARMS:
        d2=load(arm,"pretrain","M1")
        d3=load(arm,"pretrain","M2")
        train=[]
        for r,s in zip(d2,d3,strict=True):
            assert r["group"]==s["group"] and r["tokens"]==s["tokens"]
            train.append(dict(group=r["group"],nll=r["nll"]+s["nll"],tokens=r["tokens"]+s["tokens"]))
        condition=load(arm,"conditional","conditional_mle")
        for r in condition:r["one"]=1
        scores[arm]=(train,condition)
    receipt={}
    for base in ("M0","M1"):
        x,m=scores["M2"]
        y,b=scores[base]
        mx=[p for p in m if p["length"]>=PLAN["long_token_length"]]
        bx=[p for p in b if p["length"]>=PLAN["long_token_length"]]
        receipt["M2-"+base]=dict(pooled_denoising=paired(x,y,"nll","tokens","explore-pooled"),
            eos=paired(m,b,"eos_nll","one","explore-eos"),
            long_condition_nll=paired(mx,bx,"nll","tokens","explore-long"))
    dump(D/"transfer_diagnostic.json",dict(scope="exploratory, fixed saved validation only",effects=receipt))
    print(receipt,flush=True)

if __name__=="__main__":
    main()
