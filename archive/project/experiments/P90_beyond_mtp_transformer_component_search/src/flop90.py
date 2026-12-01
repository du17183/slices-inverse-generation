"""Replay the frozen minibatch shapes and derive workload bounds for the expert arms."""
import numpy as np

from common90 import ROOT, D, SEED, dump, read
import core82

EXPERTS=("MLE","SwitchMoE","FineSharedMoE","DenseExperts")

def receipts():
    core82.OUT=ROOT
    tape,identity=core82.tape(20000,SEED)
    m=identity["step"]
    lengths=np.array([len(x["ids"])-1 for x in core82.rows(20000)])
    lens=lengths[tape]
    assert int(lens[:m].sum())==identity["tokens"]==2000000
    n=lens.max(axis=1)+1
    b=tape.shape[1]
    d=512
    h=2048
    v=183
    condition_proj=2*b*(1+7)*d
    attention_linear=8*d*d
    ffn_linear=4*d*h
    projections=b*n*(16*(attention_linear+ffn_linear)+2*(2*d)*d+2*d*v)+condition_proj
    lower=16*4*d*b*(n*(n+1)//2)
    upper=16*4*d*b*n*n
    arms={}
    for arm in EXPERTS:
        extra=0 if arm=="MLE" else 2*2*d*4*b*n
        if arm=="DenseExperts":
            extra=extra+2*3*ffn_linear*b*n
        low=3*(projections+extra+lower)
        high=3*(projections+extra+upper)
        total=lambda x,k:float(x[:k].sum())
        weights=ROOT/"training"/arm
        armdata={}
        for stem in ("tokens","clock60","full120","step_2000"):
            p=weights/f"{stem}.json"
            if p.exists():
                item=read(p)
                step=item["step"]
                armdata[stem]=dict(step=step,main_tokens=item["totals"]["tokens"],minimum_nominal=total(low,step),
                                    full_rectangle_nominal=total(high,step),held_s=item["wall_elapsed_s"])
        arms[arm]=armdata
    out=dict(operands="all padded rows from the frozen tape, plus one condition token per stream. Two FLOPs per MAC",
             excluded="norms, token embedding reads, skip/add/gates, pointwise activation, softmax, stochastic dropout, indexing, padded tile overhead, optimizer",
             assumptions="matmul backward approximated by two same-shape products, lower causal pairs and upper full square; no calibration to executed H20 instructions",
             dense_baseline="two branches, eight blocks each, FFN 512x2048x512",
             arms=arms)
    dump(D/"P90_moe_nominal_flops.json",out)
    return out
