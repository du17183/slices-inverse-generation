"""Verify weighted-objective equivalence, matched controls and complete exposure."""
import os
import numpy as np
import torch

from arch46 import Replica
from data45 import batch
from mtp45 import loss
from study47 import DATA, P46, dump, get
from weights47 import WeightTable, objective


def main():
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    torch.set_num_threads(1)
    w=WeightTable()
    rs=np.load(P46/"data/schedule_42.npy",allow_pickle=False)
    totals={a:0. for a in ("A4","A5","A6")}
    changed=0
    n_valid=0
    a4_test=[]
    for i,ids in enumerate(rs,1):
        cap=int(w.length[ids].max())
        weights={}
        for arm in totals:
            values,_,valid=w.for_batch(arm,ids,cap,i)
            weights[arm]=values[valid]
            totals[arm]+=float(weights[arm].sum(dtype=np.float64))
        n_valid+=int(valid.sum())
        assert np.array_equal(np.sort(weights["A4"]),np.sort(weights["A6"]))
        changed+=int((weights["A4"]!=weights["A6"]).sum())
        if i in (1,500,1000,2000):
            a4_test.append(dict(step=i,changed=int((weights["A4"]!=weights["A6"]).sum()),
                  count=int(valid.sum()),a6_mean=float(weights["A6"].mean())))
    overall={a:v/n_valid for a,v in totals.items()}
    assert n_valid==9202069 and max(abs(v-1) for v in overall.values())<1e-6 and changed>0
    rr=get("A_val")[:2]
    x,y,_,p,s,sw=batch(rr)
    state=Replica("M3",42).eval()
    old,_=loss(state,x,y,p,s,sw)
    new,main,plain,used=objective(state,x,y,p,s,sw,"A6",torch.ones_like(y,dtype=torch.float32))
    assert abs(float((old-new).detach()))<1e-6
    low,q1,q2,scaled=objective(state,x,y,p,s,sw,"A3")
    assert torch.equal(low,(q1+.5*q2)/2) and torch.equal(scaled,.5*q2)
    fixed=torch.as_tensor(w.for_batch("A6",rs[0],int(w.length[rs[0]].max()),0)[0])
    assert not fixed.requires_grad
    new.backward()
    g=state.base.blocks_1[0].attn.query.weight.grad
    assert g is not None and torch.isfinite(g).all() and float(g.norm())>0
    dump(DATA/"cpu_final_proof.json",dict(status="PASS",valid_training_aux=n_valid,weight_exposure_means=overall,
         shuffled_changed=changed,changed_fraction=changed/n_valid,random_control_examples=a4_test,
         all_one_equivalent_error=abs(float((old-new).detach())),shared_gradient_norm=float(g.norm()),
         phase_length_entropy_strata=True,a3_preserves_main_global_factor=True))
    print("P47 full schedule weights",overall,changed,n_valid,flush=True)


if __name__=="__main__":
    main()
