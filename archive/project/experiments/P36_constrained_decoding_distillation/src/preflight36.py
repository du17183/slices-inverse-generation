"""Lock source checkpoints, cohorts, CPU contracts and offline confidence evidence."""
from collections import defaultdict
import json
import math
import time

import numpy as np
from sklearn.metrics import roc_auc_score
import torch
from torch.nn import functional as F

from common36 import HERE, ROOT, P17, DATA, PLAN, CFG, P27, native, digest, dump, read, rows, group_cohort, requests, csv_out
from common36 import constrained_logp,distill,EOS,STOI,WINDOW,VOCAB,rng_seed
from syntax35 import read_records
from constraints import Grammar,State
from mask30 import Masks
from policy33 import Cursor
from core import path_base,vocab_for
from model24 import load_m1
from infer import filtered
from readout28 import decode_completion


def cpu_gates():
    torch.manual_seed(36)
    g=Grammar(STOI)
    states=State(g),Cursor(g)
    masks=Masks(g)
    batch=[]
    r=read_records("val")
    for row in r:
        for idx in (0,len(row["features"])//3,len(row["features"])-1):
            f=row["features"][idx]
            batch.append((row,idx,f))
    checked=0
    for row,idx,f in batch:
        s=State(g)
        c=Cursor(g)
        for item in row["features"][:idx]:
            s.append(VOCAB[item["id"]])
            c.push(item["id"])
        ref={STOI[x] for x in s.allowed(WINDOW-idx,2)}
        assert set(f["candidates"])==set(masks.allowed_ids(c,WINDOW-idx))==ref
        checked+=1
    z=torch.randn(3,len(VOCAB))
    m=torch.zeros_like(z,dtype=torch.bool)
    m[0,[100,111]]=True
    m[1,[EOS,19,20]]=True
    m[2,EOS]=True
    T=1.7
    lp=constrained_logp(z,m,T)
    assert torch.allclose(lp.exp().sum(-1),torch.ones(3),atol=1e-7)
    assert (lp.exp()[~m]==0).all()
    p=filtered((z/CFG[0]).masked_fill(~m,-torch.inf),*CFG[1:]).softmax(-1)
    assert (p[~m]==0).all() and not torch.equal(p,lp.exp())
    s=z.clone().requires_grad_()
    d=distill(s,lp,T)
    d.sum().backward()
    assert torch.allclose(s.grad,T*(F.softmax(s/T,-1)-lp.exp()),rtol=1e-4,atol=1e-7)
    assert (s.grad[~m]>0).all()
    terms=F.log_softmax(s/T,dim=-1)
    mass=(terms.exp()*m).sum(-1)
    part=terms-torch.log(mass)[:,None]
    q=lp.exp()
    within=(q*(lp.masked_fill(~m,0)-part)).sum(-1)
    err=(d/T**2-(within-mass.log())).abs().max().item()
    assert err<3e-6
    bad=z.clone()
    bad[0,0]=torch.inf
    for a,b in ((bad,m),(z,torch.zeros_like(m))):
        try:
            constrained_logp(a,b,1)
        except ValueError:
            continue
        raise AssertionError("bad teacher input accepted")
    raw=[STOI["Si"],EOS,STOI["Ni"]]+[EOS]*(WINDOW-3)
    assert decode_completion(raw)==("Si",1,"OK")
    return r,dict(gates="PASS",real_mask_positions=checked,kl_factorization_abs_error=err,
                  illegal_gradient="positive",finite_checks=True,sampling_distinct=True,first_eos_replay=True)


def calibration(records):
    ident=HERE.parent/"P35_factorized_structured_head"
    labels={"U":1,"V":2,"tau":3,"EOS":4}
    ways={}
    dataset=[]
    for seed in [PLAN["model_seed"],*PLAN["other_seed_identity_only"]]:
        c=ident/"cache"/str(seed)
        lock=read(c/"receipt.json")
        if digest(ROOT/lock["source"])!=lock["sha256"]:
            raise ValueError("P35 calibration checkpoint mismatch")
        vals=torch.load(c/"val.pt",map_location="cpu",weights_only=True)
        w=torch.load(c/"model_head_and_causality.pt",map_location="cpu",weights_only=True)["weight"]
        items=[]
        for row in records:
            h=vals[row["group"]][0]
            logits=F.linear(h,w)
            L=torch.zeros_like(logits,dtype=torch.bool)
            for t,x in enumerate(row["features"]):
                L[t,x["candidates"]]=True
            logp=constrained_logp(logits,L,PLAN["T_kd"])
            p=logp.exp()
            conf,select=p.max(dim=-1)
            max2=p.topk(2,dim=-1).values
            entropy=-(p*logp.masked_fill(~L,0)).sum(-1)
            gld=torch.tensor([f["id"] for f in row["features"]])
            support=L.sum(-1)
            raw_illegal=(logits.softmax(-1)*~L).sum(-1)
            for i,x in enumerate(row["features"]):
                item=dict(seed=seed,group=row["group"],position=i,
                     role=next((k for k,v in labels.items() if v==x["role"]),"other") if x["id"]!=EOS else "EOS",
                     confidence=float(conf[i]),margin=float(max2[i,0]-max2[i,1]),
                     entropy=float(entropy[i]),correct=int(select[i]==gld[i]),
                     support=int(support[i]),illegal=float(raw_illegal[i]))
                items.append(item)
        # Raw reliability and an independent group-held-out histogram calibration.
        fold=lambda g:rng_seed("calibration",g)%2
        score=lambda n: min(9,int(n*10))
        calibration_probs={}
        for i in range(10):
            fitting=[x["correct"] for x in items if fold(x["group"])==0 and score(x["confidence"])==i]
            calibration_probs[i]=(sum(fitting)+1)/(len(fitting)+2)
        reliability=[]
        for role in ("all","U","V","tau","EOS","other"):
            chosen=[x for x in items if (role=="all" or x["role"]==role) and x["support"]>=2 and fold(x["group"])==1]
            features=("confidence","margin","entropy")
            vals_={k:[x[k] for x in chosen] for k in features}
            gold=[x["correct"] for x in chosen]
            auc={k:(float(roc_auc_score(gold,[(1 if k!="entropy" else -1)*v for v in vals_[k]]))
                    if len(set(gold))==2 else None) for k in features}
            bins=[]
            for b in range(10):
                rr=[x for x in chosen if score(x["confidence"])==b]
                if rr:
                    bins.append(dict(bin=b,count=len(rr),accuracy=float(np.mean([x["correct"] for x in rr])),
                                     confidence=float(np.mean([x["confidence"] for x in rr])),fit=calibration_probs[b]))
            ece=sum(abs(b["accuracy"]-b["confidence"])*b["count"] for b in bins)/len(chosen) if chosen else None
            calibrated_ece=sum(abs(b["accuracy"]-b["fit"])*b["count"] for b in bins)/len(chosen) if chosen else None
            reliability.append(dict(role=role,n=len(chosen),groups=len({x["group"] for x in chosen}),
                  auc=auc,ece=ece,cal_ece=calibrated_ece,bins=bins,
                  mean_confidence=(float(np.mean(vals_["confidence"])) if chosen else None),
                  avg_calibrated_weight=(float(np.mean([calibration_probs[score(x["confidence"])] for x in chosen])) if chosen else None),
                  true_accuracy=(float(np.mean(gold)) if chosen else None)))
        ways[str(seed)]=dict(reliability=reliability,singleton_positions=sum(x["support"]==1 for x in items),
                             heldout_groups=len({x["group"] for x in items if fold(x["group"])==1}))
        dataset.extend(items)
    csv_out(DATA/"adaptive_calibration_tokens.csv",dataset)
    dump(DATA/"adaptive_reliability.json",ways)


def main():
    t=time.monotonic()
    torch.set_num_threads(5)
    val,gates=cpu_gates()
    train=native("train")
    validation=native("val")
    test_rows=rows(P27/"data_manifest/A_test.csv")
    test_ids={r["Group_ID"] for r in test_rows}
    assert len(train)==1847 and len(val)==len(validation)==238 and len(test_ids)==len(test_rows)
    assert not ({r["group"] for r in train}&({r["group"] for r in validation}|test_ids))
    assert not ({r["group"] for r in validation}&test_ids)
    groups=group_cohort(train,PLAN["teacher_conditions"],"train")
    held=group_cohort(validation,PLAN["eval_conditions"],"val")
    dump(DATA/"teacher_requests.json",requests(groups,PLAN["samples_per_condition"],"teacher"))
    dump(DATA/"validation_requests.json",requests(held,PLAN["samples_per_eval_condition"],"validation"))
    files={}
    for seed in [PLAN["model_seed"],*PLAN["other_seed_identity_only"]]:
        folder=P17/"runs/eform"/str(seed)/"M1"
        manifest=read(folder/"training.json")
        assert vocab_for("eform",seed)==STOI and digest(folder/"model.pt")==manifest["weight_sha"]
        files[str(seed)]=dict(checkpoint=str((folder/"model.pt").relative_to(ROOT)),sha256=manifest["weight_sha"],
             config=read(path_base("eform",seed)/"config.yaml"),vocab=vocab_for("eform",seed),
             p17_updates=manifest["steps"],tokenizer="ASCII space split",
             sampling={"temperature":CFG[0],"top_k":CFG[1],"top_p":CFG[2]},
             C2_sha=digest(ROOT/"p15_20261122/src/constraints.py"),
             eos_sha=digest(ROOT/"experiments/P28_fudge_mbr/src/readout28.py"))
    m,_=load_m1("eform",PLAN["model_seed"])
    st=torch.load(ROOT/files[str(PLAN["model_seed"])]["checkpoint"],map_location="cpu",weights_only=True)
    assert all(torch.equal(st[n],p) for n,p in m.state_dict().items())
    dump(DATA/"identities.json",files)
    gates.update(train_groups=len(train),validation_groups=len(val),reserved_test_groups=len(test_ids),
                 design_sha=digest(HERE/"config/design.json"))
    dump(DATA/"cpu_contract.json",gates)
    calibration(val)
    print(f"P36 CPU contracts PASS, calibration complete ({time.monotonic()-t:.2f}s)",flush=True)


if __name__=="__main__":
    main()
