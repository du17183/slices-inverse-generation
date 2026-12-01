"""Held-out label permutation on the frozen CPU model, with same-prefix role metrics."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os
import time

import numpy as np
import torch
from torch.nn import functional as F

from common97 import *
from data45 import ROLES,batch


@torch.inference_mode()
def calculate(job):
    model_key,c,rosters=job
    torch.set_num_threads(2)
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    start=time.monotonic()
    m=native_model(c)
    out={}
    for split, records in rosters.items():
        results=[]
        for i in range(0,len(records),8):
            rows_=records[i:i+8]
            x,y,roles,p,s,_=batch(rows_)
            swapped=torch.tensor([[r["wrong_energy"]] for r in rows_],dtype=torch.float32)
            z=m(x,prop=p,sym=s)[0].float()
            wrong=m(x,prop=swapped,sym=s)[0].float()
            far_p=torch.tensor([[r["far_energy"]] for r in rows_],dtype=torch.float32)
            far=m(x,prop=far_p,sym=s)[0].float()
            far_loss=F.cross_entropy(far.transpose(1,2),y,ignore_index=-100,reduction="none")
            far_top=far.argmax(-1)
            assert z.shape==wrong.shape and torch.isfinite(z).all() and torch.isfinite(wrong).all()
            loss=F.cross_entropy(z.transpose(1,2),y,ignore_index=-100,reduction="none")
            alt=F.cross_entropy(wrong.transpose(1,2),y,ignore_index=-100,reduction="none")
            top=z.argmax(-1)
            off=wrong.argmax(-1)
            for j,r in enumerate(rows_):
                rec={}
                for label in ["TOTAL",*ROLES]:
                    ok=y[j].ge(0) if label=="TOTAL" else roles[j].eq(ROLES.index(label))
                    rec[label]=dict(tokens=int(ok.sum()),nll_correct=float(loss[j][ok].sum()),
                           nll_wrong=float(alt[j][ok].sum()),hit_correct=int((top[j][ok]==y[j][ok]).sum()),
                           hit_wrong=int((off[j][ok]==y[j][ok]).sum()),
                           top1_changed=int((top[j][ok]!=off[j][ok]).sum()),nll_far=float(far_loss[j][ok].sum()),
                           hit_far=int((far_top[j][ok]==y[j][ok]).sum()))
                results.append(dict(group=r["group"],true_energy=r["energy"],wrong_energy=r["wrong_energy"],far_energy=r["far_energy"],stats=rec))
        out[split]=results
    assert not torch.cuda.is_initialized()
    q=dict(case=model_key,seed=c["training_seed"],arm=c["method"],checkpoint=c["sha256"],
           translation="cycles at half sorted label pool; each real sequence fixed across both conditions",wall_s=time.monotonic()-start,result=out)
    dump(T/"condition_swap"/(model_key+".json"),q)
    print("SWAP",model_key,len(out["validation"]),len(out["test"]),round(q["wall_s"],2),flush=True)
    return q


def roster():
    P79=next(EXP.glob("P79_*"))
    source=P79/"manifests/validation_rows.json"
    train=read(P[81]/"manifests/D20000_rows.json")
    test=P[82]/"manifests/heldout_condition_inputs.json"
    verify(P[82]/"manifests/heldout_condition_inputs.sha256",P[82])
    prepared={"validation":read(source),"test":read(test)}
    train_groups={r["group"] for r in train}
    assert not {r["group"] for r in prepared["validation"]}&{r["group"] for r in prepared["test"]}
    for split,records in prepared.items():
        assert len(records)==238 and all(r["group"] not in train_groups for r in records)
        records.sort(key=lambda r:(r["energy"],r["group"]))
        n=len(records)
        shifted=records[n//2:]+records[:n//2]
        for row,alt in zip(records,shifted,strict=True):
            assert row["group"]!=alt["group"] and row["energy"]!=alt["energy"]
            row.update(wrong_energy=alt["energy"],wrong_source_group=alt["group"],
                       far_energy=max(TARGETS,key=lambda t:abs(t-row["energy"])))
        assert sorted(row["energy"] for row in records)==sorted(row["wrong_energy"] for row in records)
    dump(M/"condition_swap_roster.json",prepared)
    seal(M/"condition_swap_roster.sha256",[M/"condition_swap_roster.json",source,test])
    return prepared


def main():
    verify(M/"formal_requests.sha256")
    source=roster()
    p=read(M/"cases.json")
    with ProcessPoolExecutor(max_workers=6) as pool:
        out=list(pool.map(calculate,[(k,c,source) for k,c in p.items()]))
    flat=[]
    for q in out:
        for split, pack in q["result"].items():
            for tag in ["TOTAL",*ROLES]:
                sub=[row["stats"][tag] for row in pack]
                n=sum(r["tokens"] for r in sub)
                a=sum(r["nll_correct"] for r in sub)/n
                b=sum(r["nll_wrong"] for r in sub)/n
                t=sum(r["hit_correct"] for r in sub)/n
                f=sum(r["hit_wrong"] for r in sub)/n
                changed=sum(r["top1_changed"] for r in sub)/n
                draws=np.random.default_rng(uid("swap-ci",split,tag)).integers(0,len(sub),size=(4000,len(sub)))
                delta=np.asarray([x["nll_wrong"]-x["nll_correct"] for x in sub])
                count=np.asarray([x["tokens"] for x in sub])
                boot=delta[draws].sum(1)/count[draws].sum(1)
                flat.append(dict(seed=q["seed"],arm=q["arm"],split=split,role=tag,structures=len(pack),tokens=n,
                       NLL_correct=a,NLL_wrong=b,delta=b-a,accuracy_correct=t,accuracy_wrong=f,
                       accuracy_delta=t-f,top1_changed=changed,
                       NLL_P82_far=sum(r["nll_far"] for r in sub)/n,accuracy_P82_far=sum(r["hit_far"] for r in sub)/n,structure95=np.quantile(boot,[.025,.975]).tolist()))
    emit(R/"P97_condition_swap.csv",flat)
    dump(M/"condition_swap_done.json",dict(status="PASS",n_cases=len(out),
                   CPU_pool_workers=6,roles=ROLES,total_worker_s=sum(v["wall_s"] for v in out)))


if __name__=="__main__":
    main()
