"""Frozen held-out main-Token accuracy for every independently selected model."""
import csv
import math
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from core86 import OUT, read, dump, manifest, sha
from data45 import ROLES, batch
from probability86 import model

@torch.inference_mode()
def evaluate(net, batches):
    count=torch.zeros(len(ROLES),dtype=torch.long)
    correct=count.clone()
    nll=torch.zeros(len(ROLES),dtype=torch.float64)
    for x,y,role,p,s,_ in batches:
        z=net(x,prop=p,sym=s)[0].float()
        targets=y>=0
        assert torch.isfinite(z[targets]).all().item()
        winner=z.argmax(-1).eq(y)
        loss=F.cross_entropy(z.transpose(1,2),y,reduction="none",ignore_index=-100)
        for j in range(len(ROLES)):
            idx=role.eq(j)&targets
            count[j]+=idx.sum()
            correct[j]+=winner[idx].sum()
            nll[j]+=loss[idx].double().sum()
    names=("ALL",*ROLES)
    n=[count.sum().item(),*count.tolist()]
    c=[correct.sum().item(),*correct.tolist()]
    d=[nll.sum().item(),*nll.tolist()]
    return {name:{"n":a,"correct":b,"accuracy":b/a if a else None,"nll":v/a if a else None}
            for name,a,b,v in zip(names,n,c,d,strict=True)}

def run():
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    mark=OUT/"manifests/test_freeze.sha256"
    for _ in range(1440):
        if mark.exists() and mark.stat().st_size:
            break
        state=OUT/"runtime/evaluation_status.txt"
        if state.is_file() and " STOP " in state.read_text():
            raise RuntimeError("Primary evaluation ended before formal case freeze")
        time.sleep(5)
    for line in mark.read_text().splitlines():
        digest,relative=line.split("  ",1)
        assert sha(OUT/relative)==digest
    val=read(OUT/"manifests/input_identity.json")
    f=Path(val["validation_path"])
    assert sha(f)==val["validation_sha256"]
    v=read(f)
    batches=[batch(v[i:i+8]) for i in range(0,len(v),8)]
    sel=read(OUT/"manifests/test_owners.json")["selected"]
    by_sha={}
    summary=[]
    for name,case in sel.items():
        q=manifest("test")[case]
        digest=q["sha256"]
        if digest not in by_sha:
            t=time.monotonic()
            by_sha[digest]=evaluate(model(q),batches)
            print(name,case,by_sha[digest]["ALL"],round(time.monotonic()-t,3),flush=True)
        for role,values in by_sha[digest].items():
            summary.append(dict(method=name,physical_case=case,update=q["step"],role=role,**values))
    dump(OUT/"manifests/validation_accuracy.json",dict(precision="CPU FP32",corpus_sha256=sha(f),results=summary))
    p=OUT/"reports/P86_validation_accuracy.csv"
    tmp=p.with_suffix(".partial")
    with tmp.open("w") as f:
        w=csv.DictWriter(f,list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    tmp.replace(p)

if __name__=="__main__":
    run()
