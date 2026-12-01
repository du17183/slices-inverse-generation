"""Read current training, evaluation counts, and actual charged time."""
import json
import time
from common87 import *

def info():
    state=ROOT/"runtime/stage.txt"
    ledger=read(ROOT/"logs/gpu_budget.json") if (ROOT/"logs/gpu_budget.json").exists() else []
    panels={}
    train={}
    for s in RUNS:
        d=directory(s)
        train[s]={}
        for m in METHODS:
            n=d/"training"/m
            f=n/"status.txt"
            done=n/"done.json"
            train[s][m]="TRAINED" if done.exists() else f.read_text().strip().split(" ",1)[1] if f.exists() else "WAITING"
        for phase in ("dev","test","budget","c0","diag"):
            manifests=d/phase/"configs"
            if not (manifests/"cases.json").exists():
                continue
            cases=read(manifests/"cases.json")
            l=read(manifests/"execution_lock.json")
            a=panels.setdefault(phase,dict(requests=0,decoded=0,reconstructed=0,predicted=0,statistics=[]))
            a["requests"]+=l["requests_per_case"]*len(cases)
            root=d/phase
            a["decoded"]+=20*len(list((root/"generation").glob("*/block_*.json")))
            a["reconstructed"]+=len(list((root/"reconstruction/results").glob("*/*.json")))
            a["predicted"]+=len(list((root/"evaluators/alignn").glob("*/*.json")))
            if (root/"analysis/cpu_receipt.json").exists():
                a["statistics"].append(s)
    return dict(state=state.read_text().strip() if state.exists() else "WAITING",complete=sum(m=="TRAINED" for q in train.values() for m in q.values()),
        train=train,gpu_h=sum(x.get("wall_s",time.time()-x["wall_start"]) for x in ledger)/3600,
        active={x["card"]:x["work"] for x in ledger if x["status"] is None},panels=panels,sealed=(ROOT/"SHA256SUMS").exists())

if __name__=="__main__":
    print(json.dumps(info(),ensure_ascii=False,indent=2))
