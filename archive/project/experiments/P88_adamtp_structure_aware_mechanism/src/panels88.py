"""Reuse P86 panel writer and P87 independently selected checkpoints."""
import sys

from common88 import *
bind_core()
from panels86 import baseline, checked, write

D=ROOT/"manifests"

def dev():
    if checked("dev"):
        return
    cases={"F0":baseline()}
    trained=[]
    for arm in ARMS:
        root=ROOT/"training"/arm
        if not (root/"done.json").exists():
            continue
        run=read(root/"done.json")
        assert run["total_updates"]==CFG["updates"] and run["seed"]==SEED
        trained.append(arm)
        for j,step in enumerate((250,500,1000,1500,run["step"])):
            p=root/f"step_{step}.pt"
            d=read(root/f"step_{step}.json")
            ti=d["totals"]
            case=f"{arm}-s{step}"
            cases[case]=dict(method=arm,path=str(p),sha256=sha(p),step=step,n=20000,
                             training_seed=SEED,temperature=CFG["temperature"],card=0 if (len(trained)+j)%2 else 6,
                             physical_updates=d["physical_updates"],tokens=ti["tokens"],auxiliary_tokens=ti["auxiliary_tokens"],
                             gpu_event_s=ti["gpu_event_s"],exposures=ti["exposures"],validation=d["validation"])
    assert len(trained)>=1
    blocked={a:dict(exit_code=(ROOT/"runtime"/f"train_{a}.exit").read_text().strip() if (ROOT/"runtime"/f"train_{a}.exit").exists() else None,
                    plan_exit_code=(ROOT/"runtime"/f"plan_{a}.exit").read_text().strip() if (ROOT/"runtime"/f"plan_{a}.exit").exists() else None)
             for a in ARMS if a not in trained}
    receipt=D/"panel_training_admission.json"
    dump(receipt,dict(trained=trained,blocked=blocked))
    write("dev",cases,read(D/"dev_source_requests.json"),(receipt,))

def formal():
    if checked("test"):
        return
    dev=core86.manifest("dev")
    m=read(ROOT/"dev/analysis/metrics.json")
    cutoff=m["F0"]["metrics"]["ALIGNN"]["novel"]-5
    choices={}
    cases={}
    owners={}
    for a in read(D/"panel_training_admission.json")["trained"]:
        ready=[]
        for key,v in dev.items():
            if key=="F0" or v["method"]==a:
                score=m[key]["metrics"]["ALIGNN"]
                ready.append(dict(key=key,step=v["step"],joint=score["joint"],novel=score["novel"],allowed=score["novel"]>=cutoff-1e-9))
        best=max(v["joint"] for v in ready if v["allowed"])
        winner=min((v for v in ready if v["allowed"] and best-v["joint"]<1.-1e-9),key=lambda w:w["step"])
        key=winner["key"]
        choices[a]=dict(step=winner["step"],candidates=ready,selected=winner,pretrained_fallback=key=="F0")
        owners[a]=key
        if key not in cases:
            cases[key]=dev[key]|dict(card=0 if len(cases)%2==0 else 6)
    sel=D/"selection.json"
    own=D/"test_owners.json"
    dump(sel,dict(choices=choices,cutoff=cutoff,dev_metrics_sha256=sha(ROOT/"dev/analysis/metrics.json")))
    dump(own,owners)
    write("test",cases,read(D/"test_source_requests.json"),(sel,own))

if __name__=="__main__":
    {"dev":dev,"test":formal}[sys.argv[1]]()
