"""Freeze P90 dev, selected, matched-budget and C0 panels with checkpoint identities."""
from functools import cache
import sys

from common90 import *
bind_core()
from panels86 import baseline,checked,write

@cache
def snapshot(arm,stem,index=0):
    d=ROOT/"training"/arm
    path=d/f"{stem}.pt"
    r=read(d/f"{stem}.json")
    t=r["totals"]
    return dict(method=arm,path=str(path),sha256=sha(path),step=r["step"],n=20000,training_seed=SEED,
      temperature=C["temperature"],card=(0 if index%2==0 else 6),tokens=t["tokens"],auxiliary_tokens=t["aux_tokens"],
      gpu_event_s=t["gpu_event_s"],held_s=r.get("wall_elapsed_s"),exposures=t["exposures"],validation=r.get("validation"),origin=stem)

def admit():
    yes=[]
    absent={}
    for a in ARMS:
        path=ROOT/"training"/a/"done.json"
        if path.exists():
            assert read(path)["seed"]==SEED
            yes.append(a)
        else:
            f=ROOT/"runtime"/f"component_{a}.status"
            absent[a]=f.read_text().strip() if f.exists() else "NOT RUN or training incomplete"
    assert {"MLE","K2"} <= set(yes)
    return yes,absent

def dev():
    if checked("dev"):
        return
    eligible,skip=admit()
    cases={"F0":baseline()}
    for arm in eligible:
        initial=arm in ARMS[2:] and read(D/"cpu"/f"{arm}.json")["init_logit_max_abs"]>1e-4
        steps=C["steps"] if initial else C["steps"][1:]
        for step in steps:
            name=f"{arm}-s{step}"
            cases[name]=snapshot(arm,f"step_{step}",len(cases))
    m=D/"training_admission.json"
    dump(m,dict(admitted=eligible,blocked=skip))
    write("dev",cases,read(D/"dev_source_requests.json"),(m,))

def test():
    if checked("test"):
        return
    cases={"F0":baseline(),"FT":baseline(C["comparison_temperature"])}
    owners={"Frozen":"F0","FrozenT1.08":"FT"}
    info=core86.manifest("dev")
    metrics=read(ROOT/"dev/analysis/metrics.json")
    cutoff=metrics["F0"]["metrics"]["ALIGNN"]["novel"]-5
    picks={}
    for arm in read(D/"training_admission.json")["admitted"]:
        rows=[]
        for key,v in info.items():
            if v["method"]!=arm and key!="F0":
                continue
            q=metrics[key]["metrics"]["ALIGNN"]
            rows.append(dict(key=key,step=v["step"],joint=q["joint"],novel=q["novel"],allowed=q["novel"]>=cutoff))
        best=max(z["joint"] for z in rows if z["allowed"])
        chosen=min((z for z in rows if z["allowed"] and best-z["joint"]<1-1e-9),key=lambda z:(z["step"],z["key"]=="F0"))
        name=chosen["key"]
        picks[arm]=dict(candidates=rows,selected=chosen)
        owners[arm]=name
        if name not in cases:
            cases[name]=info[name]|dict(card=0 if len(cases)%2==0 else 6)
    a=D/"test_owners.json"
    b=D/"selection.json"
    dump(a,owners)
    dump(b,dict(choices=picks,novel_cutoff=cutoff,dev_metrics_sha256=sha(ROOT/"dev/analysis/metrics.json")))
    write("test",cases,read(D/"test_source_requests.json"),(a,b))

def budget():
    if checked("budget"):
        return
    selected=core86.manifest("test")
    owners={}
    pool={}
    same={(v["method"],v["step"]):("test",k) for k,v in selected.items() if v["method"]!="Frozen"}
    for mode in ("tokens","clock60","full120"):
        owners[mode]={}
        for arm in read(D/"training_admission.json")["admitted"]:
            p=ROOT/"training"/arm/f"{mode}.json"
            if not p.is_file():
                owners[mode][arm]=dict(reason="real benchmark landmark unavailable")
                continue
            val=snapshot(arm,mode,len(pool))
            k=(arm,val["step"])
            if k not in same:
                key=f"{arm}-{mode}"
                pool[key]=val
                same[k]=("budget",key)
            phase,key=same[k]
            owners[mode][arm]=dict(phase=phase,key=key,checkpoint=val)
    assert pool
    dest=D/"budget_owners.json"
    dump(dest,owners)
    write("budget",pool,core86.roster("test")[:C["budget_n"]],(dest,))

def c0():
    if checked("c0"):
        return
    owners=read(D/"test_owners.json")
    cases={k:v for k,v in core86.manifest("test").items() if k in set(owners.values())}
    write("c0",cases,core86.roster("test")[:C["c0_n"]])

if __name__=="__main__":
    {"dev":dev,"test":test,"budget":budget,"c0":c0}[sys.argv[1]]()
