"""Freeze stage cases, keeping each seed's independent development and test IDs."""
import sys
from functools import cache
from common87 import *

seed=int(sys.argv[1]) if __name__=="__main__" else None
if seed is not None:
    activate(seed)
from panels86 import baseline,write,checked
from core86 import OUT,SEED,manifest,roster

@cache
def trained():
    return tuple(m for m in METHODS if (OUT/"training"/m/"done.json").exists())

def init_case(t=.9):
    return baseline(t)

@cache
def snapshot(method,stem):
    root=OUT/"training"/method
    meta=read(root/f"{stem}.json")
    f=root/f"{stem}.pt"
    t=meta["totals"]
    card=core86.AUTH["training_cards"][method]
    return dict(method=method,path=str(f),sha256=sha(f),step=meta["step"],n=20000,training_seed=SEED,
                temperature=.9,tokens=t["tokens"],exposures=t["exposures"],gpu_event_s=t["gpu_event_s"],card=card,
                auxiliary_tokens=t["auxiliary_tokens"],validation=meta.get("validation"),
                lease_elapsed_s=meta.get("lease_elapsed_s"),origin=stem)

def dev():
    if checked("dev"):
        return
    cases={"F0":init_case()}
    for m in trained():
        end=read(OUT/"training"/m/"done.json")["step"]
        for i in (250,500,1000,1500,end):
            cases[f"{m}-s{i:04d}"]=snapshot(m,f"step_{i}")
    write("dev",cases,read(OUT/"manifests/dev_source_requests.json"))

def test():
    if checked("test"):
        budget()
        c0()
        return
    dev=manifest("dev")
    metrics=read(OUT/"dev/analysis/metrics.json")
    cutoff=metrics["F0"]["metrics"]["ALIGNN"]["novel"]-5
    picks={}
    cases={"F0":init_case(),"FT":init_case(1.08)}
    owners={"Frozen":"F0","FrozenT1.08":"FT"}
    for m in trained():
        pick=[]
        for k,q in dev.items():
            if k!="F0" and q["method"]!=m:
                continue
            v=metrics[k]["metrics"]["ALIGNN"]
            pick.append(dict(key=k,step=q["step"],joint=v["joint"],novel=v["novel"],allowed=v["novel"]>=cutoff-1e-9))
        top=max(t["joint"] for t in pick if t["allowed"])
        win=min((t for t in pick if t["allowed"] and top-t["joint"]<1-1e-9),key=lambda t:t["step"])
        picks[m]=dict(choices=pick,selected=win)
        owners[m]=win["key"]
        cases[win["key"]]=dev[win["key"]]
    files=OUT/"manifests"
    pick_file=files/"selection.json"
    owner_file=files/"test_owners.json"
    dump(pick_file,dict(choices=picks,novel_cutoff=cutoff,dev_metrics_sha256=sha(OUT/"dev/analysis/metrics.json")))
    dump(owner_file,owners)
    write("test",cases,read(files/"test_source_requests.json"),(owner_file,pick_file))
    budget()
    c0()

def identity(q):
    return q["method"],q["step"],q["temperature"]

def full_snapshot(m,stem):
    root=OUT/"training"/m
    plan=read(root/"done.json")
    limit=plan["full_bounds"][stem]
    if (root/f"{stem}.json").exists():
        q=snapshot(m,stem)
    else:
        available=[]
        for p in sorted(root.glob("*.json")):
            if p.name=="done.json":
                continue
            d=read(p)
            t=d.get("lease_elapsed_s")
            if t is not None and 0<t<=limit and d["step"]>0:
                available.append((d["step"],t,p.stem))
        if plan["full_timing_resumed"]:
            available=[]
        q=snapshot(m,max(available)[-1]) if available else init_case()|dict(lease_elapsed_s=0.)
    nominal=60 if stem.endswith("60") else 120
    allocated=nominal-limit
    actual=q["lease_elapsed_s"]
    assert actual is not None
    return q,dict(allocated_calibration_s=allocated,available_wall_s=max(0,limit),realized_training_hold_s=actual,
              realized_full_s=actual+allocated,overshoot_s=max(0,actual-limit),
              gap_to_target_s=None if limit<0 else limit-actual,
              reached=bool(q["step"] and 0<=limit-actual<=LOCK["full_clock_tolerance_s"]),
              calibration_exceeds_budget=limit<0)

def budget():
    if checked("budget"):
        return
    cases={}
    selected=manifest("test")
    known={identity(q):("test",k) for k,q in selected.items()}
    owners={}
    options={"tokens","clock","clock120","full60","full120","amort60","amort120","shared60","shared120"}
    for stem in sorted(options):
        roots=("AdaMTP",) if stem.startswith(("amort","shared")) else trained()
        owners[stem]={}
        for m in roots:
            if m not in trained():
                continue
            if stem in ("tokens","clock","clock120"):
                if not (OUT/"training"/m/f"{stem}.json").exists():
                    owners[stem][m]=dict(missing="CUDA update landmark not reached")
                    continue
                q=snapshot(m,stem)
                ctl={}
            else:
                q,ctl=full_snapshot(m,stem)
            ident=identity(q)
            if ident not in known:
                key=f"{m}-{stem}"
                known[ident]=("budget",key)
                cases[key]=q
            phase,key=known[ident]
            owners[stem][m]=dict(phase=phase,key=key,snapshot=dict(q),**ctl)
    f=OUT/"manifests/budget_owners.json"
    dump(f,owners)
    write("budget",cases,roster("test")[:LOCK["budget_n"]],(f,))

def c0():
    if checked("c0"):
        return
    o=read(OUT/"manifests/test_owners.json")
    o={m:k for m,k in o.items() if m!="FrozenT1.08"}
    c={k:manifest("test")[k] for k in dict.fromkeys(o.values())}
    f=OUT/"manifests/c0_owners.json"
    dump(f,o)
    write("c0",c,roster("test")[:LOCK["c0_n"]],(f,))

if __name__=="__main__":
    {"dev":dev,"test":test,"budget":budget,"c0":c0}[sys.argv[2]]()
