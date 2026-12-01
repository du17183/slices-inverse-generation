"""Bind physical checkpoints to development, selected and matched-budget panels."""
import argparse
from core86 import *
from data45 import START, START_SHA

def baseline(temp=.9):
    return dict(method="Frozen",path=str(START),sha256=START_SHA,step=0,n=0,training_seed=0,
                temperature=temp,tokens=0,gpu_event_s=0.,exposures=0,card=0 if temp==.9 else 6)

@cache
def candidate(method,stem):
    root=OUT/"training"/method
    x=read(root/f"{stem}.json")
    p=root/f"{stem}.pt"
    u=x["totals"]
    return dict(method=method,path=str(p),sha256=sha(p),step=x["step"],n=20000,training_seed=SEED,
                temperature=.9,tokens=u["tokens"],auxiliary_tokens=u["auxiliary_tokens"],gpu_event_s=u["gpu_event_s"],
                exposures=u["exposures"],card=AUTH["training_cards"][method],validation=x["validation"])

def checked(phase):
    tag=OUT/"manifests"/f"{phase}_freeze.sha256"
    if tag.exists():
        for line in tag.read_text().splitlines():
            expected,f=line.split("  ",1)
            assert sha(OUT/f)==expected
        return True
    return False

def write(phase,cases,rows,extra=()):
    root=OUT/phase
    rs=OUT/"manifests"/f"{phase}_requests.json"
    cfg=root/"configs/cases.json"
    lk=cfg.with_name("execution_lock.json")
    dump(rs,rows)
    dump(cfg,cases)
    dump(lk,dict(requests_per_case=len(rows),roster_sha256=sha(rs),cases_sha256=sha(cfg),mode="C0" if phase=="c0" else "C2"))
    for name in ("reconstruction","runtime","analysis"):
        (root/name).mkdir(exist_ok=True)
    (OUT/"manifests"/f"{phase}_freeze.sha256").write_text("".join(f"{sha(p)}  {p.relative_to(OUT)}\n" for p in (rs,cfg,lk,*extra)))
    print("SEALED",phase,len(cases),len(rows),flush=True)

def development():
    if checked("dev"):
        return
    plan=read(OUT/"configs/compute_lock.json")
    cases={"F0":baseline()}
    for arm in plan["arms"]:
        d=OUT/"training"/arm
        assert (d/"done.json").exists()
        for step in (250,500,1000,read(d/"done.json")["step"]):
            stem=f"step_{step}"
            if (d/f"{stem}.json").exists():
                cases[f"{arm}-s{step:04d}"]=candidate(arm,stem)
    write("dev",cases,read(OUT/"manifests/dev_source_requests.json"))

def select():
    if checked("test"):
        return
    plan=read(OUT/"configs/compute_lock.json")
    m=read(OUT/"dev/analysis/metrics.json")
    dev=manifest("dev")
    cutoff=m["F0"]["metrics"]["ALIGNN"]["novel"]-5.
    c={"F0":baseline(),"FT":baseline(1.08)}
    owners={"selected":{"Frozen":"F0","FrozenT1.08":"FT"},"tokens":{},"clock":{}}
    sel={}
    if plan.get("use_clock120",False):
        owners["clock120"]={}
    for arm in plan["arms"]:
        ready=[]
        for k,q in dev.items():
            if k=="F0" or q["method"]==arm:
                v=m[k]["metrics"]["ALIGNN"]
                ready.append(dict(key=k,step=q["step"],joint=v["joint"],novel=v["novel"],
                    allowed=v["novel"]>=cutoff-1e-9,sha=q["sha256"],gpu_event_s=q["gpu_event_s"]))
        best=max(x["joint"] for x in ready if x["allowed"])
        choice=min((x for x in ready if x["allowed"] and best-x["joint"]<1.-1e-9),key=lambda x:(x["step"],x["gpu_event_s"]))
        sel[arm]=dict(candidates=ready,selected=choice)
        k=choice["key"]
        owners["selected"][arm]=k
        c[k]=dev[k]
        for stem in ("tokens","clock","clock120"):
            if stem not in owners or not (OUT/"training"/arm/f"{stem}.json").exists():
                continue
            k=f"{arm}-{stem}"
            q=candidate(arm,stem)
            existing=next((t for t,v in c.items() if (v["method"],v["step"],v["temperature"])==(q["method"],q["step"],q["temperature"])),None)
            if existing is None:
                c[k]=q
            owners[stem][arm]=existing or k
    p=OUT/"manifests/selection.json"
    f=OUT/"manifests/test_owners.json"
    dump(p,dict(choices=sel,novel_cutoff=cutoff,dev_metrics_sha256=sha(OUT/"dev/analysis/metrics.json")))
    dump(f,owners)
    write("test",c,read(OUT/"manifests/test_source_requests.json"),(f,p))

def c0():
    if checked("c0"):
        return
    plan=read(OUT/"configs/compute_lock.json")
    n=plan["c0_n"]
    if n==0:
        return
    owners={k:v for k,v in read(OUT/"manifests/test_owners.json")["selected"].items() if k!="FrozenT1.08"}
    true=manifest("test")
    cases={name:true[name] for name in dict.fromkeys(owners.values())}
    f=OUT/"manifests/c0_owners.json"
    dump(f,owners)
    write("c0",cases,roster("test")[:n],(f,))

if __name__=="__main__":
    import sys
    {"dev":development,"test":select,"c0":c0}[sys.argv[1]]()
