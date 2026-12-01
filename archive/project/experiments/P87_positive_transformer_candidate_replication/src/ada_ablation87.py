"""Conditional same-supervision ablation, using the original P87 trainer and P86 evaluator."""
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
from pathlib import Path
import math
from shutil import copyfile
import sys
import numpy as np
from common87 import *
from eval87 import command,evaluate,held,state

MODES=("random","fixed")

def trial(seed,variant):
    assert variant in MODES
    return directory(seed)/"ada_ablation"/variant

def setup(s,m):
    src=directory(s)
    d=trial(s,m)
    for k in ("manifests","training","configs/train_runs","logs","runtime"):
        (d/k).mkdir(parents=True,exist_ok=True)
    paths=("configs/devices.json","configs/compute_lock.json","configs/train_runs/AdaMTP.json","manifests/adam_depths.npy",
           "manifests/adam_entropy.json","manifests/input_identity.json",f"manifests/D20000_seed{s}_tape.npy",
           f"manifests/D20000_seed{s}_training_lock.json")
    for name in paths:
        q=d/name
        if not q.exists():
            copyfile(src/name,q)
        assert sha(src/name)==sha(q)

def train(s,variant):
    # Called in a fresh GPU lease, after the P87 identity root is selected.
    d=trial(s,variant)
    core86.OUT=d
    import torch
    import train87_impl
    from matched_aux_masks87 import masks
    source=train87_impl.checked_update
    def wrapped(model,opt,batch):
        if not getattr(model,"warm_only",False) and (current:=getattr(model,"current_depths",None)) is not None:
            lens=np.asarray([len(r["ids"])-1 for r in batch],dtype=np.int64)
            new=masks(current.detach().cpu().numpy(),lens,variant,s,model.step)
            model.current_depths=torch.as_tensor(new,dtype=current.dtype,device=current.device)
        return source(model,opt,batch)
    train87_impl.checked_update=wrapped
    train87_impl.train("AdaMTP")

def run_train(s,variant,cap):
    d=trial(s,variant)
    if (d/"training/AdaMTP/done.json").exists():
        return True
    setup(s,variant)
    card=read(directory(s)/"configs/devices.json")["training_cards"]["AdaMTP"]
    a=command(["src/lease87.py",str(card),str(cap),"diagnostic",str(s),f"ada_train:{variant}"],d/"logs/training.log")
    code=a.wait()
    ok=(code==0 and (d/"training/AdaMTP/done.json").exists())
    dump(d/"runtime/training_receipt.json",dict(status="TRAINED" if ok else "BLOCKED",code=code,card=card,seed=s,masked_control=variant))
    return ok

def case(s,variant,i):
    d=trial(s,variant)/"training/AdaMTP"
    f=d/f"step_{i}.pt"
    a=read(f.with_suffix(".json"))
    card=read(directory(s)/"configs/devices.json")["training_cards"]["AdaMTP"]
    u=a["totals"]
    return dict(method="AdaMTP",path=str(f),sha256=sha(f),step=i,n=20000,training_seed=s,temperature=.9,tokens=u["tokens"],
                exposures=u["exposures"],gpu_event_s=u["gpu_event_s"],card=card,auxiliary_tokens=u["auxiliary_tokens"],validation=a["validation"])

def freeze(s,phase,ck,ro,details):
    d=directory(s)
    f=d/"manifests"/f"{phase}_freeze.sha256"
    if f.exists():
        return
    a=d/"manifests"/f"{phase}_requests.json"
    b=d/phase/"configs/cases.json"
    c=b.with_name("execution_lock.json")
    e=d/phase/"configs/selection.json"
    dump(a,ro)
    dump(b,ck)
    dump(c,dict(requests_per_case=len(ro),roster_sha256=sha(a),cases_sha256=sha(b),mode="C2"))
    dump(e,details)
    for dest in ("reconstruction","runtime","analysis"):
        (d/phase/dest).mkdir(exist_ok=True)
    f.write_text("".join(f"{sha(p)}  {p.relative_to(d)}\n" for p in (a,b,c,e)))

def research(rules):
    if rules["AdaMTP"]["status"]!="GO":
        return dict(status="NOT RUN",reason="AdaMTP did not pass all confirmatory release criteria")
    ledger=read(ROOT/"logs/gpu_budget.json")
    observed=max(q["wall_s"] for q in ledger if q["work"][::2]==["train","AdaMTP"] and q["status"]==0)
    cap=max(300,math.ceil(observed*1.7+55))
    reserved=6*cap+3*(85+10*(LOCK["dev_n"]/20*10+10))+3*(85+2*(LOCK["formal_n"]/20*10+10))+120
    estimate=dict(hold_so_far_s=held(),per_training_cap_s=cap,reserved_s=reserved)
    if held()+reserved>AUTH["max_gpu_seconds"]:
        return dict(status="P88 DRAFT",reason="Six matched runs and paired evaluation do not fit remaining conservative GPU reservations",**estimate)
    receipt=ROOT/"manifests/ada_ablation_execution.json"
    dump(receipt,dict(seed=RUNS,modes=MODES,main_outcomes_sha256=sha(ROOT/"manifests/preliminary_decision.json"),
        protocol="5 paired development snapshots, strict P87 selection and 500 test requests per variant, exact offset counts",
        additional_work="6 trained controls and matching frozen endpoint reused",**estimate))
    state("ADA MATCHED TRAINING")
    def lane(gpu):
        return [(s,m,run_train(s,m,cap)) for s in RUNS if read(directory(s)/"configs/devices.json")["training_cards"]["AdaMTP"]==gpu for m in MODES]
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs=[u for q in pool.map(lane,(0,6)) for u in q]
    finished=[s for s in RUNS if all((s,m,True) in jobs for m in MODES)]
    for s in finished:
        cases={f"{m}-{i:04d}":case(s,m,i) for m in MODES for i in (250,500,1000,1500,1950)}
        freeze(s,"ada_dev",cases,read(directory(s)/"manifests/dev_source_requests.json"),dict(modes=MODES))
    dev=evaluate("ada_dev",finished)
    for s in dev:
        d=directory(s)
        metrics=read(d/"ada_dev/analysis/metrics.json")
        f0=read(d/"dev/analysis/metrics.json")["F0"]["metrics"]["ALIGNN"]
        original=read(d/"ada_dev/configs/cases.json")
        choices={}
        configs={}
        for m in MODES:
            vals=[(0,"F0",f0["joint"])]
            vals.extend((v["step"],k,metrics[k]["metrics"]["ALIGNN"]["joint"]) for k,v in original.items()
                 if k.startswith(m+"-") and metrics[k]["metrics"]["ALIGNN"]["novel"]>=f0["novel"]-5-1e-9)
            best=max(x[2] for x in vals)
            choice=min(x for x in vals if best-x[2]<1-1e-9)
            choices[m]=choice[1]
            if choice[0]:
                configs[choice[1]]=original[choice[1]]
        freeze(s,"ada_test",configs,read(d/"manifests/test_source_requests.json"),choices)
    done=evaluate("ada_test",dev)
    results={}
    for s in dev:
        d=directory(s)
        selected=read(d/"ada_test/configs/selection.json")
        old=read(d/"test/analysis/metrics.json")
        ref=old[read(d/"manifests/test_owners.json")["AdaMTP"]]["metrics"]
        new=read(d/"ada_test/analysis/metrics.json") if s in done else {}
        results[s]=dict()
        for m,k in selected.items():
            q=(old["F0"] if k=="F0" else new.get(k))
            if not q:
                continue
            a=q["metrics"]
            results[s][m]=dict(case=k,variant_ALIGNN=a["ALIGNN"]["joint"],AdaMTP_ALIGNN=ref["ALIGNN"]["joint"],
                Ada_minus_control_ALIGNN=ref["ALIGNN"]["joint"]-a["ALIGNN"]["joint"],
                Ada_minus_control_P0=ref["P0"]["joint"]-a["P0"]["joint"],Ada_minus_control_novel=ref["ALIGNN"]["novel"]-a["ALIGNN"]["novel"])
    complete=len(results)==3 and all(len(q)==2 for q in results.values())
    return dict(status="EVALUATED" if complete else "PARTIAL",training_jobs=jobs,rows=results,**estimate)
