"""Freeze all request streams and checkpoint choices without inspecting the test."""
import argparse
import math
from pathlib import Path
import statistics

from common79 import seen_sampling
from common81 import OUT,P79,P80,PLAN,STEPS,arm_size,arms,dump,read,sha,sizes,uid
from data45 import START,START_SHA

PHASES=("dev","test","matched","response")


def make_roster(phase,n):
    assert n%20==0
    occupied=seen_sampling()
    for k in ("dev","test","equal"):
        occupied.update(q["rng"] for q in read(P80/"manifests"/f"{k}_requests.json"))
    for k in PHASES:
        p=OUT/"manifests"/f"{k}_requests.json"
        if p.exists() and k!=phase:
            occupied.update(q["rng"] for q in read(p))
    bench=OUT/"manifests/benchmark.json"
    if bench.exists():
        occupied.add(read(bench)["benchmark_rng"])
    v=sorted(read(P79/"manifests/validation_rows.json"),key=lambda r:uid(phase,"system",r["group"]))
    result=[]
    for b in range(n//20):
        bump=0
        seed=uid(phase,"rng",b,bump)%2**32
        while seed in occupied:
            bump+=1
            seed=uid(phase,"rng",b,bump)%2**32
        occupied.add(seed)
        target=(-1.35,-.65)[b%2] if phase=="response" else -1.
        row_set=b//2 if phase=="response" else b
        for j in range(20):
            r=v[4*row_set+j//5]
            idx=len(result)
            result.append(dict(candidate_id=idx,request_id=f"P81-{phase.upper()}-{idx:04d}",
                batch_id=b,rng=seed,target_system=r["system"],condition={"formation_energy_per_atom":target},
                validation_prompt_source=r["group"],crystal_group=f"P81-{phase}-{b:03d}"))
    return result


def budget():
    b=read(OUT/"manifests/benchmark.json")
    jobs=read(OUT/"logs/gpu_budget.json")
    assert len(jobs)==1 and jobs[0]["status"]==0
    event={a:statistics.median(q["gpu_event_s"] for q in r) for a,r in b["rates"].items()}
    wall={a:statistics.quantiles([q["step_wall_s"] for q in r],n=10)[-1] for a,r in b["rates"].items()}
    clock=min(60,int(.65*min(event.values())*STEPS[-1]//10)*10)
    assert clock>=30
    cape={a:math.ceil(max(wall[a],.085)*STEPS[-1]*1.75+190) for a in arms()}
    g=b["C2_batch"]["timing"]["held_segment_s"]
    reserve=max(g*1.65,4.5)
    n=len(arms())
    panels={"dev":100,"test":500,"matched":100,"response":200}
    count={"dev":1+n*(len(STEPS)-1),"test":2+n,"matched":2*n,"response":2+n}
    possible=sum(count[k]*(panels[k]/20*reserve+8) for k in panels)*1.45+sum(cape.values())+360+jobs[0]["wall_s"]
    if possible>=14400:
        panels["response"]=120
        panels["matched"]=80
        possible=sum(count[k]*(panels[k]/20*reserve+8) for k in panels)*1.45+sum(cape.values())+360+jobs[0]["wall_s"]
    if possible>=14400:
        raise TimeoutError("Reservation incompatible with the primary paired scaling panels")
    ordered=["B1","B2","A1","A2"]
    ordered.extend(a for a in arms() if a not in ordered)
    lock=dict(equal_event_s=clock,event_tolerance=.05,benchmark_sha256=sha(OUT/"manifests/benchmark.json"),
         med_event_s=event,q90_step_wall_s=wall,train_caps=cape,train_order=ordered,n=panels,
         response_targets=[-1.35,-.65],batch20_benchmark_s=g,batch20_reservation_s=reserve,
         upper_forecast_s=possible,cap_s=14400)
    dump(OUT/"configs/compute_lock.json",lock)
    print(lock,flush=True)


def original(t=.9):
    return dict(arm="F1" if t==1.08 else "F0",step=0,temperature=t,sha256=START_SHA,
        path=str(START),n=0,gpu_event_s=0.,tokens=0,exposures=0)


def candidate(arm,stem):
    loc=OUT/"training"/arm
    q=read(loc/(f"resources_{int(stem[5:])}.json" if stem.startswith("step_") else f"{stem}.json"))
    p=loc/f"{stem}.pt"
    return dict(arm=arm,step=q["step"],temperature=.9,sha256=sha(p),path=str(p),n=arm_size(arm),
        gpu_event_s=q["totals"]["gpu_event_s"],tokens=q["totals"]["tokens"],exposures=q["totals"]["exposures"])


def tag(q,code="s"):
    return f"{q['arm']}{code}{q['step']:04d}"


def manifest(phase):
    return read(OUT/phase/"configs/cases.json")


def roster(phase):
    root=OUT/phase/"configs/execution_lock.json"
    p=OUT/"manifests"/f"{phase}_requests.json"
    lock=read(root)
    assert sha(p)==lock["roster_sha256"]
    q=read(p)
    assert len(q)==lock["requests_per_case"]
    return q


def seal(phase,cases):
    n=read(OUT/"configs/compute_lock.json")["n"][phase]
    root=OUT/phase
    rs=OUT/"manifests"/f"{phase}_requests.json"
    assert not rs.exists()
    x=make_roster(phase,n)
    dump(rs,x)
    cfg=root/"configs/cases.json"
    lock=root/"configs/execution_lock.json"
    dump(cfg,cases)
    dump(lock,dict(requests_per_case=n,roster_sha256=sha(rs),cases_sha256=sha(cfg)))
    (root/"reconstruction").mkdir(exist_ok=True)
    (root/"runtime").mkdir(exist_ok=True)
    (OUT/"manifests"/f"{phase}_freeze.sha256").write_text("".join(f"{sha(p)}  {p.relative_to(OUT)}\n" for p in (rs,cfg,lock)))
    print("SEALED",phase,n,len(cases),flush=True)


def development():
    cases={"F0s0000":original()}
    for arm in arms():
        for k in STEPS[1:]:
            c=candidate(arm,f"step_{k}")
            cases[tag(c)]=c
    seal("dev",cases)


def locked_testing():
    file=OUT/"dev/analysis/metrics.json"
    measured=read(file)
    d=manifest("dev")
    base=measured["F0s0000"]["metrics"]["ALIGNN"]["novel"]
    owners={"F0":"F0s0000","F1":"F1s0000"}
    cases={"F0s0000":original(),"F1s0000":original(1.08)}
    detail={}
    winners={}
    for a in arms():
        all_cases=["F0s0000",*[f"{a}s{k:04d}" for k in STEPS[1:]]]
        rows=[]
        for k in all_cases:
            v=measured[k]["metrics"]["ALIGNN"]
            ck=d[k]
            rows.append(dict(key=k,step=ck["step"],joint=v["joint"],novel=v["novel"],
                    time_s=ck["gpu_event_s"],sha256=ck["sha256"],allowed=v["novel"]>=base-5.-1e-9))
        good=max(x["joint"] for x in rows if x["allowed"])
        best=min((x for x in rows if x["allowed"] and good-x["joint"]<1.-1e-9),key=lambda x:(x["time_s"],x["step"]))
        key=best["key"]
        owners[a]=key
        cases[key]=d[key]
        detail[a]=rows
        winners[a]=best
    p=OUT/"manifests/selection.json"
    assert not p.exists()
    dump(p,dict(dev_sha256=sha(file),baseline_novel=base,winners=winners,candidates=detail,chosen_for="maximum common-library ALIGNN joint yield among eligible dev points"))
    p.with_suffix(".sha256").write_text(f"{sha(p)}  {p.relative_to(OUT)}\n")
    dump(OUT/"manifests/test_arms.json",owners)
    seal("test",cases)


def matched():
    cases={}
    owners={}
    for stem in ("tokens","clock"):
        logical={}
        for a in arms():
            c=candidate(a,stem)
            key=tag(c,stem[0])
            cases[key]=c
            logical[a]=key
        owners[stem]=logical
    dump(OUT/"manifests/matched_arms.json",owners)
    seal("matched",cases)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("work",choices=("budget",*PHASES))
    a=p.parse_args().work
    {"budget":budget,"dev":development,"test":locked_testing,"matched":matched,
     "response":lambda:seal("response",manifest("test"))}[a]()
