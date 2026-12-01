"""Balance requests across new domains and seal snapshots before decoding."""
import argparse
import math
import statistics
from pathlib import Path

from common79 import seen_sampling as old_seeds
from common80 import ARMS,OUT,SETTINGS,STEPS,dump,getval,read,sha,uid
from data45 import START,START_SHA

PHASES=("dev","test","equal")
ORDER=("11","12","13","22","21","23","33","31","32")


def make_roster(phase,n):
    used=old_seeds()
    v=sorted(getval(),key=lambda q:uid(phase,"system",q["group"]))
    for k in ("benchmark",*PHASES):
        path=OUT/"manifests"/f"{k}_requests.json"
        if path.exists() and k!=phase:
            used.update(q["rng"] for q in read(path))
    out=[]
    for b in range(n//20):
        bump=0
        r=uid(phase,"draw",b,bump)%2**32
        while r in used:
            bump+=1
            r=uid(phase,"draw",b,bump)%2**32
        used.add(r)
        for j in range(20):
            row=v[4*b+j//5]
            i=len(out)
            out.append(dict(candidate_id=i,request_id=f"P80-{phase.upper()}-{i:04d}",batch_id=b,rng=r,
                 target_system=row["system"],validation_prompt_source=row["group"],
                 crystal_group=f"P80-{phase}-{b:02d}",condition={"formation_energy_per_atom":-1.}))
    assert len(out)==n
    return out


def original(t=.9):
    return dict(arm="F1" if t==1.08 else "F0",step=0,temperature=t,sha256=START_SHA,path=str(START),
                gpu_event_s=0.,checkpoint_stem="frozen")


def candidate(arm,stem):
    folder=OUT/"training"/arm
    if stem.startswith("step_"):
        q=read(folder/f"resources_{int(stem[5:])}.json")
    else:
        q=read(folder/f"{stem}.json")
    p=folder/f"{stem}.pt"
    return dict(arm=arm,step=q["step"],temperature=.9,sha256=sha(p),path=str(p),
                gpu_event_s=q["totals"]["gpu_event_s"],exposures=q["totals"]["exposures"],
                tokens=q["totals"]["tokens"],checkpoint_stem=stem)


def tag(q,s="s"):
    return f"{q['arm']}{s}{q['step']:04d}"


def budget():
    pkt=read(OUT/"manifests/benchmark.json")
    bench=read(OUT/"logs/gpu_budget.json")
    assert all(q["status"]==0 for q in bench)
    med={a:statistics.median(x["gpu_event_s"] for x in q["records"][2:]) for a,q in pkt.items()}
    wall={a:statistics.quantiles([x["step_wall_s"] for x in q["records"][2:]],n=10)[-1] for a,q in pkt.items()}
    time20=pkt["12"]["smoke"]["batch20_timing"]["held_segment_s"]
    hi=int(min(120.,.72*min(med.values())*2000)//10)*10
    assert hi>=40
    leases={a:math.ceil(1.6*max(.085,wall[a])*2000+160) for a in med}
    conservative20=max(time20*1.60,4.5)
    dev_n=100
    eq_n=100
    test_n=500
    held_generated=(46*dev_n+18*eq_n+11*test_n)/20*conservative20+(46+18+11)*6
    upper=1.25*held_generated+sum(leases.values())*3+sum(q["wall_s"] for q in bench)+480
    if upper>=14400:
        eq_n=60
        held_generated=(46*dev_n+18*eq_n+11*test_n)/20*conservative20+(46+18+11)*6
        upper=1.25*held_generated+sum(leases.values())*3+sum(q["wall_s"] for q in bench)+480
    if upper>=14400:
        raise TimeoutError("Measured budget cannot cover all nine runs and paired generation under conservative reservations")
    dump(OUT/"configs/compute_lock.json",dict(clock_s=[hi//2,hi],tol_relative=.05,card=0,benchmark_sha256=sha(OUT/"manifests/benchmark.json"),
          batch20_s=time20,train_median_event_s=med,train_q90_wall_s=wall,train_caps_by_kind=leases,train_order=ORDER,
          n_dev=dev_n,n_equal=eq_n,n_test=test_n,held_forecast_high_s=upper,generation_batch20_planning_s=conservative20,
          budget_s=14400,common_steps=[250,500,1000,2000]))
    print("LOCK",read(OUT/"configs/compute_lock.json"),flush=True)


def phase_manifest(name):
    return read(OUT/name/"configs/cases.json")


def phase_roster(name):
    p=OUT/"manifests"/f"{name}_requests.json"
    lock=read(OUT/name/"configs/execution_lock.json")
    assert lock["roster_sha256"]==sha(p)
    rows=read(p)
    assert len(rows)==lock["requests_per_case"]
    return rows


def seal(name,n,cases):
    out=OUT/name
    path=OUT/"manifests"/f"{name}_requests.json"
    assert not path.exists()
    rows=make_roster(name,n)
    dump(path,rows)
    cfg=out/"configs/cases.json"
    dump(cfg,cases)
    lock=out/"configs/execution_lock.json"
    dump(lock,dict(requests_per_case=n,roster_sha256=sha(path),cases_sha256=sha(cfg)))
    (out/"reconstruction").mkdir(exist_ok=True)
    (out/"runtime").mkdir(exist_ok=True)
    s=OUT/"manifests"/f"{name}_freeze.sha256"
    s.write_text("".join(f"{sha(p)}  {p.relative_to(OUT)}\n" for p in (path,cfg,lock)))
    print("SEALED",name,n,len(cases),flush=True)


def dev():
    assert all((OUT/"training"/a/"done.json").exists() for a in ARMS)
    cases={"F0s0000":original()}
    for arm in ARMS:
        for step in STEPS[1:]:
            q=candidate(arm,f"step_{step}")
            cases[tag(q)]=q
    seal("dev",read(OUT/"configs/compute_lock.json")["n_dev"],cases)


def choose_and_test():
    selection=OUT/"manifests/selection.json"
    assert not selection.exists() and not (OUT/"manifests/test_requests.json").exists()
    metrics_path=OUT/"dev/analysis/metrics.json"
    scores=read(metrics_path)
    configs=phase_manifest("dev")
    minimum=scores["F0s0000"]["metrics"]["ALIGNN"]["novel"]-SETTINGS["strict_guard_pp"]
    active={}
    rows={}
    for arm in ARMS:
        candidates=[]
        for k in ("F0s0000",*[f"{arm}s{s:04d}" for s in STEPS[1:]]):
            a=scores[k]["metrics"]["ALIGNN"]
            conf=configs[k]
            candidates.append(dict(case=k,arm=arm,step=conf["step"],sha256=conf["sha256"],
                                    novelty=a["novel"],joint=a["joint"],gpu_event_s=conf["gpu_event_s"],
                                    passed=a["novel"]>=minimum-1e-9))
        best=max(x["joint"] for x in candidates if x["passed"])
        eligible=[x for x in candidates if x["passed"] and best-x["joint"]<SETTINGS["tie_pp"]-1e-9]
        chosen=min(eligible,key=lambda q:(q["gpu_event_s"],q["step"]))
        rows[arm]=candidates
        active[arm]=dict(**chosen,reason="Best shielded dev ALIGNN; ties under 1 pp use measured CUDA time then smaller step")
    dump(selection,dict(selected=active,minimum_novel_pp=minimum,all_candidates=rows,
         dev_metrics_sha256=sha(metrics_path),dev_manifest_sha256=sha(OUT/"manifests/dev_requests.json")))
    selection.with_suffix(".sha256").write_text(f"{sha(selection)}  {selection.relative_to(OUT)}\n")
    cases={"F0s0000":original(),"F1s0000":original(1.08)}
    owners={"F0":"F0s0000","F1":"F1s0000"}
    for a,q in active.items():
        k=q["case"]
        owners[a]=k
        assert configs[k]["sha256"]==q["sha256"]
        cases[k]=configs[k]
    dump(OUT/"manifests/test_arms.json",owners)
    seal("test",read(OUT/"configs/compute_lock.json")["n_test"],cases)


def equal():
    cases={}
    assignments={}
    missing=[]
    lock=read(OUT/"configs/compute_lock.json")
    for i,t in enumerate(lock["clock_s"]):
        keys={}
        for a in ARMS:
            folder=OUT/"training"/a
            if not (folder/f"clock{i}.json").exists():
                missing.append((a,t))
                continue
            q=candidate(a,f"clock{i}")
            key=tag(q,"e")
            assert key not in cases
            cases[key]=q
            keys[a]=key
        assignments[str(t)]=keys
    dump(OUT/"manifests/equal_arms.json",dict(clock_cases=assignments,missing=missing))
    if cases:
        seal("equal",lock["n_equal"],cases)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("op",choices=("budget","dev","test","equal"))
    a=cli.parse_args()
    {"budget":budget,"dev":dev,"test":choose_and_test,"equal":equal}[a.op]()
