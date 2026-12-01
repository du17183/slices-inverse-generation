"""Disjoint panels, locked validation selection, and same-RNG target intervention."""
import argparse
from functools import cache
import statistics
import math

from common79 import seen_sampling
from core82 import *
from data45 import START,START_SHA


@cache
def occupied_seed_values():
    used=seen_sampling()
    for path in [*(P80/"manifests").glob("*requests.json"),*(P81/"manifests").glob("*requests.json")]:
        used.update(q["rng"] for q in read(path))
    used.add(read(P81/"manifests/benchmark.json")["benchmark_rng"])
    return frozenset(used)


def make_roster(phase,n):
    if phase.startswith("energy"):
        target=ANCHORS[int(phase[-1])]
        base=roster("test")[:MULTI_N]
        assert len(base)==n
        return [dict(r,request_id=f"P82-{phase}-{i:04}",condition={"formation_energy_per_atom":target},
                     paired_primary_request=r["request_id"]) for i,r in enumerate(base)]
    assert n%20==0
    used=set(occupied_seed_values())
    for k,total in (("benchmark",20),("dev",DEV_N),("test",TEST_N),("matched",MATCHED_N)):
        if k==phase: break
        used.update(r["rng"] for r in _new(k,total,used))
    return _new(phase,n,used)


def _new(phase,n,used):
    occ=set(used)
    groups=sorted(read(P79/"manifests/validation_rows.json"),key=lambda r:uid(phase,"system",r["group"]))
    rows=[]
    for b in range(n//20):
        retry=0
        r=uid(phase,"batch",b,retry)%2**32
        while r in occ:
            retry+=1
            r=uid(phase,"batch",b,retry)%2**32
        occ.add(r)
        for j in range(20):
            k=b*20+j
            q=groups[4*b+j//5]
            rows.append(dict(candidate_id=k,request_id=f"P82-{phase}-{k:04}",batch_id=b,rng=r,
              target_system=q["system"],validation_prompt_source=q["group"],crystal_group=f"P82-{phase}-{b:03}",
              condition={"formation_energy_per_atom":-1.}))
    return rows


def original(card=0,t=.9):
    return dict(arm="F1" if t==1.08 else "F0",step=0,temperature=t,sha256=START_SHA,path=str(START),
                n=0,gpu_event_s=0.,tokens=0,exposures=0,training_seed=0,card=card)


@cache
def candidate(a,stem):
    root=OUT/"training"/a
    path=root/f"{stem}.pt"
    x=read(root/(f"resources_{int(stem[5:])}.json" if stem.startswith("step_") else f"{stem}.json"))
    return dict(arm=a,step=x["step"],temperature=.9,sha256=sha(path),path=str(path),n=arm_size(a),
                gpu_event_s=x["totals"]["gpu_event_s"],tokens=x["totals"]["tokens"],exposures=x["totals"]["exposures"],
                training_seed=seed_of(a),card=AUTH["training_cards_by_seed"][str(seed_of(a))])


def manifest(phase):
    return read(OUT/phase/"configs/cases.json")


def roster(phase):
    r=OUT/"manifests"/f"{phase}_requests.json"
    rec=read(OUT/phase/"configs/execution_lock.json")
    assert sha(r)==rec["roster_sha256"]
    rows=read(r)
    assert len(rows)==rec["requests_per_case"]
    return rows


def write_panel(phase,cases,n):
    freeze=OUT/"manifests"/f"{phase}_freeze.sha256"
    if freeze.exists():
        return verify(freeze)
    root=OUT/phase
    rs=OUT/"manifests"/f"{phase}_requests.json"
    cfg=root/"configs/cases.json"
    lk=root/"configs/execution_lock.json"
    dump(rs,make_roster(phase,n))
    dump(cfg,cases)
    dump(lk,dict(requests_per_case=n,roster_sha256=sha(rs),cases_sha256=sha(cfg)))
    (root/"reconstruction").mkdir(exist_ok=True)
    (root/"runtime").mkdir(exist_ok=True)
    seal(freeze,(rs,cfg,lk))
    print("SEALED",phase,n,len(cases),flush=True)


def development():
    cases={"F0":original()}
    for arm in arms():
        for step in STEPS[1:]:
            cases[f"{arm}s{step:04}"]=candidate(arm,f"step_{step}")
    write_panel("dev",cases,DEV_N)


def choose():
    seen=OUT/"manifests/selection.json"
    measured=read(OUT/"dev/analysis/metrics.json")
    dev=manifest("dev")
    novel_baseline=measured["F0"]["metrics"]["ALIGNN"]["novel"]
    owners={"F0":"F0","F1":"F1"}
    cases={"F0":original(),"F1":original(0,1.08)}
    opts={}
    for arm in arms():
        candidates=[]
        for k in ("F0",*(f"{arm}s{s:04}" for s in STEPS[1:])):
            x=measured[k]["metrics"]["ALIGNN"]
            c=dev[k]
            candidates.append(dict(key=k,step=c["step"],joint=x["joint"],novel=x["novel"],
              time_s=c["gpu_event_s"],allowed=x["novel"]>=novel_baseline-5.-1.e-9,sha256=c["sha256"]))
        max_value=max(r["joint"] for r in candidates if r["allowed"])
        win=min((r for r in candidates if r["allowed"] and max_value-r["joint"]<1.-1.e-9),key=lambda r:(r["time_s"],r["step"]))
        k=win["key"]
        opts[arm]=dict(selected=win,candidates=candidates)
        owners[arm]=k
        cases[k]=dev[k]
    sel=dict(choices=opts,base_novel=novel_baseline,dev_metrics_sha256=sha(OUT/"dev/analysis/metrics.json"))
    if seen.exists():
        assert read(seen)==sel
    else:
        dump(seen,sel)
        dump(OUT/"manifests/test_arms.json",owners)
        seal(OUT/"manifests/selection.sha256",(seen,OUT/"manifests/test_arms.json"))
    verify(OUT/"manifests/selection.sha256")
    write_panel("test",cases,TEST_N)


def fractional(phase):
    assert phase.startswith("energy")
    verify(OUT/"manifests/selection.sha256")
    write_panel(phase,manifest("test"),MULTI_N)


def matched():
    cases={}
    owners={}
    for kind in ("tokens","clock"):
        owners[kind]={}
        for arm in arms():
            c=candidate(arm,kind)
            k=f"{arm}{kind[0]}{c['step']:04}"
            owners[kind][arm]=k
            cases[k]=c
    dump(OUT/"manifests/matched_arms.json",owners)
    write_panel("matched",cases,MATCHED_N)


def budget():
    b={i:read(OUT/"manifests"/f"benchmark_{i}.json") for i in (0,6)}
    assert b[0]["cuda"]==b[6]["cuda"] and b[0]["torch"]==b[6]["torch"]
    assert b[0]["benchmark_rng"]==b[6]["benchmark_rng"]
    assert [q["token_ids"] for q in b[0]["C2_batch"]["records"]]==[q["token_ids"] for q in b[6]["C2_batch"]["records"]], "Cross-device frozen benchmark mismatch"
    rates={str(i):{k:dict(event_median=statistics.median(q["gpu_event_s"] for q in v),
             wall_q90=float(np.quantile([q["step_wall_s"] for q in v],.9))) for k,v in b[i]["rates"].items()} for i in (0,6)}
    bounded=max(max(x["wall_q90"] for x in it.values()) for it in rates.values())
    train_cap=math.ceil(max(bounded,.085)*2000*1.55+200)
    per_batch=max(4.2,max(v["C2_batch"]["timing"]["held_segment_s"] for v in b.values())*1.65)
    cases=37*5+11*25+33*8+18*5
    cost=train_cap*9+per_batch*cases*1.27+1500
    if cost>14400:
        raise TimeoutError(f"Measured upper forecast {cost:.1f} seconds")
    freeze=dict(train_cap_s=train_cap,per_batch_reserved_s=per_batch,expected_upper_gpu_s=cost,
      bench_rates=rates,cross_card_token_identity=True,max_gpu_s=14400,event_s=CLOCK,token_budget=TOKEN_CAP,
      n={p:DEV_N if p=="dev" else TEST_N if p=="test" else MATCHED_N if p=="matched" else MULTI_N for p in PHASES})
    dump(OUT/"configs/compute_lock.json",freeze)
    seal(OUT/"manifests/compute_freeze.sha256",(OUT/"configs/compute_lock.json",OUT/"manifests/benchmark_0.json",OUT/"manifests/benchmark_6.json"))
    print(freeze,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=(*PHASES,"budget"))
    phase=p.parse_args().phase
    if phase in ("dev","test","matched","budget"):
        {"dev":development,"test":choose,"matched":matched,"budget":budget}[phase]()
    else:
        fractional(phase)
