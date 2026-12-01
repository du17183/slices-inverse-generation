"""Seal each paired roster and checkpoint manifest and build bounded dispatches."""
import argparse
import math
import statistics

from assets79 import STEPS, frozen, trained
from common79 import ARMS, NEW, OPTIONS, OUT, dump, freeze_panel, phase, read, sha


def tag(q, kind="s"):
    return f"{q['arm']}{kind}{q['step']:04d}"


def phase_dispatch(panel,count,cases,batch_s=None,max_total=None):
    lock=read(OUT/"configs/compute_lock.json")
    batch_s=max(lock["benchmark_generation_batch20_s"]*1.7,5.5) if batch_s is None else batch_s
    costs={}
    assigned={"5":[],"6":[]}
    wall={"5":0.,"6":0.}
    for k,v in cases.items():
        c=min(wall,key=wall.get)
        assigned[c].append(k)
        wall[c]+=batch_s*count/20+12
    for c,items in assigned.items():
        if items:
            costs[c]=math.ceil(wall[c]*1.55+65)
    jobs=read(OUT/"logs/gpu_budget.json")
    cumulative=sum(r["wall_s"] if r["status"] is not None else r["reserved_s"] for r in jobs)
    available=OPTIONS["total_gpu_s"]-cumulative
    if max_total is not None:
        available=min(available,max_total)
    if sum(costs.values())>=available:
        return None
    return dict(panel=panel,n=count,per_card_lease_s=costs,cases=assigned,spent_or_reserved_s=cumulative,
                batch_time_20_budget_s=batch_s,forecast_s=wall)


def seal(panel,n,cases,plan):
    assert plan and not (OUT/"configs"/f"{panel}_dispatch.json").exists()
    freeze_panel(panel,n,cases)
    dest=OUT/"configs"/f"{panel}_dispatch.json"
    dump(dest,plan)
    files=[dest,OUT/"manifests"/f"{panel}_requests.json",phase(panel)/"configs/cases.json",
           phase(panel)/"configs/execution_lock.json"]
    checks=OUT/"manifests"/f"{panel}_freeze.sha256"
    checks.write_text("".join(f"{sha(p)}  {p.relative_to(OUT)}\n" for p in files))
    print("SEALED",panel,n,len(cases),plan["per_card_lease_s"],flush=True)


def development():
    assert all((OUT/"training"/a/"done.json").is_file() for a in NEW)
    q=frozen()
    cases={tag(q):q}
    for a in ARMS:
        for s in STEPS[1:]:
            q=trained(a,s)
            cases[tag(q)]=q
    plan=phase_dispatch("dev",OPTIONS["dev_n"],cases)
    seal("dev",OPTIONS["dev_n"],cases,plan)


def selection():
    dest=OUT/"manifests/selected_steps.json"
    assert not dest.exists()
    assert not (OUT/"manifests/test_requests.json").exists()
    evidence=OUT/"dev/analysis/metrics.json"
    m=read(evidence)
    cases=read(phase("dev")/"configs/cases.json")
    ref=m["F0s0000"]["metrics"]["ALIGNN"]["novel"]
    selected={}
    table={}
    for a in ARMS:
        choices=[]
        for key in ("F0s0000",*[f"{a}s{s:04d}" for s in STEPS[1:]]):
            q=cases[key]
            met=m[key]["metrics"]["ALIGNN"]
            choices.append(dict(case=key,step=q["step"],cost_s=q["synchronized_event_s"],
                                sha256=q["sha256"],novel=met["novel"],joint=met["joint"],
                                eligible=met["novel"]>=ref-OPTIONS["strict_guard_pp"]-1e-9))
        mx=max(x["joint"] for x in choices if x["eligible"])
        tied=[x for x in choices if x["eligible"] and mx-x["joint"]<OPTIONS["tie_pp"]-1e-9]
        selected[a]=min(tied,key=lambda x:(x["cost_s"],x["step"]))
        table[a]=choices
    dump(dest,dict(status="FROZEN_BEFORE_TEST",dev_evidence_sha256=sha(evidence),
                   frozen_novel=ref,selected=selected,choices=table))
    dest.with_suffix(".sha256").write_text(f"{sha(dest)}  {dest.relative_to(OUT)}\n")
    print("SELECTED",{a:v["step"] for a,v in selected.items()},flush=True)


def test():
    lock=OUT/"manifests/selected_steps.json"
    assert lock.with_suffix(".sha256").read_text().split()[0]==sha(lock)
    choices=read(lock)["selected"]
    cases={tag(q):q for q in (frozen(),frozen(1.08))}
    owners={}
    for key,value in list(cases.items()):
        owners[value["arm"]]=dict(case=key,step=0,sha256=value["sha256"],temperature=value["temperature"])
    dev_cases=read(phase("dev")/"configs/cases.json")
    for a,info in choices.items():
        key=info["case"]
        v=dev_cases[key]
        cases[key]=v
        owners[a]=dict(case=key,step=info["step"],sha256=v["sha256"],temperature=v["temperature"])
    dev_rates=[r["held_segment_s"] for key in dev_cases
          for r in read(phase("dev")/"generation"/key/"done.json")["timings"]]
    rate=max(5.,statistics.quantiles(dev_rates,n=10)[-1])
    # Both 100-request auxiliary panels are retained before choosing a common main-panel n.
    reserve=phase_dispatch("comparability",OPTIONS["comparability_n"],comparison_snapshots()[0],rate)
    assert reserve
    jobs=read(OUT/"logs/gpu_budget.json")
    planned=min(500,OPTIONS["test_n_preferred"])
    while planned>=100:
        testplan=phase_dispatch("test",planned,cases,rate,
               OPTIONS["total_gpu_s"]-sum(j["wall_s"] for j in jobs)-sum(reserve["per_card_lease_s"].values())-20)
        if testplan:
            dump(OUT/"manifests/test_arms.json",owners)
            seal("test",planned,cases,testplan)
            return
        planned-=20
    raise TimeoutError("Remaining GPU authorization cannot cover all paired phases")


def comparison_snapshots():
    cases={}
    aliases={"equal_exposure":{},"equal_cuda_time":{}}
    for a in ARMS:
        standard=trained(a,500)
        cases[tag(standard)]=standard
        aliases["equal_exposure"][a]=tag(standard)
        if a in NEW:
            equal=trained(a,equal=True)
            name=tag(equal,"e")
            cases[name]=equal
            aliases["equal_cuda_time"][a]=name
        else:
            aliases["equal_cuda_time"][a]=tag(standard)
    return cases,aliases


def comparability():
    cases,aliases=comparison_snapshots()
    n=OPTIONS["comparability_n"]
    plan=phase_dispatch("comparability",n,cases)
    if not plan:
        raise TimeoutError("GPU authorization cannot cover both fixed-size comparability panels")
    dump(OUT/"manifests/compute_arms.json",aliases)
    seal("comparability",n,cases,plan)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("dev","select","test","comparability"))
    mode=p.parse_args().mode
    {"dev":development,"select":selection,"test":test,"comparability":comparability}[mode]()
