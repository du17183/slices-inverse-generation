"""Drive frozen reconstruction and re-deduplicated paired statistics in the new tree."""
import argparse
from collections import Counter
import os
import time

import numpy as np

from eval45 import Matcher, add_structures
from pipeline30 import choose_cpus
import stats46
from study48 import DATA, HERE, PLAN, RUNS, WEIGHTS, data, dump, seed
from supervised_pipeline46 import Pipeline


def layout(cohort):
    arms = list(WEIGHTS) if cohort=="dev" else data(DATA/"algorithm_selection.json")["arms"]
    n = PLAN["dev_count"] if cohort=="dev" else data(DATA/"smoke_budget.json")["pilot_count"]
    return arms, data(DATA/f"requests_{cohort}.json")[:n]


def evaluate(cohort):
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    arms, roster = layout(cohort)
    cpus = choose_cpus(PLAN["cpu_core_offset"],PLAN["cpu_workers"])
    assert len(cpus)==PLAN["cpu_workers"]
    os.sched_setaffinity(0,set(cpus))
    started=time.monotonic()
    pool=Pipeline(HERE/"runtime"/f"eval_{cohort}",len(cpus),len(cpus)*2,cpus)
    matcher=Matcher()
    consumed=[]
    try:
        for arm in arms:
            decodes=("C2","C0") if seed("order",arm)%2 else ("C0","C2")
            for dec in decodes:
                cell=RUNS/cohort/arm/dec
                while not (cell/"decode_timing.json").is_file():
                    phase="B" if cohort=="dev" else "pilot"
                    terminal=DATA/f"gpu_{phase}.json"
                    if (terminal.is_file() or time.monotonic()-started>PLAN["gpu_cap_s"]):
                        raise RuntimeError(f"Missing generated cell {cell}")
                    time.sleep(1)
                raw=data(cell/"raw.json")
                assert all((row["request_id"],row["rng_seed"])==(ref["request_id"],ref["rng"])
                           for row,ref in zip(raw,roster,strict=True))
                begin=time.monotonic()
                for row in raw:
                    pool.send(cell/"reconstruction",row)
                results=sorted(pool.drain(),key=lambda r:r["candidate_id"])
                assert [r["candidate_id"] for r in results]==list(range(len(roster)))
                dump(cell/"reconstruction.json",results)
                dump(cell/"cpu_timing.json",dict(seconds=time.monotonic()-begin,
                   worker_service=sum(r["worker_cpu_s"] for r in results),status_counts=dict(Counter(r["status"] for r in results))))
                add_structures(results,cell,matcher)
                if pool.events:
                    dump(cell/"cpu_watchdog_events.json",pool.events.copy())
                    pool.events.clear()
                consumed.append(dict(arm=arm,decode=dec,requests=len(raw)))
                print(cohort,arm,dec,len(raw),sum(r["unique"] for r in results),flush=True)
    finally:
        pool.close()
    dump(DATA/f"cpu_{cohort}.json",dict(status="PASS",cells=consumed,seconds=time.monotonic()-started,workers=len(cpus)))


def contrast(draws,left,right,dec):
    l,r=draws[left,dec],draws[right,dec]
    result={k:stats46.effect(raw,r[k],k)[0] for k,raw in l.items()}
    lg,rg=l["geometry"],r["geometry"]
    result["geometry_ratio"]=dict(delta=float(lg[0]/rg[0]),ci=stats46.quantile(lg[1]/rg[1]))
    return result


def analyze(cohort):
    arms,roster=layout(cohort)
    stats46.PLAN={**stats46.PLAN,**PLAN,"gen_count":len(roster),"bootstrap_seed":PLAN["stats_seed"]}
    groups=sorted({r["crystal_group"] for r in roster})
    rng=np.random.default_rng(seed("group_bootstrap",cohort))
    bootstrap=rng.multinomial(len(groups),np.full(len(groups),1/len(groups)),size=PLAN["bootstrap"])
    cells,draws={},{}
    for arm in arms:
        for dec in ("C0","C2"):
            cell=RUNS/cohort/arm/dec
            cells[arm,dec],draws[arm,dec]=stats46.outcomes(cell,42,arm,dec,groups,bootstrap)
            rows=data(cell/"outcomes.json")
            cells[arm,dec]["coverage_fail"]=sum((r["n_nodes"] if r["first_eos"] is None else r["first_eos_nodes"])==0 or
               (r["covered"] if r["first_eos"] is None else r["first_eos_covered"])<
               (r["n_nodes"] if r["first_eos"] is None else r["first_eos_nodes"]) for r in rows)
    if cohort=="dev":
        eligibility={}
        for arm in list(WEIGHTS)[1:]:
            q=lambda d,k:cells[arm,d][k]
            b=lambda d,k:cells["W4",d][k]
            eligibility[arm]=dict(c2=q("C2","rate_unique")>=b("C2","rate_unique")+PLAN["c2_margin"],
                 novelty=all(q(d,"rate_novel")>=b(d,"rate_novel")+PLAN["novelty_margin"] for d in ("C0","C2")),
                 geometry=all(q(d,"rate_geometry")>=PLAN["geometry_ratio"]*b(d,"rate_geometry") for d in ("C0","C2")),
                 proxy=all(q(d,"rate_proxy_coverage")>=PLAN["proxy_coverage"] and cells["W0",d]["rate_proxy_coverage"]>=PLAN["proxy_coverage"]
                           and q(d,"rate_proxy_mae")<=cells["W0",d]["rate_proxy_mae"]+PLAN["proxy_margin"] for d in ("C0","C2")))
        eligible=[a for a,q in eligibility.items() if all(q.values())]
        selected=max(eligible,key=lambda a:(cells[a,"C0"]["unique"],cells[a,"C2"]["unique"],-WEIGHTS[a])) if eligible else "W4"
        selected_metrics=cells[selected,"C0"],cells[selected,"C2"]
        tradeoff=(selected_metrics[0]["rate_unique"]<cells["W0","C0"]["rate_unique"] or
                  selected_metrics[1]["rate_unique"]<cells["W4","C2"]["rate_unique"])
        result=dict(cells=list(cells.values()),contrasts={f"{a}-{b}:{d}":contrast(draws,a,b,d)
                for a in arms[1:] for b in ("W0","W4") if a!=b for d in ("C0","C2")})
        dump(DATA/"dev_results.json",result)
        dump(DATA/"dev_selection.json",dict(arm=selected,eligible=eligible,gate=eligibility,tradeoff=tradeoff,
                                            isolated_pilot_used=False))
    else:
        choice=data(DATA/"algorithm_selection.json")
        main=choice["algorithm"]
        contrasts={f"{left}-{right}:{d}":contrast(draws,left,right,d) for left in (main,"GP_time") if left in arms
                   for right in arms if left!=right for d in ("C0","C2")}
        pvals={}
        for arm in choice["mechanism_controls"]:
            stat,distribution=stats46.effect(draws[main,"C0"]["unique"],draws[arm,"C0"]["unique"],"unique")
            pvals[arm]=dict(p=float((1+np.sum(distribution-distribution.mean()>=stat["delta"]))/(1+len(distribution))))
        adjusted=0.
        for i,(_,q) in enumerate(sorted(pvals.items(),key=lambda x:x[1]["p"])):
            adjusted=max(adjusted,(len(pvals)-i)*q["p"])
            q["holm"]=min(adjusted,1.)
        dump(DATA/"pilot_results.json",dict(cells=list(cells.values()),contrasts=contrasts,holm=pvals))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("cohort",choices=("dev","pilot"))
    cli.add_argument("--stats-only",action="store_true")
    a=cli.parse_args()
    if not a.stats_only:
        evaluate(a.cohort)
    analyze(a.cohort)
