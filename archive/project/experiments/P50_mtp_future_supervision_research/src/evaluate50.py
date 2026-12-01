"""Equivalent frozen endpoint reconstruction and seed-conditional inference."""
from collections import Counter
import os
import sys
import time

import numpy as np

from eval45 import Matcher, add_structures
from pipeline30 import choose_cpus
from sample50 import decodes
import stats46
from study50 import ARMS, DATA, HERE, PLAN, RUNS, data, dump, key, weight
from supervised_pipeline46 import Pipeline


def wait(path, stage, started):
    while not path.is_file():
        if (DATA/f"{stage}_gpu_receipt.json").exists():
            raise RuntimeError(f"GPU did not produce {path}")
        if time.monotonic()-started>PLAN["planning_ceiling_s"]:
            raise TimeoutError(path)
        time.sleep(1)


def reconstruct(stage):
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    cpus=choose_cpus(PLAN["cpu_core_offset"],PLAN["cpu_workers"])
    assert len(cpus)==PLAN["cpu_workers"]
    os.sched_setaffinity(0,set(cpus))
    started=time.monotonic()
    path=DATA/f"{stage}_arms.json"
    wait(path,stage,started)
    arms=data(path)
    n=data(DATA/"common_budget.json")["requests"]
    requests=data(DATA/"requests.json")[:n]
    pool=Pipeline(HERE/f"runtime/eval_{stage}",len(cpus),len(cpus)*2,cpus)
    matcher=Matcher()
    jobs=[]
    try:
        for a in arms:
            for d in decodes(a):
                location=RUNS/"pilot"/a/d
                wait(location/"decode_timing.json",stage,started)
                rows=data(location/"raw.json")
                _,sha,_=weight(a)
                assert [(r["candidate_id"],r["request_id"],r["rng_seed"],r["condition"],r["target_system"],r["weight_sha"]) for r in rows]==[
                    (p["candidate_id"],p["request_id"],p["rng"],p["condition"],p["target_system"],sha) for p in requests]
                t=time.monotonic()
                for row in rows:
                    pool.send(location/"reconstruction",row)
                result=sorted(pool.drain(),key=lambda r:r["candidate_id"])
                assert len(result)==n
                dump(location/"reconstruction.json",result)
                dump(location/"cpu_timing.json",dict(seconds=time.monotonic()-t,worker_service=sum(r["worker_cpu_s"] for r in result),
                     status_counts=dict(Counter(r["status"] for r in result))))
                add_structures(result,location,matcher)
                if pool.events:
                    dump(location/"cpu_watchdog_events.json",pool.events.copy())
                    pool.events.clear()
                jobs.append([a,d,n])
                print(a,d,len(result),sum(r["unique"] for r in result),flush=True)
    finally:
        pool.close()
    dump(DATA/f"{stage}_cpu_receipt.json",dict(status="PASS",jobs=jobs,cores=cpus,wall_s=time.monotonic()-started))


def summarize(stage):
    n=data(DATA/"common_budget.json")["requests"]
    stats46.PLAN={**stats46.PLAN,**PLAN,"gen_count":n}
    groups=sorted({r["crystal_group"] for r in data(DATA/"requests.json")[:n]})
    draws=np.random.default_rng(key("generation_group_bootstrap")).multinomial(len(groups),[1/len(groups)]*len(groups),size=PLAN["bootstrap"])
    arms=list(dict.fromkeys([*ARMS,*data(DATA/f"{stage}_arms.json")]))
    cells={}
    boot={}
    for a in arms:
        for d in ("C0","C2"):
            loc=RUNS/"pilot"/a/d
            q,bt=stats46.outcomes(loc,42,a,d,groups,draws)
            t=data(loc/"decode_timing.json")
            q["gpu_model_tokens_s"]=sum(r["calculated_row_tokens"] for r in t["blocks"])/t["seconds"]
            cells[a,d],boot[a,d]=q,bt
    effects={}
    struct={}
    arrays={}
    for a in arms:
        records=data(DATA/f"validation_{a}.json")
        fields=records[0]["H1"]["metrics"]
        arrays[a]={k:np.array([r["H1"]["metrics"][k] for r in records]) for k in fields}
        struct[a]={k:dict(zip(("n","nll","top1","top5"),[int(m[0]),*(m[1:]/m[0]).tolist()]))
                   for k,rows in arrays[a].items() if (m:=rows.sum(0))[0]}
    n_val=len(records)
    val_boot=np.random.default_rng(key("val_bootstrap")).multinomial(n_val,[1/n_val]*n_val,size=PLAN["bootstrap"])
    structural_delta={}
    for a in arms:
        if a in ARMS:
            continue
        for b in ARMS:
            for d in ("C0","C2"):
                left,right=boot[a,d],boot[b,d]
                r={k:stats46.effect(v,right[k],k)[0] for k,v in left.items()}
                s,t=left["geometry"],right["geometry"]
                r["geometry_ratio"]=dict(delta=s[0]/t[0],ci=stats46.quantile(s[1]/t[1]))
                effects[f"{a}-{b}:{d}"]=r
            role_delta={}
            for k in ("V","U","PERIOD","ref_long"):
                x,y=arrays[a][k],arrays[b][k]
                assert np.array_equal(x[:,0],y[:,0])
                values=(val_boot@(x[:,2]-y[:,2]))/(val_boot@x[:,0])
                role_delta[k]=dict(delta=float((x[:,2]-y[:,2]).sum()/x[:,0].sum()),ci=stats46.quantile(values),
                    simultaneous_ci=np.quantile(values,[.025/4,1-.025/4]).tolist())
            structural_delta[f"{a}-{b}"]=role_delta
    dump(DATA/f"{stage}_generation_results.json",dict(cells=list(cells.values()),effects=effects,structural=struct,
         structural_effects=structural_delta,arms=arms,n_per_arm_decode=n,bootstrap_groups=len(groups),
         validation_groups=n_val))


if __name__=="__main__":
    stage=sys.argv[1]
    if "--stats-only" not in sys.argv:
        reconstruct(stage)
    summarize(stage)
