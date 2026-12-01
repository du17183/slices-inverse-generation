"""Frozen CPU reconstruction and fresh paired endpoint statistics."""
import argparse
from collections import Counter
import os
import time

import numpy as np

from eval45 import Matcher, add_structures
from pipeline30 import choose_cpus
from sample49 import decodes
import stats46
from study49 import DATA,HERE,PLAN,RUNS,active_arms,data,dump,key,weight
from supervised_pipeline46 import Pipeline


def wait(path,start):
    while not path.is_file():
        if (DATA/"gpu_failure.json").is_file() or (DATA/"gpu_receipt.json").is_file():
            raise RuntimeError(f"GPU did not produce {path}")
        if time.monotonic()-start>PLAN["planning_ceiling_s"]:
            raise TimeoutError(f"Awaiting {path}")
        time.sleep(1)


def reconstruct():
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    cpus=choose_cpus(PLAN["cpu_core_offset"],PLAN["cpu_workers"])
    assert len(cpus)==PLAN["cpu_workers"]
    os.sched_setaffinity(0,set(cpus))
    start=time.monotonic()
    wait(RUNS/"M3/receipt.json",start)
    n=data(DATA/"measured_budget.json")["requests"]
    pairs=data(DATA/"requests.json")[:n]
    pool=Pipeline(HERE/"runtime/eval",len(cpus),len(cpus)*2,cpus)
    matcher=Matcher()
    done=[]
    try:
        for a in active_arms():
            for d in decodes(a):
                cell=RUNS/"pilot"/a/d
                wait(cell/"decode_timing.json",start)
                source=data(cell/"raw.json")
                assert [r["candidate_id"] for r in source]==list(range(n))
                _,digest,_=weight(a)
                assert all((r["request_id"],r["weight_sha"],r["rng_seed"],r["condition"],r["target_system"])==(
                        p["request_id"],digest,p["rng"],p["condition"],p["target_system"]) for r,p in zip(source,pairs,strict=True))
                began=time.monotonic()
                for item in source:
                    pool.send(cell/"reconstruction",item)
                result=sorted(pool.drain(),key=lambda r:r["candidate_id"])
                assert len(result)==n
                dump(cell/"reconstruction.json",result)
                dump(cell/"cpu_timing.json",dict(seconds=time.monotonic()-began,worker_service=sum(r["worker_cpu_s"] for r in result),
                     status_counts=dict(Counter(r["status"] for r in result))))
                add_structures(result,cell,matcher)
                if pool.events:
                    dump(cell/"cpu_watchdog_events.json",pool.events.copy())
                    pool.events.clear()
                done.append(dict(arm=a,decode=d,requests=len(result)))
                print(a,d,len(result),sum(r["unique"] for r in result),flush=True)
    finally:
        pool.close()
    dump(DATA/"cpu_receipt.json",dict(status="PASS",jobs=done,wall_s=time.monotonic()-start,cores=cpus))


def holm(pvalues):
    correction=0.
    out={}
    for i,(k,p) in enumerate(sorted(pvalues.items(),key=lambda x:x[1])):
        correction=max(correction,(len(pvalues)-i)*p)
        out[k]=min(1.,correction)
    return out


def structural_stats(arms):
    metrics={}
    arrays={}
    labels=None
    for a in arms:
        rows=data(DATA/f"validation_{a}.json")
        groups=[r["group"] for r in rows]
        assert len(groups)==len(set(groups))
        if labels is None:
            labels=groups
        assert labels==groups
        wide={}
        for head in ("H1","H2"):
            if head not in rows[0]:
                continue
            middle={}
            for k in rows[0][head]["metrics"]:
                middle[k]=np.array([r[head]["metrics"][k] for r in rows])
            middle["edge_exact"]=np.array([[*r[head]["edge_exact"]] for r in rows])
            wide[head]=middle
        arrays[a]=wide
        metrics[a]={}
        for head,md in wide.items():
            metrics[a][head]={}
            for k,array in md.items():
                n,*values=array.sum(0)
                row=dict(n=int(n))
                if k=="edge_exact":
                    row["top1"]=float(values[0]/n) if n else None
                else:
                    row.update(dict(zip(("nll","top1","top5"),(float(v/n) if n else None for v in values),strict=True)))
                metrics[a][head][k]=row
    ids=len(labels)
    draws=np.random.default_rng(key("structural_bootstrap")).multinomial(ids,[1/ids]*ids,size=PLAN["bootstrap"])
    delta={}
    qualified=[]
    for arm in ("M2","M4","M5"):
        delta[arm]={}
        for head in ("H1","H2"):
            delta[arm][head]={}
            for role,arr in arrays["M3"][head].items():
                other=arrays[arm][head][role]
                i=1 if role=="edge_exact" else 2
                assert np.array_equal(arr[:,0],other[:,0])
                values=draws@arr[:,0]
                paired=np.divide(draws@(arr[:,i]-other[:,i]),values,out=np.full(len(values),np.nan),where=values>0)
                both=paired[np.isfinite(paired)]
                if not len(both):
                    continue
                ph=metrics["M3"][head][role]["top1"]-metrics[arm][head][role]["top1"]
                delta[arm][head][role]=dict(delta=float(ph),ci=np.quantile(both,[.025,.975]).tolist(),
                    simultaneous_ci=np.quantile(both,[.025/3,1-.025/3]).tolist())
    for k in ("V","PERIOD","ref_long"):
        if all(k in delta[a]["H1"] and delta[a]["H1"][k]["simultaneous_ci"][0]>0 for a in ("M2","M4")):
            qualified.append(k)
    return dict(absolute=metrics,contrasts=delta,qualifying_structural_roles=qualified,groups=ids)


def statistical_report():
    n=data(DATA/"measured_budget.json")["requests"]
    plan={**stats46.PLAN,**PLAN,"gen_count":n}
    stats46.PLAN=plan
    groups=sorted({r["crystal_group"] for r in data(DATA/"requests.json")[:n]})
    draws=np.random.default_rng(key("generation_group_bootstrap")).multinomial(len(groups),[1/len(groups)]*len(groups),size=PLAN["bootstrap"])
    cells={}
    bs={}
    arms=active_arms()
    for a in arms:
        for d in ("C0","C2"):
            p=RUNS/"pilot"/a/d
            q,boot=stats46.outcomes(p,42,a,d,groups,draws)
            rr=data(p/"outcomes.json")
            q["coverage_fail"]=sum((r["n_nodes"] if r["first_eos"] is None else r["first_eos_nodes"])==0 or
               (r["covered"] if r["first_eos"] is None else r["first_eos_covered"])<
               (r["n_nodes"] if r["first_eos"] is None else r["first_eos_nodes"]) for r in rr)
            timing=data(p/"decode_timing.json")
            q["gpu_model_tokens_s"]=sum(b["calculated_row_tokens"] for b in timing["blocks"])/timing["seconds"]
            q["cpu_recon_sps"]=q["raw_recon"]/q["recon_s"]
            cells[a,d],bs[a,d]=q,boot
    effects={}
    pvals={}
    for a in ["M3"]+(["M3T"] if "M3T" in arms else []):
        for b in ("M0","M1","M2","M4","M5"):
            for d in ("C0","C2"):
                row={}
                for k,value in bs[a,d].items():
                    metric,dist=stats46.effect(value,bs[b,d][k],k)
                    row[k]=metric
                    if k=="unique":
                        row["p_unique"]=float((1+np.sum(dist-np.nanmean(dist)>=metric["delta"]))/(1+len(dist)))
                s,t=bs[a,d]["geometry"],bs[b,d]["geometry"]
                row["geometry_ratio"]=dict(delta=s[0]/t[0],ci=stats46.quantile(s[1]/t[1]))
                effects[f"{a}-{b}:{d}"]=row
    for d in ("C0","C2"):
        pvals[d]=max(effects[f"M3-{a}:{d}"]["p_unique"] for a in ("M2","M4","M5"))
    dump(DATA/"structural_results.json",structural_stats(arms))
    dump(DATA/"generation_results.json",dict(cells=list(cells.values()),contrasts=effects,holm=holm(pvals),arms=arms))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--stats-only",action="store_true")
    if not parser.parse_args().stats_only:
        reconstruct()
    statistical_report()
