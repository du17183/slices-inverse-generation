"""Analyze independent training Seeds and preserve phase-II evidence."""
import json
from pathlib import Path
import subprocess
import time

import numpy as np
from scipy import stats

from common91 import ROOT, D, C, read, dump, sha


def one(value):
    x=np.asarray(value,dtype=float)
    assert x.shape==(3,) and np.isfinite(x).all()
    mean=float(x.mean())
    sd=float(x.std(ddof=1))
    width=float(stats.t.ppf(.975,2)*sd/np.sqrt(3))
    p=float(stats.t.sf(mean/(sd/np.sqrt(3)),2)) if sd else float(mean<=0)
    return dict(paired=x.tolist(),mean=mean,sd=sd,ci95=[mean-width,mean+width],p_one_sided=p)


def holm(res):
    previous=0.
    for i,m in enumerate(sorted(res,key=lambda a:res[a]["ALIGNN/joint/MLE"]["p_one_sided"])):
        corrected=res[m]["ALIGNN/joint/MLE"]["p_one_sided"]*(len(res)-i)
        previous=max(previous,min(1.,corrected))
        res[m]["holm"]=previous


def summarize():
    return "independent train Seed t interval with df=2 plus request-group bootstrap within each seed"


def report(stage):
    contract=read(stage/"stage2_lock.json")
    actual={}
    arrays={}
    raw={}
    controls=("MLE","K2")
    arms=contract["arms"]
    assert tuple(arms[:2])==controls
    metrics=("joint","reasonable","unique","novel","hits")
    for seed in contract["replica_seed_ids"]:
        root=stage/"runs"/str(seed)/"test"
        r=read(root/"analysis/metrics.json")
        assert set(r)==set(arms) and all(int(q["n"])==500 for q in r.values())
        assert read(root/"evaluators/receipt_91.json")["count"]==500*len(arms)
        actual[seed]={m:dict(n=500,metrics=r[m]["metrics"],case=m,step=r[m]["step"],latency=r[m]["decode_s"]/500) for m in r}
        z=np.load(root/"analysis/boot_tapes.npz",allow_pickle=False)
        for m in arms[2:]:
            for b in controls:
                for proxy in ("ALIGNN","P0"):
                    for metric in metrics:
                        name=f"{m}/{b}/{proxy}/{metric}"
                        estimate=r[m]["metrics"][proxy][metric]-r[b]["metrics"][proxy][metric]
                        d=z[f"{m}/{proxy}/{metric}"]-z[f"{b}/{proxy}/{metric}"]
                        d=d-d.mean()+estimate
                        raw[f"{seed}/{name}"]=d
                        arrays.setdefault(name,[]).append(estimate)
                        actual[seed][m].setdefault("deltas",{})[f"{proxy}/{metric}/{b}"]=dict(
                            delta=estimate,ci95=np.quantile(d,[.025,.975]).tolist())
    evidence={}
    for m in arms[2:]:
        x=evidence[m]={}
        for b in controls:
            for proxy in ("ALIGNN","P0"):
                for metric in metrics:
                    x[f"{proxy}/{metric}/{b}"]=one(arrays[f"{m}/{b}/{proxy}/{metric}"])
    holm(evidence)
    shortlist=[]
    for m,x in evidence.items():
        a=x["ALIGNN/joint/MLE"]
        qual=a["mean"]>=3 and all(v>0 for v in a["paired"]) and a["ci95"][0]>0 and x["holm"]<=.05
        guards=x["ALIGNN/novel/MLE"]["mean"]>=-2 and x["ALIGNN/reasonable/MLE"]["mean"]>=-2 and x["P0/joint/MLE"]["mean"]>=0
        x["decision"]="CONFIRMED FOR COMPONENT STUDY" if qual and guards else "NOT CONFIRMED"
        if qual and guards:
            shortlist.append(m)
    rows=read(stage/"logs/gpu_budget.json")
    assert rows and all(q["closed"] and q["status"]==0 for q in rows)
    extra=sum(r["wall_s"] for r in rows)
    assert extra+contract["stage1_gpu_seconds"]<=C["authorization"]["max_gpu_seconds"]
    usage=subprocess.check_output(["nvidia-smi","--query-compute-apps=gpu_uuid,pid,used_memory","--format=csv,noheader,nounits"],
                                   timeout=8,text=True)
    expected=set(C["authorization"]["cards"].values())
    count={q["process_pid"] for q in rows}
    own=[x for x in usage.splitlines() if x.split(",")[0].strip() in expected and int(x.split(",")[1].strip()) in count]
    assert not own,own
    out=dict(stage="independent_replication",source="P91_replication_gate",
             statistical_scope=summarize(),seed_results=actual,measurements=evidence,confirmed=shortlist,
             new_GPU_hours=extra/3600,total_GPU_hours=(extra+contract["stage1_gpu_seconds"])/3600,
             released=True,combinations="requires independently confirmed one expert and one attention component")
    dump(stage/"replication_results.json",out)
    np.savez_compressed(stage/"replica_request_bootstrap.npz",**raw)
    note=["# P91 三训练种子独立复验\n",
          f"9111、9112、9113，各方法每 Seed 500 条 C2。新增 {extra/3600:.5f} GPU·h，累计 {out['total_GPU_hours']:.5f}。所有臂分别统计。\n",
          "| 方法 | 相对 MLE 三个 Seed pp | 均值 | SD | 95% CI | Holm p | 裁决 |",
          "| --- | --- | --- | --- | --- | --- | --- |"]
    for m,x in evidence.items():
        z=x["ALIGNN/joint/MLE"]
        note.append(f"| {m} | {' / '.join(f'{v:+.2f}' for v in z['paired'])} | {z['mean']:+.2f} | {z['sd']:.2f} | [{z['ci95'][0]:+.2f}, {z['ci95'][1]:+.2f}] | {x['holm']:.5f} | {x['decision']} |")
    note += ["","区间以训练 Seed 为单位，逐 Seed 另有请求组配对区间。形成能为代理。"+
                   "独立确认名单为 "+("、".join(shortlist) or "无")+"。","",
                   "[逐方法与 Seed JSON](replication_results.json) · [GPU](logs/gpu_budget.json)。"]
    (stage/"README.md").write_text("\n".join(note)+"\n")
    paths=sorted(x for x in stage.rglob("*") if x.is_file() and not x.is_symlink() and not x.name.endswith(".lock") and x.name!="SHA256SUMS")
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=8) as pool:
        data=pool.map(sha,paths)
        (stage/"SHA256SUMS").write_text("".join(f"{h}  {p.relative_to(stage)}\n" for p,h in zip(paths,data,strict=True)))
