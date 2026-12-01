"""Matched MAP-Elites search and fresh-only reward audit."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
for folder in ("repositories/SLICES-v4.0.2/src","experiments/P16_constraint_validation/src"):
    sys.path.insert(0,str(ROOT/folder))
import slices.core
import generate

import argparse
import time
from collections import defaultdict
import numpy as np
import torch
from archive34 import Archive,Reference,controls,cutoff,summarize
from descriptor34 import Descriptor
from gen34 import generated,verify_prefix
from constraints import Grammar
from gpu30 import GPU
from io34 import A,B,DATA,HERE,PLAN,STOI,EOS,read,dump,rng,rngseed
from model24 import load_m1
from pipeline30 import Pipeline,choose_cpus
from rewards34 import condition_bank,describe,compact


def requests(condition,n,offset=0):
    return [dict(candidate_id=j+offset,condition={"formation_energy_per_atom":condition["target"]},
             target_system=condition["system"],condition_id=condition.get("condition_id","q")) for j in range(n)]


def branch(g,archive,arm,key,batch):
    gen=rng("mutation",key,arm,batch)
    parents=list(archive.cells.values())
    prefix=[[] for _ in range(A["batch"])]
    log=[]
    for i in range(len(prefix)):
        frac=.5 if arm=="Q4" else A["cut_fractions"][gen.integers(len(A["cut_fractions"]))]
        src=None
        for j in gen.permutation(len(parents)):
            z=parents[j]
            h=z["raw"]
            try:
                tokens=cutoff(h["token_ids"][:h["first_eos"]+1],frac,g)
            except RuntimeError:
                continue
            verify_prefix(g,tokens,reference=True)
            prefix[i]=tokens
            src=z["sample_id"]
            break
        log.append(dict(slot=i,parent=src,fraction=frac,prefix_tokens=len(prefix[i]),
                        fallback=src is None))
    return prefix,log


def one_pool(pool,gpu,m,g,model,root,desc,key,system):
    cond=dict(target=-1.0,system=system,condition_id=f"qd:{key}")
    ref=Reference()
    warm=None
    results={}
    for arm in ("fresh","Q4","Q5"):
        leaf=root/arm
        leaf.mkdir(parents=True)
        archive=Archive(desc,ref)
        rounds=[]
        for j in range(A["candidate_budget"]//A["batch"]):
            start=time.monotonic()
            if j==0 and warm is not None:
                records,timing=warm
                t0=timing["end_to_end_batch_s"]
                parent=[]
            else:
                gpu.validate()
                if arm=="fresh" or j==0:
                    ps=None
                    parent=[]
                else:
                    ps,parent=branch(g,archive,arm,key,j)
                code=f"{key}:{arm}:{j}"
                rr=requests(cond,A["batch"],j*A["batch"])
                t=generated(m,g,pool,leaf/f"batch{j:02}",rr,rngseed("map",key,j),"C2",model["sha256"],code,prefix=ps)
                records=sorted(pool.drain(),key=lambda r:r["candidate_id"])
                assert len(records)==A["batch"]
                t0=None
            for r in records:
                archive.add(r)
            endwall=time.monotonic()-start
            if t0 is None:
                timing=dict(t,end_to_end_batch_s=endwall,cpu_work_s=sum(r["worker_cpu_s"] for r in records),
                    reconstruction_cpu_s=sum(r.get("stage_wall",{}).get("reconstruct_s",0) for r in records))
                if j==0:
                    warm=records,timing
            if j==0 and arm!="fresh":
                dump(leaf/"shared_warm_batch.json",dict(source=f"{key}:fresh:0",candidates=[r["sample_id"] for r in records]))
            rounds.append(dict(index=j,timing=timing,requests=records,selection=parent,
               archive_size=len(archive.cells),unique_total=len(archive.eligible),
               occupied=[list(k) for k in archive.cells], archive_items=[x["sample_id"] for x in archive.cells.values()]))
            if (sum(v["timing"]["forward_calls"] for v in rounds)>A["forward_cap"] or
                sum(v["timing"]["padded_model_slots"] for v in rounds)>A["token_cap"] or
                sum(v["timing"]["end_to_end_batch_s"] for v in rounds)>A["wall_cap_s"]):
                raise RuntimeError("Frozen per-arm search cap exceeded")
        dump(leaf/"rounds.json",rounds)
        dump(leaf/"archive.json",dict(cells=[{k:v for k,v in x.items() if k!="raw"} for x in archive.cells.values()],
             events=archive.receipts,all_structural_ids=[x["sample_id"] for x in archive.eligible]))
        results[arm]=(rounds,archive)
        print("MAP",key,arm,rounds[-1]["archive_size"],rounds[-1]["unique_total"],flush=True)
    return results


def evaluation(root,results,desc,key):
    ref=Reference()
    stats=[]
    for basis,metric in (("candidate",None),("token","padded_model_slots"),("wall","end_to_end_batch_s")):
        cap=min(sum(q["timing"][metric] for q in rounds) for rounds,_ in results.values()) if metric else A["candidate_budget"]
        for method,(rounds,full) in results.items():
            partial=Archive(desc,ref)
            used=[]
            for q in rounds:
                amount=q["timing"][metric] if metric else len(q["requests"])
                if sum(v["timing"][metric] if metric else len(v["requests"]) for v in used)+amount>cap+1e-9:
                    break
                used.append(q)
                for r in q["requests"]:
                    partial.add(r)
            t=time.monotonic()
            n=A["portfolio_size"]
            portfolio=controls(partial,n,key) if method=="fresh" else {method:list(partial.cells.values())[:n]}
            select_wall=time.monotonic()-t
            for label,items in portfolio.items():
                raw=sum((v["requests"] for v in used),[])
                reasonable=sum(r["reasonable"] for r in raw)
                q=summarize(items)
                q.update(pool=key,method=label,basis=basis,cap=cap,requests=len(raw),reasonable=reasonable,
                         reconstructed=sum(r["full_reconstruction"] for r in raw),all_structural_uniques=len(partial.eligible),
                         emitted_slices=len({r["slices"] for r in raw if r["readout_status"]=="OK"}),
                         all_occupied=len(partial.cells),all_novel=sum(x["novel"] for x in partial.eligible),
                         selection_s=select_wall,metrics={f:sum(v["timing"].get(f,0) for v in used)
                                  for f in list(used[0]["timing"]) if isinstance(used[0]["timing"][f],(float,int))} if used else {})
                q["coverage"]=q["occupied"]/A["grid"]**2
                if q["metrics"]:
                    q["unique_per_min"]=60*q["all_structural_uniques"]/(q["metrics"]["end_to_end_batch_s"]+select_wall)
                stats.append(q)
    dump(root/"metrics.json",stats)
    return stats


def run(uuid):
    assert (HERE/"config/frozen.sha256").exists()
    gate=read(DATA/"map_cpu_gate.json")
    assert gate["passed"]
    g=Grammar(STOI)
    gpu=GPU(uuid,HERE/"logs/map_audit_gpu.csv")
    root=HERE/"runs/map"
    desc=Descriptor(read(DATA/"behavior_pca.json"))
    p=None
    try:
        p=Pipeline(HERE/"runtime/map",PLAN["gpu"]["workers"],PLAN["gpu"]["cpu_queue"],choose_cpus(0,PLAN["gpu"]["workers"]))
        m,ident=load_m1("eform",PLAN["model_seed"])
        m.eval().cuda()
        map_start=gpu.elapsed()
        stats=[]
        for idx,system in enumerate(A["pools"]):
            key=f"pool{idx}"
            leaf=root/key
            results=one_pool(p,gpu,m,g,ident,leaf,desc,key,system)
            stats+=evaluation(leaf,results,desc,key)
        dump(DATA/"map_pilot.json",dict(weights=ident,statistics=stats,stage_seconds=gpu.elapsed()-map_start))
        base=HERE/"runs/reward_audit"
        over=defaultdict(list)
        details={}
        audit_start=gpu.elapsed()
        for mode in ("C0","C2"):
            merged=[]
            costs=[]
            for index,cond in enumerate(condition_bank()[:B["audit_groups"]]):
                gpu.validate()
                arr=requests(cond,B["audit_group_size"],index*B["audit_group_size"])
                t=generated(m,g,p,base/mode/f"g{index:03d}",arr,rngseed("audit_new",index),mode,ident["sha256"],
                            f"reward-audit-{mode}-{index:03d}")
                r=sorted(p.drain(),key=lambda row:row["candidate_id"])
                assert len(r)==len(arr)
                costs.append(t)
                for row in r:
                    over[f"{mode}:{row['condition_id']}"].append(row)
                merged+=r
            dump(base/mode/"outcomes.json",merged)
            details[mode]=costs
        items=describe(over)
        metrics=compact(items)
        selected=[k for k in ("C0","C2") if metrics[f"{k}:{B['train_group']}"]["mixed_fraction"]>=B["mixed_min"]]
        # C0 is the predeclared on-policy training line. C2 remains a variance comparator.
        passing="C0" in selected
        dump(DATA/"fresh_reward_groups.json",items)
        dump(DATA/"fresh_reward_gate.json",dict(passed=passing,groups=metrics,eligible=selected,selected="C0" if passing else None,
                  weights=ident,costs=details,seconds=gpu.elapsed()-audit_start))
        gpu.validate()
        dump(DATA/"map_audit_receipt.json",dict(held_s=gpu.elapsed(),uuid=uuid,worker_warm_s=p.warm_seconds,trained=False))
        print("REWARD",passing,metrics,flush=True)
    finally:
        if p is not None:
            p.close()
        gpu.finish()

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("uuid")
    run(p.parse_args().uuid)
