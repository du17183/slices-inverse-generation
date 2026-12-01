"""Compute the frozen P104 comparisons after complete matched endpoint receipts."""
from collections import Counter
from itertools import product
import math
import sys

import numpy as np

from common104 import *
from equivalence_sampler import SEEDS
from evaluation import paired_seed_summary
from equivalent_view_validator import parse

ARMS=("MLE","REVA")
N=300

def numbers(values):
    v=np.asarray(values,dtype=float)
    return dict(mean=float(v.mean()),sd=float(v.std(ddof=1)),values=v.tolist())

def nll_receipt(seed,arm,selected):
    f=H/"checkpoints"/str(seed)/arm/"test_multiview_nll.json"
    data=load(f)
    assert data["weight_sha256"]==selected["sha256"]
    pairs={}
    for row in data["rows"]:
        own=pairs.setdefault(row["structure_id"],{})
        assert row["view"] not in own
        own[row["view"]]=row
    detail=[]
    for g,(a,b) in [(g,(v["A0"],v["A1"])) for g,v in sorted(pairs.items())]:
        assert a["tokens"]==b["tokens"]
        x,y=float(a["full_nll"]),float(b["full_nll"])
        n=a["tokens"]
        detail.append(dict(seed=seed,arm=arm,structure_id=g,original_nll_full=x,alt_nll_full=y,
                           original_nll_token=x/n,alt_nll_token=y/n,nll_gap_token=(y-x)/n,
                           absolute_gap_token=abs(y-x)/n,variance_token=(x-y)**2/(4*n*n),
                           finite_log_mass=np.logaddexp(-x,-y),original_log_mass=-x,alt_log_mass=-y,tokens=n))
    assert len(detail)==238
    keys=("original_nll_full","alt_nll_full","original_nll_token","alt_nll_token","nll_gap_token",
          "absolute_gap_token","variance_token","finite_log_mass","original_log_mass","alt_log_mass")
    result={k:float(np.mean([r[k] for r in detail])) for k in keys}
    result.update(seed=seed,arm=arm,n=len(detail),max_gap_token=max(r["absolute_gap_token"] for r in detail))
    return result,detail

def main():
    assert (M/"gpu_pipeline_complete.txt").is_file() and (M/"offline_pipeline_complete.txt").is_file()
    archived={}
    validation=[]
    nll_detail=[]
    metric_rows=[]
    training=[]
    generation_raw=[]
    for seed,arm in product(SEEDS,ARMS):
        key=f"{seed}_{arm}"
        ckpt=H/"checkpoints"/str(seed)/arm
        train=load(ckpt/"done.json")
        gen=load(H/"generated"/key/"done.json")
        scoring=load(D/"analysis"/f"{key}.json")
        r=load(D/"analysis"/f"{key}_requests.json")
        full=load(M/"cases.json")[key]
        assert (train["selected"]["sha256"],gen["weight_sha"],full["sha256"]) == (full["sha256"],)*3
        assert len(r)==gen["count"]==N
        assert len({q["sample_id"] for q in r})==N
        n,detail=nll_receipt(seed,arm,train["selected"])
        nll_detail.extend(detail)
        validation.append(n)
        t=train["totals"]
        training.append(dict(seed=seed,arm=arm,card=train["card"],updates=train["updates"],train_tokens=t["tokens"],
                             structure_exposures=t["exposures"],distinct_structure_groups=20000,
                             distinct_views_seen=20000,alternative_views_seen=t["views"],
                             alternative_exposure_fraction=t["views"]/20000,
                             selected_step=train["selected"]["step"],selected_dev_nll=train["selected"]["dev_nll"],
                             update_cuda_s=t["event_s"],update_wall_s=t["update_wall_s"],training_wall_s=train["wall_s"],
                             training_peak_allocated_bytes=train["peak_allocated_bytes"],training_peak_reserved_bytes=train["peak_reserved_bytes"],
                             checkpoint_sha=full["sha256"]))
        assert scoring["counts"]["n"]==N
        u=scoring["measures"]["ALIGNN"].get("points",{})
        p=scoring["measures"]["P0"].get("points",{})
        e=scoring["counts"]
        seconds=[b["held_segment_s"] for b in gen["times"]]
        ets=[b["gpu_event_s"] for b in gen["times"]]
        v=dict(seed=seed,arm=arm,requests=N,reasonable_unique_pct=u["unique"],
              common_novel_pct=u["novel"],cif_success_pct=e["reasonable"]/N*100,
              any_CIF_written_pct=sum(x["cif_written"] for x in r)/N*100,
              reconstruction_success=e["reasonable"],native_graph_pass_pct=e["native"]/N*100,
              eos_failure_pct=sum(x["first_eos"] is None for x in r)/N*100,
              parameterized_pct=e["nonCIF_params"]/N*100,
              E2_coverage=e["E2"],E2_unresolved=e["e2_unknown"],E3_coverage=e["E3"],
              unique_compositions=e["unique_compositions"],pairwise_geometry_diversity=e["geometry_diversity"],
              repeat_per_reasonable_pct=(e["reasonable"]-u["unique"]*N/100)/e["reasonable"]*100 if e["reasonable"] else None,
              ALIGNN_joint_pct=u["joint"],P0_joint_pct=p["joint"],
              ALIGNN_valid=scoring["measures"]["ALIGNN"]["n_measured"],P0_valid=scoring["measures"]["P0"]["n_measured"],
              node_histogram=e["nodes"],status_histogram=e["status"],geometry_match_wall_s=scoring["struct_match_wall_s"],
              generation_wall_s=gen["wall_s"],sample_blocks_wall_s=sum(seconds),sample_blocks_cuda_event_s=sum(ets),
              batch20_p50_wall_s=float(np.percentile(seconds,50)),batch20_p95_wall_s=float(np.percentile(seconds,95)),
              generation_peak_allocated_bytes=gen["peak_allocated_bytes"],generation_peak_reserved_bytes=gen["peak_reserved_bytes"],
              reasonable_unique_per_GPU_min=(u["unique"]*N/100)/(gen["wall_s"]/60),
              novel_reasonable_unique_per_GPU_min=(u["novel"]*N/100)/(gen["wall_s"]/60))
        edges=Counter()
        for q in r:
            if q["reasonable"]:
                graph=parse(q["raw"])
                edges[str(len(graph.edges)) if graph else "UNRESOLVED"]+=1
        v["edge_histogram"]=dict(edges)
        archived[seed,arm]=scoring
        metric_rows.append(v)
        generation_raw.extend(r)
    assert len({r["sample_id"] for r in generation_raw})==1800
    for field in ("seed","sample_id","status","request_id","checkpoint_sha256"):
        assert all(field in r for r in generation_raw)
    pfields=("reasonable_unique_pct","common_novel_pct","cif_success_pct","E2_coverage","E3_coverage","ALIGNN_joint_pct","P0_joint_pct",
             "repeat_per_reasonable_pct","pairwise_geometry_diversity","unique_compositions", "eos_failure_pct")
    ab={a:{k:numbers([r[k] for r in metric_rows if r["arm"]==a]) for k in pfields} for a in ARMS}
    aff={k:paired_seed_summary(ab["REVA"][k]["values"],ab["MLE"][k]["values"]) for k in pfields}
    for k in pfields:
        m=ab["MLE"][k]["mean"]
        aff[k]["relative_to_MLE_pct"]=None if m==0 else 100*aff[k]["mean"]/m
    for outcome,label in (("reasonable_unique_pct","ALIGNN_unique"),("common_novel_pct","ALIGNN_novel"),
                          ("ALIGNN_joint_pct","ALIGNN_joint"),("P0_joint_pct","P0_joint")):
        delta=[]
        for seed in SEEDS:
            with np.load(D/"analysis"/f"{seed}_REVA_bootstrap.npz") as a, np.load(D/"analysis"/f"{seed}_MLE_bootstrap.npz") as b:
                delta.append(a[label]-b[label])
        raw=np.mean(delta,axis=0)
        point=aff[outcome]["mean"]
        aff[outcome]["block_bootstrap_aux_raw95"]=np.quantile(raw,[.025,.975]).tolist()
        aff[outcome]["block_bootstrap_aux_centered95"] = np.quantile(raw-raw.mean()+point,[.025,.975]).tolist()
    nd={a:{} for a in ARMS}
    for a in ARMS:
        for k in ("original_nll_token","alt_nll_token","variance_token","nll_gap_token","absolute_gap_token","finite_log_mass","original_nll_full","alt_nll_full"):
            nd[a][k]=numbers([r[k] for r in validation if r["arm"]==a])
    diffs={k:paired_seed_summary(nd["REVA"][k]["values"],nd["MLE"][k]["values"]) for k in nd["REVA"]}
    lease=[load(p) for p in sorted(M.glob("lease_*.json"))]
    assert len(lease)==5 and all(r["status"]=="PASS" and r["contexts_released"] for r in lease)
    clock=Counter()
    for x in lease:clock[x["stage"]]+=x["seconds"]
    assert clock["smoke"]<=360 and clock["train"]<=4680 and clock["sample"]<=1440
    gpuh=sum(clock.values())/3600
    assert gpuh<=2
    iv=diffs["variance_token"]
    prim=aff["reasonable_unique_pct"]
    novel=aff["common_novel_pct"]
    repeat=aff["repeat_per_reasonable_pct"]
    clean=iv["positive"]==0 and iv["ci95"][1]<0
    if prim["mean"]<=0:
        decision,reason="STOP","REVA 改善了重排序表示，但合理唯一率的三 Seed 均差为负"
    elif novel["ci95"][1]<0:
        decision,reason="STOP","共同库外合理唯一率出现方向明确的下降"
    elif repeat["ci95"][0]>0:
        decision,reason="STOP","合理结构内重复率出现方向明确的上升"
    elif clean and prim["positive"]==3 and prim["ci95"][0]>0 and novel["mean"]>=0:
        decision,reason="GO","三 Seed 方向、区间、敏感性与两结构终点达到准入"
    elif clean and prim["mean"]>0:
        decision,reason="CONDITIONAL GO","存在生成正信号，但 Seed 区间或库外护栏尚不足"
    else:
        decision,reason="STOP","未建立敏感性改善与自由生成收益的完整证据"
    save(D/"P104_summary.json",dict(training=training,validation=validation,nll_means=nd,nll_delta=diffs,generation=metric_rows,
             per_arm_generation=ab,paired_generation=aff,num_unique_request_ids=900,total_arm_requests=1800,
             gpu_h=gpuh,lease_GPU_seconds=dict(clock), leases=lease,decision=decision,reason=reason))
    emit(R/"P104_invariance_per_structure.csv",nll_detail)
    emit(R/"P104_invariance_by_seed.csv",validation)
    emit(R/"P104_training_by_seed.csv",training)
    emit(R/"P104_generation_by_seed.csv",metric_rows)
    emit(R/"P104_generation_all_requests.csv",generation_raw)
    print(decision,reason,gpuh,flush=True)

if __name__=="__main__":
    main()
