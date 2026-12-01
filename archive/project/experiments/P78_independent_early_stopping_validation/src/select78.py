"""Seal dev-only selection, then allocate and instantiate test requests."""
from collections import defaultdict
from pathlib import Path
import json
import math
import statistics

from common78 import ARMS,CORE,METHOD,OLD,OUT,STEPS,case,phase_lock,read,roster,dump,sha,asset_id
from data45 import START_SHA


def choose():
    out=OUT/"manifests/P78_checkpoint_selection.json"
    assert not out.exists() and not (OUT/"manifests/test_requests.json").exists()
    lock=read(OUT/"configs/execution_lock.json")
    dev=read(OUT/"dev/analysis/metrics.json")
    receipt=read(OUT/"dev/evaluators/receipt_78.json")
    assert len(dev)==17 and receipt["count"]==17*lock["n_dev"]
    costs=read(OUT/"manifests/historical_training_cost.json")
    base=dev["A0s0000"]["metrics"]["ALIGNN"]["novel"]
    selected={}
    allrows={}
    for a in ARMS:
        panel=[]
        for s in STEPS:
            key=case(a,s)
            rec=dev[key]["metrics"]["ALIGNN"]
            cost=costs[f"{a}s{s:04}"]
            d=dict(step=s,case=key,checkpoint_sha256=cost["checkpoint_sha"],
                inference_weight_sha256=START_SHA if s==0 else cost["checkpoint_sha"],
                novelty_pp=rec["novel"],joint_pp=rec["joint"],diff_strict_from_frozen_pp=rec["novel"]-base,
                guard=rec["novel"]>=base-lock["strict_dev_guard_pp"]-1e-9,
                historical_active_s=cost["synchronized_event_s"],historical_holding_s=cost["held_to_save_s"],
                validation_nll=cost["validation"]["nll"],validation_mae=cost["validation"]["property_mae"])
            panel.append(d)
        mx=max(d["joint_pp"] for d in panel if d["guard"])
        eligible=[q for q in panel if q["guard"] and mx-q["joint_pp"]<lock["tie_gap_pp"]-1e-9]
        best=min(eligible,key=lambda q:(q["historical_active_s"],q["step"]))
        explanation=("Step 0 selected as best eligible option or as frozen fallback"
                      if best["step"]==0 else "Best guard-compliant ALIGNN yield with frozen time tie-break")
        selected[METHOD[a]]=dict(**best,method_arm=a,reason=explanation)
        allrows[METHOD[a]]=panel
    payload=dict(status="FROZEN_BEFORE_TEST",validation_source="P76-X A_val crystal systems, 238 source groups",
               validation_roster_sha256=sha(OUT/"manifests/dev_requests.json"),
               development_results_sha256=sha(OUT/"dev/analysis/metrics.json"),evaluator_sha256=receipt["weights_sha"],
               target=-1.,window_half_width=.35,validation_n=lock["n_dev"],quality_guard_pp=lock["strict_dev_guard_pp"],
               tie_gap_pp=lock["tie_gap_pp"],frozen_novel_pp=base,
               rule="strict guard then highest joined ALIGNN yield; under 1 pp prefer lower observed cumulative CUDA-event time",
               candidates=allrows,selected=selected)
    dump(out,payload)
    digest=sha(out)
    with (OUT/"manifests/P78_checkpoint_selection.sha256").open("x") as f:
        f.write(f"{digest}  manifests/P78_checkpoint_selection.json\n")

    tags=["# 开发请求选步","",
          "使用原验证集晶系来源和 100 条新开发请求。Frozen 严格库外率为 "+f"{base:.2f}%。"+
          "主规则是最多下降 5 个百分点及最高 ALIGNN 联合产出。所有候选及历史 NLL 均只作开发选步。"
          "100 条请求只有 5 个独立采样批，入选检查点仍需独立测试。",
          "",
          "| 方法 | Step | 开发严格库外 % | 开发 ALIGNN 联合 % | 入围 | 历史同步秒 | 选定 |",
          "|---|---:|---:|---:|---|---:|---|"]
    for a,rows in allrows.items():
        for q in rows:
            keep=selected[a]["step"]==q["step"]
            tags.append(f"| {a} | {q['step']} | {q['novelty_pp']:.2f} | {q['joint_pp']:.2f} | {'是' if q['guard'] else '否'} | {q['historical_active_s']:.3f} | {'选定' if keep else '—'} |")
    tags+=["",f"选步 SHA256 为 `{digest}`。封存先于测试请求建立。",
            "",
            "[开发计划](../manifests/dev_requests.json) · [候选及已选权重 SHA](../manifests/P78_checkpoint_selection.json)"]
    (OUT/"reports/P78_checkpoint_selection.md").write_text("\n".join(tags)+"\n")
    print("SEALED",digest,{k:(v["step"],v["joint_pp"],v["novelty_pp"]) for k,v in selected.items()})
    return selected


def models(selected):
    entries={}
    logical={}

    def add(label,a,s,t=.9,scope="main"):
        key="ATs0000" if t==1.08 else case(a,s)
        info=dict(arm="A0" if not s else a,step=s,temperature=t,sha256=asset_id(a,s) if s else START_SHA)
        if key in entries:
            assert entries[key]==info
        else:
            entries[key]=info
        logical[label]=dict(case=key,selected_method_arm=a,step=s,temperature=t,scope=scope,weight_sha256=info["sha256"])
    add("Frozen","A1",0)
    add("Frozen-T","A1",0,1.08)
    for label,q in selected.items():
        add(label,q["method_arm"],q["step"])
    assert tuple(logical)==CORE
    return entries,logical,add


def next_test(selected):
    phase=OUT/"manifests/P78_checkpoint_selection.json"
    assert not (OUT/"manifests/test_requests.json").exists()
    assert (OUT/"manifests/P78_checkpoint_selection.sha256").read_text().split()[0]==sha(phase)
    jobs=read(OUT/"logs/gpu_budget.json")
    assert all(j["status"] is not None for j in jobs)
    remaining=3600-sum(j["wall_s"] for j in jobs)
    source=read(OUT/"configs/dev_dispatch.json")
    speeds={}
    load_cost={}
    for c in ("5","6"):
        samples=[]
        overhead=[]
        for key in source["cases"][c]:
            v=read(OUT/"dev/generation"/key/"done.json")
            assert v["count"]==100 and len(v["timings"])==5
            samples += [r["held_segment_s"] for r in v["timings"]]
            overhead.append(v["wall_s"]-sum(r["held_segment_s"] for r in v["timings"]))
        speeds[c]=max(source["bench_20_s"][c],statistics.quantiles(samples,n=10)[-1])
        load_cost[c]=max(10.,statistics.quantiles(overhead,n=10)[-1])
    extras=[]
    bs=selected["BSP"]["step"]
    if bs!=selected["BSP-Shuffled"]["step"]:
        extras.append(("Matched-Shuffled","A4",bs))
    extras += [("Historic-BSP500","A3",500),("Historic-K2-1000","A2",1000)]
    for n in range(500,99,-20):
        for limit in range(len(extras),-1,-1):
            entries,logical,add=models(selected)
            for label,a,s in extras[:limit]:
                add(label,a,s,scope="exploratory")
            assigned={c:[] for c in speeds}
            estimate={c:0. for c in speeds}
            for k in entries:
                c=min(estimate,key=lambda c:estimate[c]+speeds[c]*n/20+load_cost[c])
                assigned[c].append(k)
                estimate[c]+=speeds[c]*n/20+load_cost[c]
            caps={c:math.ceil(1.40*x+75) for c,x in estimate.items() if assigned[c]}
            if sum(caps.values())+10<=remaining:
                phase_lock("test",n,entries)
                dump(OUT/"manifests/test_arms.json",logical)
                dump(OUT/"configs/test_dispatch.json",dict(cases=assigned,per_card_lease_s=caps,n=n,
                     actual_dev_gpu_s=3600-remaining,remaining_before_test_s=remaining,bench20_quantile_s=speeds,
                     skipped_optional=[x[0] for x in extras[limit:]],estimated_wall_s=estimate,
                     development_selection_sha256=sha(phase)))
                print("TEST LOCKED",n,len(entries),caps)
                return
    raise TimeoutError("Remaining authorization cannot cover six paired arms at the minimum budget")


if __name__=="__main__":
    next_test(choose())
