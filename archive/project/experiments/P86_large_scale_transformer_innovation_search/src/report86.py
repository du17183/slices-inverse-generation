"""Set-aware paired analysis, candidate selection, and complete final reports."""
import csv
import json
import math
from collections import Counter
import subprocess
import sys

import numpy as np

from core86 import *
from panels86 import write as write_panel
# Resolve the frozen MatterGPT runtime before legacy evaluation extends sys.path.
from probability86 import run as probability_analysis
from stats79 import statx as match79

OUTCOMES=("joint","novel","unique","reasonable","hits")
PROXIES=("ALIGNN","P0")

def md(name,text):
    p=OUT/"reports"/f"P86_{name}.md"
    q=p.with_suffix(".partial")
    q.write_text(text.rstrip()+"\n")
    q.replace(p)

def table(labels,data):
    return "\n".join("| "+" | ".join(map(str,q))+" |" for q in (labels,["---"]*len(labels),*data))

def num(value,digits=2):
    return f"{value:.{digits}f}" if value is not None else "—"

def interval(draws):
    return np.quantile(draws,[.025,.975]).tolist()

def ci(values):
    return f"[{values[0]:+.2f}, {values[1]:+.2f}]"

def signed(x):
    return f"{x:+.2f}"

@cache
def metrics(phase):
    return read(OUT/phase/"analysis/metrics.json")

@cache
def joined(phase,key):
    rows=read(OUT/phase/"analysis"/f"rows_{key}.json")
    assert [r["request"] for r in rows]==[r["request_id"] for r in roster(phase)]
    return rows

def validate_all(phase):
    root=OUT/phase
    cases=manifest(phase)
    requests=roster(phase)
    receipt=read(root/"reconstruction/formal_receipt.json")
    predicted=read(root/"evaluators/receipt_86.json")
    assert receipt["n"]==predicted["count"]==len(cases)*len(requests)
    assert predicted["weights_sha"]=="8cac6193945de611ad9dbfb71b9ebb28a3bdadfd06b9cc409fb34a9c2801e3a6"
    for case,q in cases.items():
        d=root/"generation"/case
        blocks=sorted(d.glob("block_*.json"))
        records=[]
        for path in blocks:
            a=read(path)
            assert a["weight_sha"]==q["sha256"]
            records.extend(a["records"])
        assert [r["request_id"] for r in records]==[r["request_id"] for r in requests]
        assert len({r["sample_id"] for r in records})==len(requests)
        assert all(r["checkpoint_sha"]==q["sha256"] for r in records)
        joined(phase,case)
    return receipt

def pair(a,b,draws_a,draws_b):
    d=float(a-b)
    diff=draws_a-draws_b
    assert diff.shape==(BOOT,)
    centered=diff-diff.mean()+d
    return dict(A=float(a),B=float(b),delta_pp=d,relative_pct=d*100/abs(b) if b else None,
                raw95=interval(diff),ci95=interval(centered)),diff

def regular(phase,owners):
    out={}
    tapes={}
    score=metrics(phase)
    with np.load(OUT/phase/"analysis/boot_tapes.npz",allow_pickle=False) as z:
        for mode,group in owners.items():
            out[mode]={}
            for name,left in group.items():
                if name in ("MLE","Frozen","FrozenT1.08"):
                    continue
                out[mode][name]={}
                comparisons={b:group[b] for b in ("MLE","K2","FrozenT1.08") if b in group and name!=b}
                for other,right in comparisons.items():
                    values={}
                    for proxy in PROXIES:
                        values[proxy]={}
                        for k in OUTCOMES:
                            tag=f"{mode}/{name}/{other}/{proxy}/{k}"
                            a,b=(score[x]["metrics"][proxy][k] for x in (left,right))
                            values[proxy][k],tapes[tag]=pair(a,b,z[f"{left}/{proxy}/{k}"],z[f"{right}/{proxy}/{k}"])
                    out[mode][name][other]=values
    return out,tapes

def same_size_test(keys,n):
    match79.DESIGN=dict(bootstrap_reps=BOOT,bootstrap_seed=BOOT_SEED)
    ans={}
    for key in set(keys):
        rows=joined("test",key)[:n]
        assert all(all(x<i for x in r["assoc"]) for i,r in enumerate(rows))
        w,idx=match79.grouped_boot(rows,BOOT_SEED)
        ans[key]={p:match79.get_tape(rows,p,.35,None,"common",w,idx) for p in PROXIES}
    return ans

def comparative():
    owners=read(OUT/"manifests/test_owners.json")
    comparison,draws=regular("test",owners)
    if (OUT/"manifests/c0_owners.json").exists():
        c0=read(OUT/"manifests/c0_owners.json")
        one,z=regular("c0",{"c0":c0})
        comparison.update(one)
        draws.update(z)
        n=len(roster("c0"))
        x=same_size_test(c0.values(),n)
        a0=metrics("c0")
        with np.load(OUT/"c0/analysis/boot_tapes.npz",allow_pickle=False) as z:
            ref=c0["MLE"]
            for m,k in c0.items():
                if m in ("Frozen","MLE"):
                    continue
                c=a0[k]["metrics"]["ALIGNN"]["unique"]-a0[ref]["metrics"]["ALIGNN"]["unique"]
                aa,bb=x[k]["ALIGNN"],x[ref]["ALIGNN"]
                res,arr=pair(aa[0]["unique"],bb[0]["unique"],aa[1]["unique"],bb[1]["unique"])
                c0_draw=z[f"{k}/ALIGNN/unique"]-z[f"{ref}/ALIGNN/unique"]
                difference=res["delta_pp"]-c
                d=arr-c0_draw
                comparison["c0"][m]["interaction"]=dict(delta_C2_subset=res["delta_pp"],delta_C0=c,
                   delta_C2_minus_C0=difference,ci95=interval(d-d.mean()+difference),
                   C2_subset_MLE=bb[0]["unique"],C2_subset_arch=aa[0]["unique"],
                   C0_MLE=a0[ref]["metrics"]["ALIGNN"]["unique"],C0_arch=a0[k]["metrics"]["ALIGNN"]["unique"])
                draws[f"interaction/{m}/reasonable_unique"]=d
    dump(OUT/"manifests/paired_comparisons.json",comparison)
    np.savez_compressed(OUT/"manifests/paired_bootstrap_raw.npz",**draws)
    return owners,comparison

def efficiency(owners):
    plan=read(OUT/"configs/compute_lock.json")
    train=[]
    for arm in plan["arms"]:
        folder=OUT/"training"/arm
        done=read(folder/"done.json")
        trace=[json.loads(q) for q in (folder/"updates.jsonl").read_text().splitlines()]
        warm_path=folder/"warmup.jsonl"
        warm=[json.loads(q) for q in warm_path.read_text().splitlines()] if warm_path.exists() else []
        assert [q["step"] for q in trace]==list(range(1,done["step"]+1))
        assert len(warm)==done.get("auxiliary_warmup_updates",0)
        for p in (*sorted(folder.glob("step_*.json")),*(folder/f"{name}.json" for name in ("tokens","clock","clock120") if (folder/f"{name}.json").exists())):
            r=read(p)
            ts=r["totals"]
            evidence=warm+trace[:r["step"]]
            forward_calls=sum(q["model_calls"] for q in evidence)
            backward_calls=sum(q["backward_calls"] for q in evidence)
            train.append(dict(method=arm,checkpoint=p.stem,step=r["step"],parameters=done["parameters"],added=done["new_parameters"],
                trainable=done["trainable"],validation_nll=r["validation"]["nll"],validation_token_count=r["validation"]["valid_tokens"],validation_accuracy=r["validation"].get("accuracy"),
                main_tokens=ts["tokens"],auxiliary=ts["auxiliary_tokens"],exposures=ts["exposures"],effective_epochs=ts["exposures"]/20000,
                optimizer_updates=len(evidence),train_forward_calls=forward_calls,train_backward_calls=backward_calls,
                event_s=ts["gpu_event_s"],over_60s=ts["gpu_event_s"]-60 if p.stem=="clock" else None,
                synchronized_wall_s=ts["step_wall_s"],tokens_per_event_s=ts["tokens"]/ts["gpu_event_s"] if ts["gpu_event_s"] else None,
                hold_s=done["wall_s"],allocated_GiB=done["peak_allocated_bytes"]/2**30,reserved_GiB=done["peak_reserved_bytes"]/2**30,card=done["card"]))
    csv_out(OUT/"reports/P86_training_resources.csv",train)
    last={q["method"]:q for q in train if q["step"]==read(OUT/"training"/q["method"]/"done.json")["step"] and q["checkpoint"].startswith("step_")}
    groups={}
    for budget,modes in owners.items():
        for arm,key in modes.items():
            score=metrics("test")[key]
            a,b=(score["metrics"][p] for p in PROXIES)
            info=manifest("test")[key]
            g=read(OUT/"test"/"generation"/key/"done.json")
            train_selected=next((z for z in train if z["method"]==arm and z["step"]==info["step"]),None)
            groups[budget,arm]=dict(budget=budget,method=arm,physical_case=key,n=score["n"],step=info["step"],checkpoint_sha256=info["sha256"],
              main_tokens=info["tokens"],training_exposures=info["exposures"],auxiliary_tokens=info.get("auxiliary_tokens",0),training_event_s=info["gpu_event_s"],
              training_card=info["card"],full_training_peak_GiB=last[arm]["allocated_GiB"] if arm in last else None,
              validation_nll=train_selected["validation_nll"] if train_selected else None,reasonable_pp=a["reasonable"],
              unique_pp=a["unique"],common_novel_pp=a["novel"],expansion_unknown=score["common_reference_unknown"],
              duplicate_pp=score["duplicate_pp"],finetune_match_pp=score["own_train_match"],E2=score["graph"]["e2_unique"],E3=score["graph"]["e3_unique"],
              geometry=score["graph"]["geometry_mean"],geometry_n=score["graph"]["geometry_n"],
              ALIGNN_joint_pp=a["joint"],P0_joint_pp=b["joint"],ALIGNN_Coverage_pp=a["coverage"],P0_Coverage_pp=b["coverage"],
              ALIGNN_Hit_pp=a["hits"],P0_Hit_pp=b["hits"],ALIGNN_MAE=a["mae"],P0_MAE=b["mae"],
              GPU_decode_s=score["decode_s"],GPU_case_wall_s=g["wall_s"],inference_peak_GiB=g["peak_allocated_bytes"]/2**30,
              GPU_event_s=sum(z["gpu_event_s"] for z in g["times"]),KV_Batch20_bytes=g["times"][0]["kv_bytes"],
              other_cache_Batch20_bytes=g["times"][0]["additional_cache_bytes"],CPU_reconstruction_worker_s=score["cpu_worker_s"],
              total_forwards=sum(z["physical_steps"] for z in g["times"]),status_counts=json.dumps(score["status_counts"],sort_keys=True))
    return train,last,groups

def csv_out(path,rows):
    temp=path.with_suffix(".partial")
    with temp.open("w",newline="") as f:
        c=csv.DictWriter(f,list(rows[0]))
        c.writeheader()
        c.writerows(rows)
    temp.replace(path)

def diagnostics():
    p=OUT/"manifests/diagnostic_status.json"
    if not p.exists() or not (OUT/"diag/analysis/cpu_receipt.json").exists():
        return None
    d=read(p)
    n=d["n"]
    partner=d["test_case"]
    aa=same_size_test([partner],n)[partner]
    z=metrics("diag")["without-module"]["metrics"]
    extra={}
    arr={}
    with np.load(OUT/"diag/analysis/boot_tapes.npz",allow_pickle=False) as off:
        for k in PROXIES:
            extra[k]={}
            for metric in OUTCOMES:
                extra[k][metric],arr[f"{k}/{metric}"]=pair(aa[k][0][metric],z[k][metric],aa[k][1][metric],off[f"without-module/{k}/{metric}"])
    dump(OUT/"manifests/diagnostic_paired.json",dict(**d,comparison=extra))
    np.savez_compressed(OUT/"manifests/diagnostic_paired_raw.npz",**arr)
    return dict(**d,comparison=extra)

def include_c0(g,validation):
    all_rows=[*g.values()]
    if "c0" in validation:
        c0s=read(OUT/"manifests/c0_owners.json")
        for arm,name in c0s.items():
            score=metrics("c0")[name]
            q=g["selected",arm].copy()
            a,b=(score["metrics"][k] for k in PROXIES)
            y=read(OUT/"c0"/"generation"/name/"done.json")
            q.update(budget="c0",n=score["n"],reasonable_pp=a["reasonable"],unique_pp=a["unique"],common_novel_pp=a["novel"],
                expansion_unknown=score["common_reference_unknown"],duplicate_pp=score["duplicate_pp"],
                finetune_match_pp=score["own_train_match"],E2=score["graph"]["e2_unique"],E3=score["graph"]["e3_unique"],
                geometry=score["graph"]["geometry_mean"],geometry_n=score["graph"]["geometry_n"],
                ALIGNN_joint_pp=a["joint"],P0_joint_pp=b["joint"],ALIGNN_Coverage_pp=a["coverage"],P0_Coverage_pp=b["coverage"],
                ALIGNN_Hit_pp=a["hits"],P0_Hit_pp=b["hits"],ALIGNN_MAE=a["mae"],P0_MAE=b["mae"],GPU_decode_s=score["decode_s"],
                GPU_case_wall_s=y["wall_s"],inference_peak_GiB=y["peak_allocated_bytes"]/2**30,
                GPU_event_s=sum(x["gpu_event_s"] for x in y["times"]),KV_Batch20_bytes=y["times"][0]["kv_bytes"],
                other_cache_Batch20_bytes=y["times"][0]["additional_cache_bytes"],CPU_reconstruction_worker_s=score["cpu_worker_s"],
                total_forwards=sum(x["physical_steps"] for x in y["times"]),status_counts=json.dumps(score["status_counts"],sort_keys=True))
            all_rows.append(q)
    csv_out(OUT/"reports/P86_experiment_summary.csv",all_rows)
    return all_rows

FAMILY = {
    "DepthAttention": "value routing", "SATFormer": "value routing",
    "M3Former": "layer routing", "DCA": "layer routing", "AttnRes": "layer routing",
    "mHC": "residual streams", "VWN": "residual streams", "HiRes": "residual streams",
    "HyperConnections": "residual streams",
    "Differential": "attention contrast",
    "AdaMTP": "future token supervision", "MTPCurriculumForward": "future token supervision",
    "MTPCurriculumReverse": "future token supervision", "FSP": "future token supervision",
    "MBF": "temporal mixing", "MegaEMA": "temporal mixing",
    "DyT": "pointwise operator", "xIELU": "pointwise operator", "SquaredReLU": "pointwise operator",
    "Engram": "associative memory",
}
OLDER = EXP / "P85_transformer_architecture_benchmark"

def above(q):
    return q["delta_pp"] >= 3 and q["ci95"][0] > 0

def guards(q):
    a=q["ALIGNN"]
    return a["novel"]["delta_pp"]>=-2 and a["reasonable"]["delta_pp"]>=-2 and q["P0"]["joint"]["ci95"][1]>=0

def fmt(q):
    return signed(q["delta_pp"])+" "+ci(q["ci95"]) if q else "—"

def compare(c,b,m,ref="MLE",proxy="ALIGNN",k="joint"):
    return c.get(b,{}).get(m,{}).get(ref,{}).get(proxy,{}).get(k)

def adjudicate(owners,c):
    result={}
    sel=owners["selected"]
    data=metrics("test")
    states=read(OUT/"manifests/training_status.json")
    for method in METHODS[2:]:
        st=states[method]
        if method not in sel:
            result[method]=dict(status=st["status"],reason=st.get("reason",""),paths=[])
            continue
        eligible={}
        for b,group in owners.items():
            q=c.get(b,{}).get(method,{}).get("MLE")
            if q and method in group and manifest("test")[group[method]]["step"]>0:
                eligible[b]=dict(guard=guards(q),clear=guards(q) and above(q["ALIGNN"]["joint"]),
                                 marginal=guards(q) and q["ALIGNN"]["joint"]["delta_pp"]>=3 and q["ALIGNN"]["joint"]["ci95"][0]<=0)
        y=data[sel[method]]["metrics"]
        paths=[key for key,q in eligible.items() if q["clear"]]
        marginal=[key for key,q in eligible.items() if q["marginal"]]
        status="REPLICATION CANDIDATE" if paths else "CONDITIONAL GO" if marginal else "STOP"
        main_step=manifest("test")[sel[method]]["step"]
        if main_step==0 and not paths:
            reason="独立开发选择 Step0。等预算训练点单独核算。"
        else:
            reason="训练后点通过预设实验门。" if paths else "门槛内的点差未获得正向区间支持。" if marginal else "未同时满足联合产出、结构和 P0 护栏。"
        result[method]=dict(status=status,reason=reason,paths=paths,selected_step=main_step,
            clean=eligible,primary=y["ALIGNN"]["joint"],novel=y["ALIGNN"]["novel"],second=y["P0"]["joint"])
    def number(m,key,missing):
        return result[m].get(key,missing)
    def budget(m,name):
        k=owners.get(name,{}).get(m)
        return data[k]["metrics"]["ALIGNN"]["joint"] if k else -1.
    def cost(m):
        file=OUT/"training"/m/"done.json"
        if not file.exists():
            return (float("inf"),)*2
        r=read(file)
        return r["new_parameters"],r["peak_allocated_bytes"]
    ranking=sorted(result,key=lambda m:(m not in sel,-number(m,"primary",-1),-number(m,"novel",-1),-number(m,"second",-1),
               -budget(m,"tokens"),-budget(m,"clock"),*cost(m),m))
    picked=[]
    for m in ranking:
        if result[m]["paths"] and all(FAMILY[m]!=FAMILY[other] for other in picked) and len(picked)<3:
            picked.append(m)
    focus=next((m for m in picked if FAMILY[m]!="future token supervision"),None)
    if focus:
        result[focus]["basis"]=result[focus]["paths"][0]
    return dict(arms=result,ranking=ranking,shortlist=picked,diagnostic_focus=focus)

def preliminary(owners,c):
    a=adjudicate(owners,c)
    dump(OUT/"manifests/candidate_shortlist.json",a)
    choice=a["diagnostic_focus"]
    if not choice:
        return
    plan=read(OUT/"configs/compute_lock.json")
    ledger=read(OUT/"logs/gpu_budget.json")
    n=100
    cap=math.ceil(85+(n/20)*plan["c2_batch_reserve_s"]+22)
    if sum(x.get("wall_s",x["reserved_s"] if "reserved_s" in x else 0.) for x in ledger)+cap>AUTH["max_gpu_seconds"]:
        dump(OUT/"manifests/diagnostic_status.json",dict(status="NOT RUN",reason="First round GPU budget"))
        return
    basis=a["arms"][choice]["basis"]
    key=owners[basis][choice]
    q=manifest("test")[key]
    write_panel("diag",{"without-module":dict(q,disabled=True)},roster("test")[:n])
    dump(OUT/"manifests/diagnostic_status.json",dict(status="AUTHORIZED",method=choice,basis=basis,test_case=key,checkpoint_sha256=q["sha256"],n=n))

def engineering():
    rows=[]
    implementation=[]
    st=read(OUT/"manifests/training_status.json")
    for m in METHODS:
        path=OUT/"manifests"/f"cpu_check_{m}.json"
        bench=OUT/"manifests"/f"benchmark_gpu{AUTH['training_cards'][m]}_{m}.json"
        cpu=read(path) if path.exists() else {}
        bg=read(bench)["arms"][m] if bench.exists() else {}
        gpu=bg.get("engineering",{})
        rows.append([m,cpu.get("status","—"),bg.get("status","—"),
                    cpu.get("step0_fp32_max_abs","—"),gpu.get("step0_fp32_max_abs","—"),
                    cpu.get("nonzero_adapters_kv_max_abs","—"),gpu.get("nonzero_adapters_kv_max_abs","—"),
                    len(cpu.get("adapter_gradient_norms",{})),st[m].get("reason","") or ("初次 16 GiB OOM；已保留，复核用相同模型、batch 和精度" if (OUT/"candidates"/m/"initial_16GiB_oom").exists() else "")])
        implementation.append([m,FAMILY.get(m,"control"),st[m]["status"],st[m].get("card","—"),
                                st[m].get("snapshot_updates","—"),st[m].get("warmup","—"),
                                st[m].get("clock60","—"),st[m].get("clock120","—")])
    md("function_preserving_tests","# 函数保持、因果与缓存核对\n\n"+table(
       ("方法","CPU","H20","CPU Step0 max abs","H20 Step0 max abs","CPU 扰动后 KV","H20 扰动后 KV","新增梯度张量","失败证据"),rows)
       +"\n\n[实际回执](../manifests/) · [候选运行日志](../candidates/)。")
    md("implementation_status","# 实现与执行状态\n\n"+table(
       ("方法","机制组","训练状态","物理卡","主模型更新","辅助预热","60秒","120秒"),implementation)
       +"\n\nMuToR 引用 P50/P51 已有同机制结果。B15 的自适应预测跨度依赖第一轮结果，本轮未启动。各候选共享冻结输入，Checkpoint 及工程失败单独保存。")

def data_rows(owners,g,c):
    for m in owners["selected"]:
        x=g["selected",m]
        yield [m,x["step"],x["n"],num(x["reasonable_pp"]),num(x["unique_pp"]),num(x["common_novel_pp"]),
               num(x["ALIGNN_joint_pp"]),num(x["P0_joint_pp"]),num(x["ALIGNN_MAE"],4),num(x["P0_MAE"],4),
               x["E2"],x["E3"],num(x["geometry"],4),fmt(compare(c,"selected",m)),
               fmt(compare(c,"selected",m,"K2")),fmt(compare(c,"selected",m,"FrozenT1.08"))]

def list_names(items):
    return "、".join(items) or "无"

def generate_reports(owners,c,a,train,last,g,pairs,r):
    cards=read(OUT/"logs/gpu_budget.json")
    assert all(q["status"] is not None and "wall_s" in q for q in cards)
    held=sum(x["wall_s"] for x in cards)
    assert 0<held<=AUTH["max_gpu_seconds"]
    entries=include_c0(g,r)
    ranking=a["ranking"]
    names=a["shortlist"]
    overall="GO FOR INDEPENDENT REPLICATION" if names else ("CONDITIONAL GO" if any(v["status"]=="CONDITIONAL GO" for v in a["arms"].values()) else "STOP")
    t=table(("模型","选步","请求","合理%","合理唯一%","共同库外%","ALIGNN 联合%","P0 联合%","ALIGNN MAE","P0 MAE","E2","E3","几何距离",
             "相对 MLE Δ与95%区间 pp","相对 K2","相对 Frozen T1.08"),data_rows(owners,g,c))
    c0tab=[]
    for x in entries:
        if x["budget"]=="c0":
            z=c.get("c0",{}).get(x["method"],{}).get("interaction",{})
            c0tab.append([x["method"],x["n"],num(x["unique_pp"]),num(x["common_novel_pp"]),num(z.get("C2_subset_arch")),
                          num(z.get("delta_C2_minus_C0")),ci(z["ci95"]) if z else "—"])
    md("generation_results","# 独立请求的生成结果\n\n"+t+"\n\n## 同尺寸 C0/C2 诊断\n\n"+table(
       ("方法","C0 请求","C0 合理唯一%","C0 共同库外%","C2 对齐子集合理唯一%","相对 MLE 差上差 pp","95%区间"),c0tab)
       +"\n\n全请求失败保留于分母。C0 与 C2 子集按原批对齐再计算集合。ALIGNN 与 P0 为代理。几何指标及重复率见 [完整版本](P86_experiment_summary.csv)。")
    md("training_results","# 相同监督合同下的训练与选步\n\n"+table(
       ("方法","最终更新","验证 NLL","总参数","新增参数","有效主 Token","辅助 Token","峰值 allocated GiB","实际训练调用持卡秒"),
       ([m,x["step"],num(x["validation_nll"],5),x["parameters"],x["added"],x["main_tokens"],x["auxiliary"],
         num(x["allocated_GiB"],3),num(x["hold_s"],3)] for m,x in last.items()))+"\n\n"+table(
       ("方法","快照","更新","验证 NLL","主 Token","辅助 Token","优化步","训练 forward","训练 backward","更新事件秒"),
       ([x["method"],x["checkpoint"],x["step"],num(x["validation_nll"],5),x["main_tokens"],x["auxiliary"],x["optimizer_updates"],
          x["train_forward_calls"],x["train_backward_calls"],num(x["event_s"],6)] for x in train))
       +"\n\n[资源 CSV](P86_training_resources.csv) · [开发选步](../manifests/selection.json)。")
    bud=table(("方法","预算","更新","有效主 Token","辅助 Token","CUDA s","相对 MLE Δ及95%区间 pp","ALIGNN 联合%","P0 联合%","批20推理秒","额外缓存 KiB"),
       ([m,b,x["step"],x["main_tokens"],x["auxiliary_tokens"],num(x["training_event_s"],4),fmt(compare(c,b,m)),
          num(x["ALIGNN_joint_pp"]),num(x["P0_joint_pp"]),num(x["GPU_event_s"]/(x["n"]/20),4),
          num(x["other_cache_Batch20_bytes"]/1024,2)] for (b,m),x in g.items() if b!="selected"))
    missing=[m for m in last if m not in owners.get("clock",{}) or m not in owners.get("clock120",{})]
    md("equal_budget_results","# 等 Token 与等 CUDA 时钟\n\n"+bud+"\n\n"+
       "60 或 120 秒对应第一次实测越过该点的更新。以下方法缺少至少一个时钟正式生成回执　"
       +list_names(missing)+"。训练保留已有实际越点快照，估计时钟缺值不插补。CUDA 时间与总持卡时间分开。共享干扰和 CPU 重构时间见 [资源回执](P86_resource_receipt.md)。")
    ranks=table(("排序","方法","机制组","状态","选步结果","适用预算","是否推荐复验","原因"),
       ([i,m,FAMILY[m],a["arms"][m]["status"],num(a["arms"][m].get("primary")),list_names(a["arms"][m]["paths"]),
         "是" if m in names else "否",a["arms"][m]["reason"]] for i,m in enumerate(ranking,1)))
    md("candidate_ranking","# 单训练 Seed 排名\n\n"+ranks+"\n\n排名依次采用 C2 选步联合、共同库外、P0、等 Token、等时、参数与显存。按机制族最多保留一个进入建议名单。")
    costs={m:next((r["wall_s"] for r in cards if r["work"][1:]==["train",m] and r["status"]==0),0.)
           for m in ("MLE","K2",*names)}
    second_training_s=3*sum(costs.values())
    second_calibration_s=3*sum(q["wall_s"] for q in cards if "AdaMTP" in names and q["work"]==["entropy86.py"])
    per_dev=4*200
    per_test=500
    second_gen_s=0.
    for m in costs:
        per_batch=g["selected",m]["GPU_decode_s"]/(g["selected",m]["n"]/20.)
        second_gen_s+=3*(per_dev+per_test)/20.*per_batch
    for m in ("Frozen","FrozenT1.08"):
        second_gen_s+=3*(200+500)/20.*g["selected",m]["GPU_decode_s"]/(g["selected",m]["n"]/20.)
    second_reserve=(second_training_s+second_calibration_s+second_gen_s)*1.30/3600.
    md("second_stage_preregister","# 第二阶段独立复验草案\n\n"
       +"状态 DRAFT / GPU 未授权。候选建议为 "+list_names(names)+"。"
       +"若单独获批，固定 D20000、共同初始化、训练 Seed 8601/8602/8603 及 C2，按开发集统一选步。每训练 Seed 每臂 500 个未见配对正式请求，对照 D20000 MLE、K2 和 Frozen T1.08。冻结不同 Seed 的请求与权重 SHA。在确认通过后再分析 C0 的生成交互。"
       +"\n\n主终点 ALIGNN 联合产出百分点差，跨训练 Seed 平均至少 +3 pp、方向一致，报告训练 Seed 级 t 区间与请求组配对 Bootstrap。P0 无明确反向，合理及共同库外护栏各 −2 pp。保留全部失败。第二轮预算 12 GPU·h，单独授权并冻结实际队列。"
        +f"\n\n若按此候选集，初估三 Seed 训练 {second_training_s/3600:.3f} GPU·h，熵校准 {second_calibration_s/3600:.3f} GPU·h，C2 开发和正式解码 {second_gen_s/3600:.3f} GPU·h。增加 30% 共享与启动余量后约 {second_reserve:.3f} GPU·h。"
       +"该算式采用第一轮同物理卡实测单臂时间，未计入可选 C0 和消融。超预算时优先保留完整配对对照。")
    md("resource_receipt","# 实际持卡与评价计算\n\n"+table(("设备","用途","持卡秒","退出码","启动利用率%"),
       ([x["card"]," ".join(x["work"]),num(x["wall_s"],3),x["status"],x.get("preflight_utilization_percent","—")] for x in cards))
       +"\n\n"+table(("面板","请求总数","CPU 重构墙钟 s","每结构上限 s","工作进程数"),
       ([k,x["n"],num(x["wall_s"],3),x["timeout_s"],x["n_workers"]] for k,x in r.items()))
       +f"\n\n共 {held:.3f} 持卡秒，合计 {held/3600:.5f} GPU·h。[原始账本](../logs/gpu_budget.json)。")
    public={m for m in last if m not in ("MLE","K2")}
    def pass_names(b,proxy="ALIGNN",k="joint"):
        return list_names(m for m in ranking if (z:=compare(c,b,m,proxy=proxy,k=k)) and above(z))
    c2_inter=[m for m in ranking if (i:=c.get("c0",{}).get(m,{}).get("interaction")) and i["ci95"][0]>0]
    opposite=[m for m in ranking if (i:=c.get("c0",{}).get(m,{}).get("interaction")) and i["delta_C0"]>0>i["delta_C2_subset"]]
    nll_only=[m for m in public if last[m]["validation_nll"]<last["MLE"]["validation_nll"] and not a["arms"][m]["paths"]]
    comp=[m for m in ranking if (z:=compare(c,"selected",m,ref="K2")) and above(z)]
    go="只能在另行授权的多 Seed 复验成立后评估独立创新。" if names else "现有结果支持保留 C2、MLE 与 K2 作为基线。下一步优先验证 C2 的实现瓶颈或独立重构吞吐。"
    causal=(f"在 {pairs['n']} 条配对请求关闭 {pairs['method']} 模块，开减关的 ALIGNN 联合差 {fmt(pairs['comparison']['ALIGNN']['joint'])} pp。"
            if pairs else "无完成的自由生成模块干预面板。")
    extract=f"""# P86 · {overall}

单训练 Seed {SEED}，形成能代理窗口 −1.00±0.35 eV/atom。训练完成 {len(public)}/{len(METHODS)-2} 个新增候选以及 MLE、K2。独立正式 C2 每物理快照 {len(roster('test'))} 个请求。GPU 实际持卡 {held/3600:.5f} GPU·h，第二轮尚未授权。

{t}

## 主要问题

- 文献核查、官方代码、迁移范围及历史去重见 [文献库](P86_literature_catalog.md)、[历史去重](P86_candidate_deduplication.md) 和 [工程回执](P86_function_preserving_tests.md)。本轮沿用预训练权重，新增算子参数单独初始化，原论文端到端训练条件无从等价。MuToR 沿用原记录。
- 等主 Token 达 +3 pp 且区间支持　{pass_names('tokens')}。等 60 秒　{pass_names('clock')}。等 120 秒　{pass_names('clock120')}。末步 NLL 较低且没有达到生成准入　{list_names(sorted(nll_only))}。
- C0 提升且同请求 C2 下降　{list_names(opposite)}。C2 交互差上差为正且区间支持　{list_names(c2_inter)}。合理唯一、共同库外、两个代理及训练集匹配见 [生成报告](P86_generation_results.md)。
- 相对 K2 选步联合至少 +3 pp 且区间支持　{list_names(comp)}。这是相同请求和独立开发选步比较。参数匹配、等时与等监督要分别解读。
- 推荐复验　{list_names(names)}。同一家族仅留一个。{causal} {go}

## 结构序列机制

引导下一阶段的具体机制随候选族记录于 [排序](P86_candidate_ranking.md) 和 [概率诊断](P86_probability_distribution_analysis.md)。未来预测须用等额辅助监督对照。层或值路由须用等参数静态模块对照，并验证在原子声明、动态端点引用、周期标签的特定位置是否有可预注册的作用。共同训练参数在关闭模块后会经历状态分布变化，单次干预可定位使用依赖。

[完整数据](P86_experiment_summary.csv) · [开发选择](../manifests/selection.json) · [等预算](P86_equal_budget_results.md) · [三 Seed 计划](P86_second_stage_preregister.md) · [资源](P86_resource_receipt.md)。
"""
    md("final_decision",extract)
    dump(OUT/"manifests/final_decision.json",dict(**a,status=overall,gpu_seconds=held,seed=SEED,
        physical_counts={k:v["n"] for k,v in r.items()},diagnostics=pairs))
    (OUT/"README.md").write_text(f"# P86 · {overall}\n\n第一轮持卡 {held/3600:.5f} GPU·h。建议复验 {list_names(names)}。\n\n[最终裁决](reports/P86_final_decision.md) · [全部指标](reports/P86_experiment_summary.csv) · [资源](reports/P86_resource_receipt.md)。\n")
    print("FINAL",overall,names,held,flush=True)

def main():
    stage=sys.argv[1]
    owners,c=comparative()
    if stage=="preliminary":
        preliminary(owners,c)
        return
    assert stage=="final"
    validate={p:validate_all(p) for p in PHASES if (OUT/p/"analysis/cpu_receipt.json").exists()}
    a=read(OUT/"manifests/candidate_shortlist.json")
    training,last,gen=efficiency(owners)
    pairs=diagnostics()
    engineering()
    probability_analysis(a,owners,c,pairs)
    generate_reports(owners,c,a,training,last,gen,pairs,validate)

if __name__=="__main__":
    main()
