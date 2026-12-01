"""Set-aware paired analysis, candidate selection, and complete final reports."""
import csv
import json
import math
from collections import Counter
import subprocess
import sys

import numpy as np

from core85 import *
from panels85 import write as write_panel
from architecture85 import ARCHES
from stats79 import statx as match79

OUTCOMES=("joint","novel","unique","reasonable","hits")
PROXIES=("ALIGNN","P0")

def md(name,text):
    p=OUT/"reports"/f"P85_{name}.md"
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
    predicted=read(root/"evaluators/receipt_85.json")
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

def positive(q,margin=3):
    return q["delta_pp"]>=margin and q["ci95"][0]>0

def quality(c):
    a=c["ALIGNN"]["novel"]
    return a["delta_pp"]>=-2 and a["ci95"][1]>=-2

def adjudicate(owners,c):
    candidates={}
    for arm in ARCHES:
        if arm not in owners["selected"]:
            candidates[arm]=dict(status="ENGINEERING BLOCKED",paths=[],basis="selected",effect=-100)
            continue
        s=c["selected"][arm]["MLE"]
        t=c["tokens"][arm]["MLE"]
        clk=c["clock"][arm]["MLE"]
        selected_step=manifest("test")[owners["selected"][arm]]["step"]
        common=s["ALIGNN"]["novel"]
        p=s["ALIGNN"]["joint"]
        g=selected_step>0 and positive(p) and quality(s) and s["P0"]["joint"]["ci95"][1]>=0
        tm=positive(t["ALIGNN"]["joint"]) and quality(t) and t["P0"]["joint"]["ci95"][1]>=0
        time_signal=positive(clk["ALIGNN"]["joint"]) and quality(clk) and clk["P0"]["joint"]["ci95"][1]>=0
        c0=c.get("c0",{}).get(arm,{})
        c0_signal=bool(c0 and positive(c0["MLE"]["ALIGNN"]["unique"]))
        complementary=c0.get("interaction",{}).get("delta_C2_subset",0.)>0
        st=selected_step>0 and (positive(common) or (c0_signal and complementary)) and p["delta_pp"]>=-2 and quality(s)
        competitive=all(same["ALIGNN"]["joint"]["delta_pp"]>=-3
                        for method,same in c["selected"][arm].items() if method in ("K2","FrozenT1.08"))
        paths=[label for label,w in (("选步后联合产出",g),("等主 Token 联合产出",tm),("等 CUDA 时钟联合产出",time_signal),("结构生成",st)) if w]
        signals=[(m,c[m][arm]["MLE"]) for m in ("selected","tokens","clock")]
        uncertain=any(z["ALIGNN"]["joint"]["delta_pp"]>=3 and quality(z) and z["P0"]["joint"]["ci95"][1]>=0 for m,z in signals if m!="selected" or selected_step>0)
        if paths:
            status="GO FOR REPLICATION" if g and competitive else "CONDITIONAL GO"
        else:
            status="CONDITIONAL GO" if uncertain else "STOP"
        basis="selected" if g or st else "tokens" if tm else "clock" if time_signal else max(
             [x for x in signals if x[0]!="selected" or selected_step>0],key=lambda kv:kv[1]["ALIGNN"]["joint"]["delta_pp"])[0]
        effect=c[basis][arm]["MLE"]["ALIGNN"]["joint"]["delta_pp"]
        sel=manifest("test")[owners[basis][arm]]
        candidates[arm]=dict(status=status,basis=basis,paths=paths,effect=effect,step=sel["step"],
                     competitive=competitive,novelty_guard_passed=quality(s),main_evidence=p)
    ranking=sorted(candidates,key=lambda m:({"GO FOR REPLICATION":0,"CONDITIONAL GO":1,"STOP":2,"ENGINEERING BLOCKED":3}[candidates[m]["status"]],
                  -len(candidates[m]["paths"]),-candidates[m]["effect"],m))
    chosen=next((m for m in ranking if candidates[m]["status"] in ("GO FOR REPLICATION","CONDITIONAL GO") and candidates[m]["step"]>0),None)
    return candidates,ranking,chosen

def preliminary(owners,comparison):
    cand,ranking,choice=adjudicate(owners,comparison)
    dump(OUT/"manifests/candidate_shortlist.json",dict(arms=cand,ranking=ranking,diagnostic_focus=choice))
    if not choice:
        return
    f=OUT/"manifests/diag_freeze.sha256"
    if not f.exists():
        lock=read(OUT/"configs/compute_lock.json")
        ledger=read(OUT/"logs/gpu_budget.json")
        cap=85+8*lock["c2_batch_reserve_s"]+22
        if sum(x["wall_s"] for x in ledger)+cap>AUTH["max_gpu_seconds"]:
            dump(OUT/"manifests/diagnostic_status.json",dict(status="NOT RUN",reason="No remaining fixed-budget reservation"))
            return
        info=cand[choice]
        true=owners[info["basis"]][choice]
        w=manifest("test")[true]
        rows=roster("test")[:160]
        write_panel("diag",{"without-module":dict(w,disabled=True)},rows)
        dump(OUT/"manifests/diagnostic_status.json",dict(status="AUTHORIZED",method=choice,test_case=true,checkpoint_sha256=w["sha256"],n=len(rows)))

def efficiency(owners):
    plan=read(OUT/"configs/compute_lock.json")
    train=[]
    for arm in plan["arms"]:
        folder=OUT/"training"/arm
        done=read(folder/"done.json")
        for p in (*sorted(folder.glob("step_*.json")),folder/"tokens.json",folder/"clock.json"):
            r=read(p)
            ts=r["totals"]
            train.append(dict(method=arm,checkpoint=p.stem,step=r["step"],parameters=done["parameters"],added=done["new_parameters"],
                trainable=done["trainable"],validation_nll=r["validation"]["nll"],validation_token_count=r["validation"]["valid_tokens"],
                main_tokens=ts["tokens"],auxiliary=ts["auxiliary_tokens"],exposures=ts["exposures"],
                event_s=ts["gpu_event_s"],over_60s=ts["gpu_event_s"]-60 if p.stem=="clock" else None,
                synchronized_wall_s=ts["step_wall_s"],tokens_per_event_s=ts["tokens"]/ts["gpu_event_s"] if ts["gpu_event_s"] else None,
                hold_s=done["wall_s"],allocated_GiB=done["peak_allocated_bytes"]/2**30,reserved_GiB=done["peak_reserved_bytes"]/2**30,card=done["card"]))
    csv_out(OUT/"reports/P85_training_resources.csv",train)
    last={q["method"]:q for q in train if q["step"]==plan["max_updates"] and q["checkpoint"].startswith("step_")}
    groups={}
    for budget,modes in owners.items():
        for arm,key in modes.items():
            score=metrics("test")[key]
            a,b=(score["metrics"][p] for p in PROXIES)
            info=manifest("test")[key]
            g=read(OUT/"test"/"generation"/key/"done.json")
            train_selected=next((z for z in train if z["method"]==arm and z["step"]==info["step"]),None)
            groups[budget,arm]=dict(budget=budget,method=arm,physical_case=key,n=score["n"],step=info["step"],checkpoint_sha256=info["sha256"],
              main_tokens=info["tokens"],auxiliary_tokens=info.get("auxiliary_tokens",0),training_event_s=info["gpu_event_s"],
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
    with path.open("w",newline="") as f:
        c=csv.DictWriter(f,list(rows[0]))
        c.writeheader()
        c.writerows(rows)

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

def engineering():
    cells=[]
    for arm in METHODS:
        card=AUTH["training_cards"][arm]
        source=read(OUT/"manifests"/f"benchmark_gpu{card}.json")["arms"][arm]
        a=read(OUT/"manifests"/("cpu_check_Canon_final.json" if arm=="Canon" else f"cpu_check_{arm}.json"))
        if arm=="Canon":
            source=read(OUT/"manifests/benchmark_Canon_final.json")["arms"][arm]
        b=source.get("engineering",{})
        cells.append([arm,a["status"],source["status"],a.get("step0_fp32_max_abs"),b.get("step0_fp32_max_abs"),
                a.get("nonzero_adapters_kv_max_abs"),b.get("nonzero_adapters_kv_max_abs"),len(a.get("adapter_gradient_norms",{}))])
    md("function_preserving_validation","# 迁移与因果工程门\n\n"+table(("方法","CPU","H20","CPU Step0 max abs","H20 Step0 max abs",
        "CPU 已扰动模块 KV差","H20 已扰动模块 KV差","CPU 非零梯度新增张量"),cells)
       +"\n\nFP32 Step0 容差 5e−5，KV 容差 1e−4。原始状态键逐张量相等。已扰动新参数的 KV、未来 Token 变化、右 Padding 扰动、改变目标标签、CPU 权重存取均核对。GPU 冒烟在真实模型上实际执行 BF16 前后向与 C0/C2 批生成。具体容差与失败 trace 在 JSON 回执。")

def main():
    stage=sys.argv[1]
    owners,c=comparative()
    if stage=="preliminary":
        preliminary(owners,c)
        return
    plan=read(OUT/"configs/compute_lock.json")
    receipt={p:validate_all(p) for p in ("dev","test","c0","diag") if (OUT/p/"analysis/cpu_receipt.json").exists()}
    shortlisted=read(OUT/"manifests/candidate_shortlist.json")
    from teacher85 import run as teacher
    teacher(shortlisted,owners,c)
    pairs=diagnostics()
    engineering()
    train,last,g=efficiency(owners)
    generate_reports(owners,c,shortlisted,train,last,g,pairs,receipt)
def generate_reports(owners,c,shortlisted,train,last,g,pairs,receipts):
    cards=read(OUT/"logs/gpu_budget.json")
    assert all(r["status"] is not None for r in cards)
    held=sum(x["wall_s"] for x in cards)
    assert 0<held<=AUTH["max_gpu_seconds"]
    r=dict(status="GO FOR INDEPENDENT REPLICATION" if shortlisted["diagnostic_focus"] and
        shortlisted["arms"][shortlisted["diagnostic_focus"]]["status"]=="GO FOR REPLICATION" else
        "CONDITIONAL GO" if shortlisted["diagnostic_focus"] else "STOP",**shortlisted)
    chosen=shortlisted["diagnostic_focus"]
    sel=owners["selected"]
    test_rows=[g["selected",m] for m in sel]
    all_rows=[*g.values()]
    if "c0" in receipts:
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
    csv_out(OUT/"reports/P85_experiment_summary.csv",all_rows)
    table1=table(("模型","选择步","请求","合理唯一%","共同库外%","ALIGNN 联合%","P0 联合%","ALIGNN MAE","ALIGNN覆盖%","E2","E3","几何距离"),
        ([x["method"],x["step"],x["n"],num(x["unique_pp"]),num(x["common_novel_pp"]),num(x["ALIGNN_joint_pp"]),num(x["P0_joint_pp"]),
         num(x["ALIGNN_MAE"],4),num(x["ALIGNN_Coverage_pp"]),x["E2"],x["E3"],num(x["geometry"],4)] for x in test_rows))
    table2=table(("模型","Step2000 验证 NLL","新增参数","主任务 Token","训练 CUDA 更新 s","训练峰值 allocated GiB",
                 "选步模型批20中位推理 s","新增缓存 KiB"),
        ([m,num(x["validation_nll"],4),x["added"],x["main_tokens"],num(x["event_s"]),num(x["allocated_GiB"]),
          num(decode_median(sel[m])),num(g["selected",m]["other_cache_Batch20_bytes"]/1024)] for m,x in last.items()))
    table3=table(("模型","等 2M 主 Token 联合%","等 60 秒联合%","开发独立选步联合%","等 Token 差及区间 pp","等时差及区间 pp"),
        ([m,num(g["tokens",m]["ALIGNN_joint_pp"]),num(g["clock",m]["ALIGNN_joint_pp"]),
          num(g["selected",m]["ALIGNN_joint_pp"]),cell(c,"tokens",m),cell(c,"clock",m)] for m in train_methods(owners)))
    table4=table(("模型","未约束合理唯一%","C2 同请求子集合理唯一%","相对 MLE 的 C0 差 pp","C2 差 pp","差上差 pp","95% 区间"),
        [[m,num(x["C0_arch"]),num(x["C2_subset_arch"]),signed(x["delta_C0"]),signed(x["delta_C2_subset"]),signed(x["delta_C2_minus_C0"]),ci(x["ci95"])]
         for m,a in c.get("c0",{}).items() if (x:=a.get("interaction"))])
    md("training_results","# 相同监督合同下的训练与选步\n\n"+table2+"\n\n"+table(
        ("方法","Step","验证 NLL","CUDA 更新 s","主 Token","辅助 Token"),
        ([x["method"],x["step"],num(x["validation_nll"],4),num(x["event_s"]),x["main_tokens"],x["auxiliary"]]
         for x in train if x["checkpoint"].startswith("step_")))
        +"\n\n两卡的 MLE 工程基准训练墙钟 p90 接近，正式训练共享干扰按进程与分时抽样记录。工程 Benchmark 不进入学习曲线。\n\n"
        +"[训练快照及资源 CSV](P85_training_resources.csv) · [统一架构参数与精度](P85_function_preserving_validation.md) · [冻结选步](../manifests/selection.json)。")
    md("generation_results","# 固定条件下的全新请求生成\n\n"+table1+"\n\n## C0 / C2 同请求子集\n\n"+table4
        +"\n\nC2 主评价全集固定 500。C0 与 C2 在相同原生 batch 的 160 条子集对照，重新计算唯一及参考库外集合。属性指标限于代理。全部请求、失败与重复均保留。\n\n"
        +"[逐臂指标 CSV](P85_experiment_summary.csv) · [4,000 次配对抽样](../manifests/paired_bootstrap_raw.npz) · [逐请求数据](../test/analysis/)。")
    md("equal_budget_and_efficiency","# 等监督曝光与等更新时钟\n\n"+table3+"\n\n"+table(
        ("预算","方法","更新","主 Token","辅助 Token","累计事件秒","同步更新墙钟秒","60 秒超出 ms","生成批中位秒","CPU worker 秒"),
        ([x["checkpoint"],x["method"],x["step"],x["main_tokens"],x["auxiliary"],num(x["event_s"],6),num(x["synchronized_wall_s"],4),
          num(x["over_60s"]*1000,3) if x["over_60s"] is not None else "—",
          num(decode_median(owners[x["checkpoint"]][x["method"]])),num(g[x["checkpoint"],x["method"]]["CPU_reconstruction_worker_s"])]
         for x in train if x["checkpoint"] in ("tokens","clock")))
        +"\n\nCUDA 事件按每次更新累计，并同步获取时间，因此还受共享卡调度影响。训练持卡同时包含加载、选定验证集前向、保存等。推理与 CPU 重构成本独立。K2 多一个辅助目标。\n\n"
        +"[围绕基线的配对比较](../manifests/paired_comparisons.json) · [实际持卡账本](../logs/gpu_budget.json)。")
    f=OUT/"manifests/teacher_diagnostics.json"
    mech=read(f) if f.exists() else None
    detail=[]
    if mech:
        for a,v in mech.items():
            detail.append(f"### {a}\n\n"+table(("位置","Token","模块开启 NLL","恒等恢复 NLL","MLE NLL","开启 Top1%","恢复 Top1%"),
                ([k,u["n"],num(u["on_nll"],4),num(u["off_nll"],4),num(u["mle_nll"],4),num(u["on_acc"]*100),num(u["off_acc"]*100)]
                 for k,u in v["roles"].items())))
    causal_note=(f"{pairs['method']} 的 {pairs['n']} 条完全配对模块恒等恢复，开启−恢复的 ALIGNN 联合差 "
          f"{signed(pairs['comparison']['ALIGNN']['joint']['delta_pp'])} pp，区间 {ci(pairs['comparison']['ALIGNN']['joint']['ci95'])}。"
          if pairs else "未形成达到条件的有限自由生成干预面板。")
    md("architecture_mechanism_analysis","# 候选架构机制与边界\n\n"+causal_note+"\n\n"
        +"\n\n".join(detail)+"\n\n训练后各新增参数范数、DWA 与 V 残差系数或门控通道保存在诊断 JSON。三 Token 完整边诊断使用真实前缀。熵、权重分布与关模块只用于定位故障或候选收益来源。关模块后的网络已共同适配过，干预也会引起分布漂移。\n\n"
        +"[诊断清单与结果](../manifests/) · [架构机制及历史去重](P85_related_work_and_implementation.md)。")
    ideas={"ResFormer":"验证可见节点声明的 V 通道是否在后期端点引用时贡献信息。先与标准静态 V 复用和通用动态 V 复用配对，并测试角色与序列位置的混淆。",
           "Canon":"比较固定四宽度与只用已见边事件边界的局部卷积，单独测试事件内和跨事件混合，对照普通 Canon-B。",
           "DenseFormer":"检查收益是否只来自特定层级，先比较固定 DWA 与一般深度注意力，再检验 SLICES 结构事件是否提供独立信号。",
           "GatedAttention":"检查同尺度门控对声明、引用和周期标签的差异，先与普通 G1 做配对，再验证结构状态是否比位置和长度有额外解释。"}
    idea=ideas.get(chosen,"四个现有函数保持适配未获得足够的生成准入证据。停止该阶段架构叠加。")
    why=[]
    for arm in shortlisted["ranking"]:
        q=shortlisted["arms"][arm]
        why.append([arm,q["status"],q["basis"],q.get("step","—"),signed(q["effect"]) if q["status"]!="ENGINEERING BLOCKED" else "—",
            "、".join(q["paths"]) or "无",num(last[arm]["event_s"]-last["MLE"]["event_s"]) if arm in last else "—"])
    table5=table(("方法","裁决","主要证据预算","快照步","ALIGNN Δ pp","准入通道","末步训练额外事件 s"),why)
    next_note=("只拟定一次全新训练 Seed 和独立请求复验，P85 单 Seed 横向筛选不能立为论文第二点。复验前以相同 MLE、K2、Frozen 及 C2 执行完整协议，工程结果保留。"
               if chosen else "本轮未启动后继训练。保留 C2 第一算法候选与标准 MLE、K2 强基线。")
    md("next_innovation_recommendation","# 唯一优先方向\n\n"+(chosen or "无候选放行")+"\n\n"+idea+"\n\n"+next_note+"\n\n"+table5)
    selected_res=metrics("test")
    next_table=[]
    for m in ARCHES:
        if m not in sel:
            continue
        delta=c["selected"][m]
        z=delta["MLE"]
        iz=c.get("c0",{}).get(m,{}).get("interaction")
        next_table.append([m,sel[m],cell(c,"selected",m),signed(z["ALIGNN"]["novel"]["delta_pp"]),
                          signed(z["P0"]["joint"]["delta_pp"]),signed(delta["K2"]["ALIGNN"]["joint"]["delta_pp"]),
                          signed(delta["FrozenT1.08"]["ALIGNN"]["joint"]["delta_pp"]),ci(iz["ci95"]) if iz else "—"])
    text=f"# P85 · {r['status']}\n\n训练 Seed {SEED}，任务为 −1.00±0.35 eV/atom，主要指标为冻结 ALIGNN 联合产出率。相同 D20000 tape 从 MatterGPT 初始化微调。已核对 {len(last)} 个正式训练臂，P85 持卡 {held/3600:.5f} GPU·h。\n\n"
    text+=table1+"\n\n"+table(
        ("方法","物理快照","选步 Δ与95% CI pp","共同库外 Δ","P0 联合 Δ","相对 K2 Δ","相对 Frozen T1.08 Δ","C2–C0 差上差 CI"),
        next_table)+"\n\n"+table3+"\n\n"+table5+"\n\n"
    text+=f"**下一步候选**　{chosen or '无'}。{idea} {next_note}\n\n"
    text+="## 协议问题索引\n\n"
    text+="1–3. 四种迁移实现及权重严格加载由 FP32、KV、因果、Padding 和 GPU 训练/生成冒烟共同验收。\n\n"
    text+="4–12. 逐臂表独立报告联合产出、合理唯一、共同库外、P0、库覆盖和 NLL。仅验证 NLL 的改善不构成生成准入。\n\n"
    text+="13–18. 与 K2、Frozen T1.08、等 Token、等时差、峰值、缓存和解码交互见上表与对应报告。C0 同请求子集在共同冻结结构合同下重新计算。\n\n"
    text+="19–23. 候选排序和唯一有待改进的问题见下一步。全部属于单训练 Seed 的配对请求推断，成熟模块和未验证扩展均不得直接列为论文第二点。P83 历史结论保留。\n\n"
    text+="[完整指标](P85_experiment_summary.csv) · [训练资源](P85_training_results.md) · [等预算](P85_equal_budget_and_efficiency.md) · [生成及C0](P85_generation_results.md) · [机制](P85_architecture_mechanism_analysis.md)。"
    md("final_decision",text)
    md("resource_receipt","# GPU 与 CPU 实测账本\n\n"+table(
        ("设备","用途","物理卡持有 s","状态","启动前使用率%"),
        ([v["card"]," ".join(v["work"]),num(v["wall_s"],3),v["status"],v["preflight_utilization_percent"]] for v in cards))
        +"\n\n"+table(("面板","记录数","重构墙钟 s","单请求上限 s","GPU 固定语法块"),
        ([k,x["n"],num(x["wall_s"]),x["timeout_s"],read(OUT/k/"configs/execution_lock.json")["mode"]] for k,x in receipts.items()))
        +f"\n\n计算合计 {held:.4f} 持卡秒。90 秒原生重构超时保留在分母。\n\n[资源原始记录](../logs/gpu_budget.json)。")
    r.update(gpu_seconds=held,physical_counts={k:v["n"] for k,v in receipts.items()},diagnostics=pairs,
        seed=SEED,interpretation="one independent training seed, proxy outcomes")
    dump(OUT/"manifests/final_decision.json",r)
    (OUT/"README.md").write_text(f"# P85 · {r['status']}\n\n共 {len(last)} 个训练臂，固定条件代理评价。本轮实际持卡 {held/3600:.5f} GPU·h。\n\n"
        +"[最终裁决](reports/P85_final_decision.md) · [逐臂指标](reports/P85_experiment_summary.csv) · [资源](reports/P85_resource_receipt.md)。\n")
    print("FINAL",r["status"],chosen,r["physical_counts"],held,flush=True)

def train_methods(owners):
    return tuple(owners["tokens"])

def decode_median(key):
    g=read(OUT/"test"/"generation"/key/"done.json")
    return float(np.median([z["held_segment_s"] for z in g["times"]]))

def cell(c,b,m):
    if m not in c[b]:
        return "对照"
    q=c[b][m]["MLE"]["ALIGNN"]["joint"]
    return signed(q["delta_pp"])+" "+ci(q["ci95"])

if __name__=="__main__":
    main()
