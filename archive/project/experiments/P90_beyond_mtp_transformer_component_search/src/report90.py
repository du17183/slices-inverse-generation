"""Report the frozen pilot, budget contrasts and phase-II admission."""
from collections import defaultdict
import csv
from functools import cache
import json
from pathlib import Path

import numpy as np

from common90 import *
from stats79 import statx as match
bind_core()

PROXIES=("ALIGNN","P0")
METRICS=("joint","reasonable","unique","novel","hits")
MODES=("tokens","clock60","full120")

def md(key,body):
    p=ROOT/"reports"/f"P90_{key}.md"
    tmp=p.with_suffix(".partial")
    tmp.write_text(body.rstrip()+"\n")
    tmp.replace(p)

def table(h,rows):
    return "\n".join("| "+" | ".join(str(v) for v in x)+" |" for x in (h,["---"]*len(h),*rows))

def number(x,d=2):
    return "—" if x is None else f"{x:.{d}f}"

def card_ledger():
    q=read(ROOT/"logs/gpu_budget.json")
    assert all(x["status"] is not None for x in q)
    return q

@cache
def result(phase):
    p=ROOT/phase/"analysis"
    assert (p/"cpu_receipt.json").exists()
    return read(p/"metrics.json"),np.load(p/"boot_tapes.npz",allow_pickle=False)

@cache
def raw_subset(case,n):
    p=ROOT/"test"/"analysis"/f"rows_{case}.json"
    rows=read(p)[:n]
    assert [x["request"] for x in rows]==[r["request_id"] for r in core86.roster("test")[:n]]
    match.DESIGN=dict(bootstrap_reps=C["bootstrap_reps"],bootstrap_seed=C["bootstrap_seed"])
    weights,idx=match.grouped_boot(rows,C["bootstrap_seed"])
    return {proxy:match.get_tape(rows,proxy,.35,None,"common",weights,idx) for proxy in PROXIES}

@cache
def point(phase,key,n=None):
    if n is not None:
        assert phase=="test"
        return raw_subset(key,n)
    q,t=result(phase)
    row=q[key]
    return {proxy:(row["metrics"][proxy],{m:t[f"{key}/{proxy}/{m}"] for m in METRICS}) for proxy in PROXIES}

def pair(a,b,fields=METRICS):
    ans={}
    raw={}
    for proxy in PROXIES:
        left,right=a[proxy],b[proxy]
        for m in fields:
            est=left[0][m]-right[0][m]
            aligned=left[1][m]-right[1][m]
            aligned=aligned-aligned.mean()+est
            ans[f"{proxy}/{m}"]=dict(pp=est,ci95=np.quantile(aligned,[.025,.975]).tolist())
            raw[f"{proxy}/{m}"]=aligned
    return ans,raw

def with_budget(q):
    return point(q["phase"],q["key"],C["budget_n"] if q["phase"]=="test" else None)

def show(z):
    if z is None:
        return "—"
    return f"{z['pp']:+.2f} [{z['ci95'][0]:+.2f}, {z['ci95'][1]:+.2f}]"

def stat(owners):
    report={}
    req={}
    def add(key,a,b):
        p,draw=pair(a,b)
        report[key]=p
        for k,v in draw.items():
            req[f"{key}/{k}"]=v
    for m,key in owners.items():
        for ref in ("MLE","K2","Frozen","FrozenT1.08"):
            if m!=ref:
                add(f"selected/{m}/{ref}",point("test",key),point("test",owners[ref]))
        for phase,n in (("c0",None),("test",C["c0_n"])):
            if m!="MLE":
                add(f"{'c0' if phase=='c0' else 'c2_subset'}/{m}/MLE",point(phase,key,n),point(phase,owners["MLE"],n))
        if m!="MLE":
            for proxy in PROXIES:
                for field in ("joint","unique","novel"):
                    suffix=f"{proxy}/{field}"
                    k=f"decoder_interaction/{m}/{suffix}"
                    x=report[f"c2_subset/{m}/MLE"][suffix]["pp"]-report[f"c0/{m}/MLE"][suffix]["pp"]
                    d=req[f"c2_subset/{m}/MLE/{suffix}"]-req[f"c0/{m}/MLE/{suffix}"]
                    report[k]=dict(pp=x,ci95=np.quantile(d,[.025,.975]).tolist())
                    req[k]=d
    for mode,arms in read(D/"budget_owners.json").items():
        for m,q in arms.items():
            if "phase" not in q:
                continue
            for ref in ("MLE","K2"):
                b=arms.get(ref,{})
                if m!=ref and "phase" in b:
                    add(f"{mode}/{m}/{ref}",with_budget(q),with_budget(b))
    dump(D/"P90_paired_statistics.json",report)
    np.savez_compressed(D/"P90_paired_request_bootstrap.npz",**req)
    return report

def get_generation(owners):
    rc=read(ROOT/"test"/"evaluators/receipt_90.json")
    assert rc["count"]==len(set(owners.values()))*C["formal_n"]
    assert read(ROOT/"test/reconstruction/formal_receipt.json")["n"]==rc["count"]
    raw,_=result("test")
    repo={}
    cost=card_ledger()
    base=read(D/"base_architecture_audit.json")["total"]
    available=core86.manifest("test")
    for m,k in owners.items():
        conf=available[k]
        _r=raw[k]
        n=_r["n"]
        assert n==C["formal_n"]
        snap=read(ROOT/"test"/"generation"/k/"done.json")
        assert snap["count"]==n and snap["weight_sha"]==conf["sha256"]
        block=list(sorted((ROOT/"test"/"generation"/k).glob("block_*.json")))
        args=[r for p in block for r in read(p)["records"]]
        assert [r["request_id"] for r in args]==[r["request_id"] for r in core86.roster("test")]
        assert all(r["sample_id"].startswith(f"P90:{SEED}:test:{k}:") for r in args)
        h=ROOT/"training"/m/"done.json"
        train=read(h) if h.exists() else None
        evidence=D/"diagnostics"/f"{m}.json"
        d=read(evidence) if evidence.exists() else {}
        kf=_r["graph"]
        a,b=(_r["metrics"][p] for p in PROXIES)
        lat=_r["decode_s"]
        gas=sum(q["wall_s"] for q in cost if q["work"]==["train",m])/3600
        first=r["timing"] if (r:=read(block[0])) else None
        rate=-1 if not lat else (3600*n*a["unique"]/100/lat)
        repo[m]=dict(method=m,step=conf["step"],checkpoint=conf["sha256"],n=n,case=k,reasonable=a["reasonable"],
             alignn=a["joint"],p0=b["joint"],unique=a["unique"],common_novel=a["novel"],
             extended_novel=_r.get("historical",{}).get("ALIGNN",{}).get("union",{}).get("novel"),
             alignn_mae=a["mae"],p0_mae=b["mae"],alignn_coverage=a["coverage"],p0_coverage=b["coverage"],
             hits_alignn=a["hits"],hits_p0=b["hits"],alignn_valid_hits=a["valid_hit_pct"],
             px_ridge=_r.get("response",{}).get("window_summary",{}).get(str(C["target"]),{}).get("Ridge",{}),
             own_train_match=_r["own_train_match"],duplicates=_r["duplicate_pp"],e2=kf["e2_unique"],e3=kf["e3_unique"],
             geometry=kf["geometry_mean"],nll=(conf.get("validation") or {}).get("nll",d.get("tokens",{}).get("all",{}).get("nll")),
             heldout_accuracy=d.get("tokens",{}).get("all",{}).get("accuracy"),train_gpu_h=gas,
             max_train_peak_gib=train["max_allocated_bytes"]/2**30 if train else None,
             effective_train_gpu_s=train["totals"]["gpu_event_s"] if train else None,main_tokens=conf.get("tokens",0),
             final_train_tokens=train["totals"]["tokens"] if train else None,
             parameters=train["parameters"] if train else base,
             decoded_parameters=train["parameters"] if train and conf["method"]!="Frozen" else base,
             active_parameters=train["typical_active_parameters"] if train else base,
             tracked_matmul_flops=d.get("flop_probe",{}).get("sum"),flop_probe_length=d.get("flop_probe",{}).get("sequence"),
             kv_bytes=first["kv_bytes"]+first["additional_cache_bytes"],decode_case_wall_s=snap["wall_s"],decode_seconds=lat,decode_latency=lat/n,
             cpu_rebuild_worker_s=_r["cpu_worker_s"],gpu_only_reasonable_unique_per_h=rate,failures=_r["status_counts"])
    return repo

def decisions(entries,comparisons,regs):
    mle=entries["MLE"]
    status={}
    for m,r in entries.items():
        if m not in regs:
            continue
        t=regs[m]
        if t["optimum"]=="control":
            status[m]=dict(decision="CONTROL")
            continue
        a=comparisons[f"selected/{m}/MLE"]
        b=comparisons[f"selected/{m}/K2"]
        y=a["ALIGNN/joint"]; p0=a["P0/joint"]
        guard=a["ALIGNN/novel"]
        q=a["ALIGNN/reasonable"]
        strong_quality=y["pp"]>=C["quality_pp"] and (y["ci95"][0]>0 or p0["pp"]>=2 and p0["ci95"][0]>0)
        quality_guard=guard["pp"]>=C["guard_pp"] and guard["ci95"][0]>=C["guard_pp"] and q["pp"]>=C["guard_pp"] and p0["ci95"][1]>=0
        speed=1-r["decode_latency"]/mle["decode_latency"]
        training=1-r["effective_train_gpu_s"]/mle["effective_train_gpu_s"] if r["effective_train_gpu_s"] is not None else 0.
        memory=max(1-r["kv_bytes"]/mle["kv_bytes"],1-r["max_train_peak_gib"]/mle["max_train_peak_gib"]) if r["max_train_peak_gib"] else 0.
        efficiency=quality_guard and y["ci95"][0]>=C["guard_pp"] and max(speed,training)>=C["efficiency_gain"] and memory>=.1
        if r["step"] and ((t["optimum"]=="quality" and strong_quality and quality_guard) or
                          (t["optimum"]=="efficiency" and efficiency)):
            d="GO TO REPLICATION"
        elif r["step"] and strong_quality and quality_guard:
            d="QUALITY SIGNAL"
        elif r["nll"] is not None and mle["nll"] is not None and r["nll"]<mle["nll"] and y["pp"]<C["quality_pp"]:
            d="PREDICTION IMPROVEMENT ONLY"
        else:
            d="STOP"
        status[m]=dict(decision=d,main_gain=y["pp"],K2=b["ALIGNN/joint"]["pp"],quality_guard=quality_guard,
            strong_quality=strong_quality,efficiency=efficiency,latency_saving=speed,training_cuda_saving=training,capacity_saving=memory,
            optimum=t["optimum"])
    rank=sorted([m for m in status if status[m]["decision"] in ("GO TO REPLICATION","QUALITY SIGNAL")],
        key=lambda m:(status[m]["decision"]!="GO TO REPLICATION",-status[m]["main_gain"],-status[m]["K2"],entries[m]["decode_latency"]))
    return status,rank[:C["max_shortlist"]]

def panels(entries,comp,status,short,regs,owners):
    g=lambda m,b="MLE":comp.get(f"selected/{m}/{b}",{}).get("ALIGNN/joint")
    md("generation_results","# Seed 9001 正式 C2 生成\n\n"+table(
        ("模型","步","n","合理唯一%","库外唯一%","ALIGNN 联合%","P0 联合%","MAE","覆盖%","NLL","相对 MLE pp [95% CI]","相对 K2 pp [95% CI]"),
        ([m,r["step"],r["n"],number(r["unique"]),number(r["common_novel"]),number(r["alignn"]),number(r["p0"]),number(r["alignn_mae"],4),
          number(r["alignn_coverage"]),number(r["nll"],4),show(g(m)),show(g(m,"K2"))] for m,r in entries.items()))
        +"\n\n全部失败保留在每臂 300 请求内。若选定 F0，记录为未训练权重；若选中非等价 Step0，不能归因于训练进步。MAE 只对可评价的合理结构。两个评分头均为代理。 [逐臂 CSV](P90_experiment_summary.csv)")
    t=read(D/"budget_owners.json")
    rows=[]
    for mode in MODES:
        for m,q in t[mode].items():
            if "phase" not in q:
                rows.append([m,mode,*["—"]*6,"缺失"])
                continue
            a=with_budget(q)["ALIGNN"][0]
            ref=comp.get(f"{mode}/{m}/MLE",{}).get("ALIGNN/joint")
            back=q["checkpoint"]
            rows.append([m,mode,back["step"],back["tokens"],number(back["gpu_event_s"]),number(back["held_s"]),number(a["joint"]),show(ref),"实际快照"])
    md("equal_budget_results","# 等 Token、实际 CUDA 时钟和完整持卡\n\n"+table(
        ("模型","口径","更新","Token","CUDA 秒","完整秒","ALIGNN 联合%","相对 MLE pp [95% CI]","状态"),rows)
       +"\n\n同一 Seed 同一正式首 100 条。时钟按真实保存的更新点，无插值。等激活参数使用原 MLE 对照近似检查 Switch（仍有路由器与索引代价），等总参数由 DenseExperts 实际对照。算术 FLOPs 与时间单列。没有另建严格配对 FLOPs 停点。见 CSV 的算子 profiler 子集和真实耗时。\n\n"
       +table(("方法","总参数","活跃参数","持卡 GPU·h","CUDA 更新秒","峰值 GiB","KV MiB","平均解码 s/请求","计数算子 FLOPs"),(
          [m,r["parameters"],r["active_parameters"],number(r["train_gpu_h"],5),number(r["effective_train_gpu_s"]),number(r["max_train_peak_gib"]),
              number(r["kv_bytes"]/2**20),number(r["decode_latency"],4),r["tracked_matmul_flops"] or "未核查"] for m,r in entries.items()))
       +"\n\nCPU profiler 只统计支持的矩阵算子，融合 SDPA 的运算不一定可见。绝对值仅说明已计数部分。实测 GPU 推理延迟包含约束采样。参数列指受训模型，若正式选中 F0，实际解码参数由 CSV 的 decoded_parameters 单列。")
    families={
        "Attention":"attention_results",
        "FFN/MoE":"ffn_moe_results",
        "Normalization/Residual":"normalization_results",
        "Position":"position_encoding_results",
        "Dynamic Depth":"dynamic_depth_results",
        "Embedding/Output":"embedding_output_results",
    }
    mechanism=read(D/"P90_mechanism_manifest.json") if (D/"P90_mechanism_manifest.json").exists() else {}
    for family,path in families.items():
        rows=[]
        for m,v in regs.items():
            if v["family"]!=family:
                continue
            r=entries.get(m)
            pf=D/"cpu"/f"{m}.json"
            cpu=read(pf) if pf.exists() else {}
            status_raw=ROOT/"runtime"/f"component_{m}.status"
            dec=status.get(m,{}).get("decision",status_raw.read_text().strip() if status_raw.exists() else "NOT RUN")
            rows.append([m,cpu.get("status","未核查"),number(cpu.get("init_logit_max_abs"),5),r["step"] if r else "—",
                         number(r["alignn"]) if r else "—",dec,v["implementation"],v["limitation"]])
        mrows=[]
        for m in ("MLE",*[x for x,z in regs.items() if z["family"]==family]):
            p=D/"diagnostics"/f"{m}.json"
            if not p.exists():
                continue
            q=read(p)
            tok=q["tokens"]
            token=lambda k:number(100*tok[k]["accuracy"],3) if k in tok and tok[k]["accuracy"] is not None else "—"
            legal=q["legal_metrics"].get("ALL",{})
            if family in ("Attention","Normalization/Residual"):
                items=[x for s in q["layer_metrics"].values() for k,x in s.items() if k.endswith("/attention")]
                value={k:float(np.mean([v[k] for v in items])) for k in ("entropy","condition_mass","normalized_head_similarity")} if items else {}
            else:
                value={}
            mrows.append([m,token("all"),token("ref_gt96"),token("rare"),number(legal.get("legal_mass"),4),json.dumps(value,ensure_ascii=False),
                           len(q["visible_route_roles"]),p.name])
        md(path,f"# {family}\n\n"+table(("方法","CPU 合同","初始差","步","ALIGNN%","初判","本地机制","迁移边界"),rows)
           +"\n\n"+table(("方法","验证 Token准确%","远端点准确%","低频准确%","C2 合法质量","Attention 实测摘要","路由观测层","原始诊断"),mrows)
           +"\n\n按标签组对齐的激活、Q/K 范数、Sink、位置段、可见角色的专家利用率和实际训练梯度保存在逐臂回执。未度量字段不填估算。"
           +"\n\n[机制回执](../manifests/P90_mechanism_manifest.json) · [逐臂诊断](../manifests/diagnostics/) · [更新日志](../training/)")
    ranked=[]
    for m in sorted(status,key=lambda a:(status[a]["decision"] not in ("GO TO REPLICATION","QUALITY SIGNAL"),-entries[a]["alignn"])):
        q=status[m]; r=entries[m]
        i=comp.get(f"decoder_interaction/{m}/ALIGNN/joint")
        ranked.append([m,q["decision"],show(g(m)),show(g(m,"K2")),show(i),number(r["common_novel"]),
                      number(100*q["latency_saving"]) if "latency_saving" in q else "—"])
    md("candidate_ranking","# 第一阶段排序\n\n"+table(("方法","裁决","对 MLE","对 K2","C2−C0 的对照差上差","库外%","解码节省%"),ranked)
       +"\n\n建议最多五项 **"+("、".join(short) or "无")+"**。请求级区间条件于 Seed 9001。多候选筛选有选择偏差，未做跨训练 Seed 或强确认多重校正。")
    choices=(("QKNorm","SwitchMoE"),("TalkingHeads","SwitchMoE"),("CoPE","FineSharedMoE"),("SwitchMoE","CausalMoD"),
             ("NormFormer","CausalMoD"),("QKNorm","FixedCoverage"),("FineSharedMoE","FixedCoverage"))
    md("combination_recommendation","# 组合与复验放行\n\n"+table(("A","B","A 对 MLE","B 对 MLE","AB","交互","状态"),[
      [a,b,show(g(a)),show(g(b)),"—","—","NOT RUN"] for a,b in choices])
      +"\n\n第二阶段待独立授权。只在单组件先验证达标后冻结 9011/9012/9013、500 请求/Seed/臂。完整2×2保持 C2、评价器及数据不变。用配对批估计交互 I=YAB−YA−YB+Y0，同时报告 Seed 级区间及成本。FixedCoverage 的 P89 单独运行。")

def run():
    for phase in ("dev","test","c0","budget"):
        verify(D/f"{phase}_freeze.sha256")
    configs=ROOT/"configs/component_registry.tsv"
    with configs.open() as f:
        reg={x["method"]:x for x in csv.DictReader(f,delimiter="\t")}
    owners=read(D/"test_owners.json")
    generation=get_generation(owners)
    paired=stat(owners)
    decision,short=decisions(generation,paired,reg)
    panels(generation,paired,decision,short,reg,owners)
    from detail90 import diagnostics
    diagnostics(generation,paired,decision,owners,short)
    q=read(D/"training_admission.json")
    hours=sum(r["wall_s"] for r in card_ledger())/3600
    assert 0<hours<=16
    reports=ROOT/"reports"
    output=[]
    for m in (*owners,*[a for a in ARMS if a not in owners]):
        r=generation.get(m)
        if r is None:
            output.append(dict(method=m,seed=SEED,decision=q["blocked"].get(m,"NOT RUN")))
            continue
        v=r|dict(seed=SEED,family=reg.get(m,{}).get("family","Baseline"),decision=decision.get(m,{}).get("decision","REFERENCE"))
        for key in ("failures","px_ridge"):
            v[key]=json.dumps(v[key],ensure_ascii=False)
        output.append(v)
    with (reports/"P90_experiment_summary.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in output for k in r)))
        w.writeheader();w.writerows(output)
    digest=read(D/"P90_literature_catalog.json") if (D/"P90_literature_catalog.json").exists() else []
    good=sum(bool(z.get("body_verified") and z.get("in_window")) for z in digest)
    label="PILOT GO TO REPLICATION" if short else "PILOT STOP"
    data=dict(status=label,approved_stage=1,trained_components=len(q["admitted"])-2,trained_total=len(q["admitted"]),
       evaluation_logical=len(owners)*C["formal_n"],evaluation_physical=len(set(owners.values()))*C["formal_n"],
       literature_body_count=good,challengers=short,go=decision,unfinished=q["blocked"],GPU_hours=hours,stage2_launched=False,
       composition_launched=False,qc=read(D/"mechanism_job_receipt.json"))
    dump(D/"P90_final_decision.json",data)
    m=[k for k,d in decision.items() if d["decision"]=="PREDICTION IMPROVEMENT ONLY"]
    gb=lambda a,b:paired.get(f"selected/{a}/{b}",{}).get("ALIGNN/joint")
    top=max((z for z in generation if z in reg and reg[z]["optimum"]!="control"),key=lambda k:generation[k]["alignn"],default=None)
    top_text=(f"{top} 的正式 ALIGNN 为 {generation[top]['alignn']:.2f}%，相对 MLE {show(gb(top,'MLE'))} pp，相对 K2 {show(gb(top,'K2'))} pp。" if top else "无候选正式结果。")
    md("final_decision",f"""# P90 第一阶段 · {label}

共 {good} 篇在窗口内核实正文，训练 {len(q['admitted'])-2} 个组件及 MLE/K2 两对照。正式 C2 {data['evaluation_logical']:,} 个逻辑请求和 {data['evaluation_physical']:,} 个实际请求。Seed 9001，持卡 **{hours:.5f} GPU·h**。所有结论限于当前快照与形成能代理。{top_text}

- 原始模型现代工程项是因果 SDPA、增量 KV 和 Pre-LN。两独立 8 层流仍用传统有偏置多头、GELU 和学习式绝对位置。输入输出矩阵不绑定。参数、激活和来源见架构审计。
- Attention 的候选从 Q/K 温度、跨头混合到 sigmoid。位置组提供了远端点的固定留出准确率。MoE 路由利用率及可见 Token 角色表用于区分路由偏好和跨 Seed 专长。Normalization 的收敛、层间尺度和生成指标分别报告。动态深度以实际延迟、训练时钟和容量证据判定。Embedding/Output 保留真实词表规模、低频表现和迁移差异。
- 只提高 NLL 组为 {('、'.join(m) if m else '无')}。C0/C2 用同请求首 100 条的独立口径，差上差见排名。合理率、唯一性、E2/E3、两代理与 K2 不合并成未经预写的总分。
- P90 第一阶段推荐 **{('、'.join(short) if short else '无')}**。组件归因与 2×2 组合仍待独立复验。没有动用第二阶段额度。没有执行 FixedCoverage 与架构组合。
- 论文第二创新点尚未确认。若候选获得后续授权，应在三新 Seed 上先复验固定组件和对应强基线，再以结构引用、因果路由或可验证的层计算缺陷定义专用机制。

[23 项问答](P90_questions.md) · [解码对照](P90_C0_C2.md) · [持卡账本](P90_resource_receipt.md) · [架构](P90_original_mattergpt_architecture_audit.md) · [文献](P90_literature_catalog.md) · [正式结果](P90_generation_results.md) · [等预算](P90_equal_budget_results.md) · [排序](P90_candidate_ranking.md) · [组合](P90_combination_recommendation.md) · [完整 CSV](P90_experiment_summary.csv)。
""")
    (ROOT/"README.md").write_text(f"# P90 · {label}\n\n[裁决](reports/P90_final_decision.md) · [正式结果](reports/P90_generation_results.md) · [协议](reports/P90_protocol.md)。\n")
    print(data,flush=True)

if __name__=="__main__":
    run()
