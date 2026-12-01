"""Render evidence, with no imputation for missing jobs or metrics."""
from collections import Counter
import json

from common52 import DATA, DESIGN, HERE, PLAN, REPORT, RUNS, dump, load

def report(name,text):
    (REPORT/f"P52_{name}.md").write_text(text.strip()+"\n")

def tab(headers, rows):
    return "\n".join(["|"+"|".join(headers)+"|","|"+"|".join(["---"]*len(headers))+"|",
                      *(" | ".join(["",*map(str,r),""]).strip() for r in rows)])

def fmt(val,digits=4):
    return "—" if val is None else f"{val:.{digits}f}"

def interval(obj,scale=1,digits=3):
    if not obj or obj.get("delta") is None:
        return "—"
    a=obj["delta"]*scale
    if not obj.get("ci"):
        return f"{a:+.{digits}f}"
    x,y=(b*scale for b in obj["ci"])
    return f"{a:+.{digits}f} [{x:+.{digits}f}, {y:+.{digits}f}]"

def rank_reports(all_rank):
    tr=all_rank["training"]
    rows=[]
    for k,r in tr.items():
        c=r["counts"]
        phases=[c[x] for x in ("forward_s","backward_s","optimizer_s")]
        rcp=load(RUNS/"train"/k.split("-")[0]/k.split("-")[1]/"receipt.json")
        rows.append([k,rcp["updates"],f'{c["input_tokens"]:,}',f'{c["aux_positions"]:,}',
                     '/'.join(f"{s:.1f}" for s in phases),fmt(sum(phases),1),fmt(r["wall_s"],1),
                     f'{r["peak_allocated_bytes"]/2**30:.3f}/{r["peak_reserved_bytes"]/2**30:.3f}',
                     f'{c["estimated_flops"]:.3e}',r["initial"][:12]])
    report("training_results",f"""
# 三 Seed 训练结果

完成 {len(tr)}/6 组正式训练。选点固定为 2,000 次更新。GPU 三相由同步前向、反向、优化器的主机时间相加。卡秒以进程账本为准。两臂读取共同预训练骨干，各 Seed 用独立的 TOP 头随机流和批顺序。

{tab(["Seed/臂","更新","原词","TOP 有效位","前向/反向/优化秒","三相秒","训练墙钟秒","峰值 allocated/reserved GiB","估算 FLOP","初始化 SHA 前缀"],rows)}

训练日志包含逐更新的 TOP、NTP、联合损失和裁剪前梯度范数。所有计划里程碑各保存验证结果。汇总 JSON 另附每四分段均值和标准差、梯度 p50/p95/max、整数目标派生成本、分阶段验证曲线。

[三 Seed 汇总和稳定性回执](../data/ranking_analysis.json) · [真实账本](../data/gpu_ledger.jsonl)
""")
    rr=[]; heads=[]
    for k,r in tr.items():
        for m,v in r["curve"].items():
            x=v["metrics"]["all"]
            rr.append([k,m,fmt(v["native_listnet"]),fmt(v["reference_listnet"]),fmt(x["top1"]),
                       fmt(x["strict_pair_accuracy"]),fmt(x["spearman"]),fmt(x["recall5"]),
                       "/".join(fmt(t,2) for t in r["gradient_p50_p95_max"]) if m=="2000" else ""])
        v=r["curve"]["2000"]["metrics"]
        heads.append([k,*(fmt(v[j]["nll"]) for j in ("all","long","eos","structure","reference","u","v","period"))])
    roles=[]
    for seed,obj in all_rank["seeds"].items():
        for k in ("all","node","reference","u","v","period","eos"):
            z=obj[k]
            roles.append([seed,k,interval(z.get("strict_pair_accuracy"),100),interval(z.get("top1"),100),
                          interval(z.get("recall5"),100),interval(z.get("spearman"))])
    for k,z in all_rank["aggregate"].items():
        if k in ("all","node","reference","u","v","period","eos"):
            roles.append(["三 Seed",k,interval(z.get("strict_pair_accuracy"),100),interval(z.get("top1"),100),
                          interval(z.get("recall5"),100),interval(z.get("spearman"))])
    report("ranking_learning_analysis",f"""
# 排序学习

验证真值为无舍入的首次距离。早一词必须在后一词之前，预测同分计半。Top-1 看辅助头是否预测紧邻词。Spearman 对预测同分使用平均秩。原生 ListNet 按各训练目标计，参考 ListNet 用共同的 FP32 目标。两者不混用。适用候选不足两个时不计入严格排序对，因此 EOS 有 top-1 与召回读数但无对排序统计。召回定义为取五个预测词覆盖全体未来有限词。

{tab(["Seed/臂","更新","原生 ListNet","共同目标 ListNet","紧邻词 Top-1","严格对排序","Spearman","Future Top-5 recall","裁剪前范数 p50/p95/max"],rr)}

下表是 T1−T0 及 95% 区间，单 Seed 按 238 个组配对 bootstrap，三 Seed 为等权 t 区间。

{tab(["Seed","槽","严格排序（pp）","最近词 Top-1（pp）","Recall（pp）","Spearman"],roles)}

[逐 Seed 分层和损失曲线](../data/ranking_analysis.json)
""")
    ntp=[]
    for s,v in all_rank["seeds"].items():
        ntp.append([s,*(interval(v[n].get("nll")) for n in ("all","long","eos","structure","reference","u","v","period"))])
    ag=all_rank["aggregate"]
    if ag:
        ntp.append(["三 Seed",*(interval(ag[n].get("nll")) for n in ("all","long","eos","structure","reference","u","v","period"))])
    cols=["Seed/臂","H1/NTP","长序列","EOS","结构","节点引用","U","V","周期"]
    report("next_token_analysis",f"""
# Next Token 建模

全部 NLL 以 nat/token 计。H1 与 Next Token 是同一个原生头读数。长序列门槛 240，结构为 node、U、V、周期。未以辅助排序头的表现替代原生头。

{tab(cols,heads)}

下表给出 T1−T0，负值表示 NLL 下降。

{tab(cols,ntp)}

[每里程碑分层 NLL 和逐序列读数的索引](../data/ranking_analysis.json)
""")

def gen_reports(all_gen):
    cells=all_gen["cells"]
    per=all_gen["comparison_by_seed"]
    agg=all_gen["aggregate"]
    results=[]; comparisons=[]; novelty=[]; prop=[]; cost=[]
    for c in cells:
        label=[c["seed"],c["arm"],c["decode"]]
        results.append([*label,c["requests"],*(f'{100*c["rate_"+k]:.1f}%' for k in ("syntax","parsed","reconstruction","reasonable","unique")),c["unique"]])
        novelty.append([*label,c["novel"],c["training_match_all"],c["training_match_reasonable"],c["seen"],
                        fmt(c["rate_geometry"]),fmt(c["mean_nearest"]),c["geometry_clusters"],fmt(c["rate_angular"])])
        prop.append([*label,c["proxy_n"],fmt(c["rate_proxy_coverage"]),fmt(c["rate_proxy_mae"]),
                     fmt(c["rate_proxy_hit_all"]),fmt(c["rate_proxy_hit_eligible"])])
        cost.append([*label,*(fmt(c[k],2) for k in ("tokens_per_gpu_s","dec_s","recon_s","match_s","latency_from_gpu_arm_launch_s","reasonable_unique_min"))])
    for k,r in per.items():
        comparisons.append([k,interval(r["unique"],100,2),fmt(r["unique"].get("relative")),
                            interval(r["novel"],100,2),interval(r["reasonable"],100,2)])
    for k,r in agg.items():
        if r:
            comparisons.append([f"三 Seed {k}",interval(r.get("unique"),100,2),"—",
                                interval(r.get("novel"),100,2),interval(r.get("reasonable"),100,2)])
    report("generation_results",f"""
# C0/C2 统一生成

完成 {len(cells)}/36 个 Seed×方法×解码单元。完整单元各 500 条请求，含所有失败。一行中的 schema、parser、重构和合理唯一率共用全部请求分母。合理结构按冻结规则排除匹配测试参考的样本。两个解码不混池。

逐请求文件的 train_seed 标记配对请求面板。汇总另存实际权重的 checkpoint_training_seed。Frozen 和 W3 在三个面板均使用同一 Seed 42 权重。

{tab(["Seed","臂","解码","请求","语法","解析","重构","合理","合理唯一","唯一数"],results)}

差值及 95% 区间如下。相对变化用比例表示。每次组 bootstrap 重跑确定顺序的去重，三 Seed 区间保留分种子变异和组抽样变异。

{tab(["对照","合理唯一（pp）","相对变化","训练外合理唯一（pp）","合理（pp）"],comparisons)}

[统一 CSV](P52_experiment_summary.csv) · [原始与中心化区间、分 Seed 及合并值](../data/generation_analysis.json)
""")
    report("diversity_novelty_analysis",f"""
# 结构多样性与训练集匹配

使用冻结 StructureMatcher 双向契约，ltol=.2、stol=.3、angle_tol=5。训练外合理唯一以训练匹配标志计算。总体几何与角度来自冻结几何指纹。簇为阈值 .10 的连通分量。组成分布以可评价结构计并留逐单元明细，允许解释采样和去重后的分布变化。训练集匹配计数分别报告全部、合理和唯一。新颖性仅相对现有训练参考库。

{tab(["Seed","臂","解码","训练外唯一","训练匹配总数","训练匹配/合理","训练内合理唯一","两两几何","均近邻","簇","角度距离"],novelty)}

[分组成频数与配对区间](../data/generation_analysis.json)
""")
    pp=[]
    for k,r in per.items():
        x=r["common_property"]
        pp.append([k,interval(r["proxy_mae"]),x["n"],x["group_count"],interval(x)])
    report("property_control_analysis",f"""
# 形成能代理与条件控制

目标为 −1 eV/atom，命中窗 ±0.35 eV/atom。全部请求命中分母 500。合理结构内命中分母是所有合理结构，缺代理为未命中。MAE 分母为有预测的合理结构，覆盖率另列。相同 Request ID 双端都合规的共同覆盖分析按组配对重抽。生成出来的两端结构可能不同。仅为冻结代理评价。

{tab(["Seed","臂","解码","代理 n","覆盖率","MAE","全请求命中","合理结构内命中"],prop)}

{tab(["T1 相对对照","MAE 差及 CI","共同覆盖 n","覆盖组","共同覆盖 MAE 差及 CI"],pp)}

[完整结果与分 Seed 统计](../data/generation_analysis.json)
""")
    ledger=DATA/"gpu_ledger.jsonl"
    runs=[json.loads(l) for l in ledger.read_text().splitlines()] if ledger.exists() else []
    total=sum(r["held_s"] for r in runs)
    cards=Counter()
    stages=Counter()
    for r in runs:
        cards[r["index"]]+=r["held_s"]
        stages[r["stage"]]+=r["held_s"]
    times=[]
    for seed in DESIGN["seeds"]:
        receipts=[RUNS/"train"/str(seed)/a/"receipt.json" for a in ("T0","T1")]
        if not all(p.exists() for p in receipts):
            continue
        a,b=map(load,receipts)
        phases=("forward_s","backward_s","optimizer_s")
        active=lambda r:sum(r["counts"][k] for k in phases)
        times.append([seed,fmt(active(a),2),fmt(active(b),2),fmt(active(b)/active(a),3),
                      fmt(b["wall_s"]/a["wall_s"],3),
                      fmt((b["peak_allocated_bytes"]-a["peak_allocated_bytes"])/2**20,2),
                      fmt((b["peak_reserved_bytes"]-a["peak_reserved_bytes"])/2**20,2),
                      fmt(b["target_cpu_construct_s"]["train"]-a["target_cpu_construct_s"]["train"],4)])
    report("compute_efficiency",f"""
# 实际运行成本

总计 {total:.3f} 卡秒，{total/3600:.5f} GPU·h（硬上限 3）。各阶段 {dict(round_dict(stages))} 卡秒，各物理卡 {dict(round_dict(cards))} 卡秒。训练计入过程启动、移入模型、验证、写盘和等待。只有冻结 H1 参加推理，不调用训练排序头。共享负载不可用于推断两精度的纯硬件时间差。

{tab(["Seed","T0 三相秒","T1 三相秒","三相比 T1/T0","训练墙钟比","分配显存差 MiB","预留显存差 MiB","CPU 训练目标读入与转换秒差"],times)}

下表流水线延迟为该模型 GPU 进程启动至此单元 CPU 产物完成，可能含排队。模型 token/GPU秒以冻结采样器实际计算的批行 token 计，包含已采出首 EOS 的行在固定网格上继续计算的位置。唯一结构/分钟使用三段串行服务时间之和，利于与 P50 同口径。训练目标读入与转换同时计 NPZ 整数快照解压，分开计的整数距离构造耗时及精度转换见输入锁。CPU 固定 24 workers 及原后端，不计 GPU·h。

{tab(["Seed","臂","解码","模型 token/GPU秒","GPU 解码秒","CPU 重构秒","匹配秒","端到端延迟秒","合理唯一/分"],cost)}

[账本](../data/gpu_ledger.jsonl) · [峰值及训练三相](P52_training_results.md) · [CPU 流水线](../data/cpu_pipeline.json)
""")

def round_dict(vals):
    return [(k, round(v,3)) for k,v in vals.items()]

def gate_result(rank,gen):
    a=rank["aggregate"].get("all",{}).get("strict_pair_accuracy")
    ag=gen["aggregate"]
    per=gen["comparison_by_seed"]
    gates={}
    gates["ranking"]=(a["delta"]>=DESIGN["ranking_gain"] and sum(x>0 for x in a["seed_values"])>=2
                      and min(a["seed_values"])>=-.01) if a else None
    get=lambda other,mode,metric:ag.get(f"T1-{other}:{mode}",{}).get(metric)
    c0=get("T0","C0","unique");c2=get("T0","C2","unique")
    gates["C0"]=(c0["ci"][0]>=DESIGN["c0_noninferiority"]) if c0 else None
    gates["C2"]=(c2["delta"]>=DESIGN["c2_gain"] and c2["ci"][0]>0 and min(c2["seed_values"])>-.02) if c2 else None
    for other in ("K2","W3"):
        z=get(other,"C2","unique")
        gates[f"C2_{other}"]=z["ci"][0]>=DESIGN["strong_noninferiority"] if z else None
        for d in ("C0","C2"):
            q=get(other,d,"novel")
            r=get(other,d,"training_match")
            geometry=[per.get(f"{s}:T1-{other}:{d}",{}).get("geometry_ratio") for s in DESIGN["seeds"]]
            gates[f"novel_{other}_{d}"]=q["ci"][0]>=DESIGN["novel_noninferiority"] if q else None
            gates[f"train_match_{other}_{d}"]=r["ci"][1]<=.02 if r else None
            gates[f"geometry_{other}_{d}"]=min(geometry)>=DESIGN["geometry_ratio"] if None not in geometry else None
    for d in ("C0","C2"):
        x=get("MLE",d,"proxy_mae")
        cover=[r["rate_proxy_coverage"] for r in gen["cells"] if r["arm"]=="T1" and r["decode"]==d]
        gates[f"proxy_{d}"]=x["ci"][1]<=DESIGN["property_margin"] if x else None
        gates[f"coverage_{d}"]=min(cover)>=DESIGN["proxy_coverage"] if len(cover)==3 else None
    if all(v is True for v in gates.values()):
        verdict="A · CONDITIONAL GO"
        note="目标精度改善转化为生成收益。下一阶段可先论证结构专用排序目标，FP32 本身归为数值实现。"
    elif gates["ranking"] is False:
        verdict="C · STOP"
        note="预注册首现排序学习门未过。保留生成和分 Seed 证据，关闭当前精度修复路线。"
    elif c0 and c0["delta"]>0 and (gates["C2"] is False or any(gates[x] is False for x in ("C2_K2","C2_W3"))):
        verdict="D · STOP"
        note="C0 有正向点估计，C2 或强基线结构护栏未过。关闭当前精度修复路线。"
    elif gates["ranking"] is True and any(v is False for k,v in gates.items() if k!="ranking"):
        verdict="B · STOP"
        note="排序学习改善未转化为满足护栏的生成收益。关闭当前精度修复路线。"
    else:
        verdict="INCONCLUSIVE"
        note="关键配对缺失或无法验证。现有证据不足以放行，未填补未执行项。"
    return verdict,note,gates

def decisions(rank,gen):
    verdict,note,gates=gate_result(rank,gen)
    dump(DATA/"decision.json",dict(verdict=verdict,reason=note,gates=gates))
    g=gen["aggregate"]
    r=rank["aggregate"]
    ranks=[(k,interval(r.get(k,{}).get("strict_pair_accuracy"),100,2)) for k in ("all","reference","u","v","period")]
    ntp=[(k,interval(r.get(k,{}).get("nll"))) for k in ("all","long","eos","structure")]
    outcomes=[(k,interval(g.get(k,{}).get("unique"),100,2),interval(g.get(k,{}).get("novel"),100,2),
               interval(g.get(k,{}).get("proxy_mae"))) for k in ("T1-T0:C0","T1-T0:C2","T1-K2:C0","T1-K2:C2",
                   "T1-W3:C0","T1-W3:C2","T1-MLE:C0","T1-MLE:C2")]
    report("decision",f"""
# P52 最终决定

**{verdict}**。{note}

P50/P51 封存件只读。CPU 确认 FP16 的 251,575 个首分并列全由舍入引起，FP32 恢复真实距离的区分度。作者正式训练代码同样使用 FP16 目标，并有与本地不同的框架及序列边界处理。

## 排序和 Next Token

{tab(["槽","严格首现排序差（pp）"],ranks)}

{tab(["NTP 子集","NLL 差（nat/token）"],ntp)}

{tab(["对照","合理唯一（pp）","训练外合理唯一（pp）","代理 MAE 差"],outcomes)}

## 逐项门控

{tab(["门","结果"],[(k,"PASS" if v is True else "FAIL" if v is False else "未核查") for k,v in gates.items()])}

三个训练 Seed 方向及区间详见分 Seed 报告。FP32 精度优化本身不足以确立原创算法。计算开销在共享设备上按观测报告，见独立账本。

[排序](P52_ranking_learning_analysis.md) · [NTP](P52_next_token_analysis.md) · [生成](P52_generation_results.md) · [多样性](P52_diversity_novelty_analysis.md) · [属性](P52_property_control_analysis.md) · [成本](P52_compute_efficiency.md)
""")
    follow=("可先预注册 Structure-aware TOP 的消融，验证结构目标是否提供超过这次数值变体的独立收益。"
            if verdict.startswith("A") else
            "优先做周期图关系联合预测的 CPU 可证伪检查。将节点重编号、反向边、周期平移下的下一完整边事件映射到同一等价类，测试当前前缀提供的合法关系是否归一化、是否泄漏未来、以及对原有 H1 边缘概率是否一致。预先与 P35 指针头、P18 图偏置、P19 端点损失做机制去重。不能建立无泄漏且可检验的等价约束时停止。")
    report("next_research_plan",f"""
# 后续研究

P52 判定为 **{verdict}**。{note}

{follow}

下一机制目前只有设计。任何进一步训练需要新实验协议与资源批准。
""")

def main():
    rank=load(DATA/"ranking_analysis.json")
    gen=load(DATA/"generation_analysis.json")
    rank_reports(rank)
    gen_reports(gen)
    decisions(rank,gen)

if __name__=="__main__":
    main()
