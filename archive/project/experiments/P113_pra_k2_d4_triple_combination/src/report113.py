"""Render readable stage reports from the frozen estimators and raw ledgers."""
from core113 import *
from stats113 import CORE, FINAL
from select111 import QUALITY
import numpy as np
import json


def fmt(value, precision=4, factor=1):
    return "—" if value is None else f"{factor*value:.{precision}f}"


def span(values, factor=1):
    return "—" if values is None else "["+", ".join(fmt(x,4,factor) for x in values)+"]"


def pp(value):
    return fmt(value, 3, 100)


def ctable(names, body):
    head="| "+" | ".join(names)+" |"
    return "\n".join([head,"| "+" | ".join("---" for _ in names)+" |",
           *["| "+" | ".join(str(v) for v in row)+" |" for row in body]])


def effects_table(data, contrasts, metrics):
    index={(x["contrast"],x["metric"]):x for x in data}
    body=[]
    for c in contrasts:
        for met in metrics:
            v=index[c,met]
            fac=100 if met in (*QUALITY,"unique_ratio") else 1
            body.append((c,met+(" (pp)" if fac==100 else ""),fmt(v.get("effect"),5,fac),span(v.get("ci95"),fac),
                         span(v.get("by_seed"),fac),span(v.get("seed_ci95"),fac),v["n_targets"]))
    return ctable(("对比","指标","差","按目标95% CI","各训练 seed 差","训练 seed t 区间","目标数"),body)


def pilot():
    g=read(M/"pilot_gate.json")
    run=read(M/"pilot_lease.json")
    r=read(D/"pilot/generation_receipt.json")
    md("Pilot_Results",f'''
# P113 Pilot

Pilot 工程门 **{g["status"]}**。从 P111 验证排序取 32 个先验条件，在 9301 的四模型上生成 {g["candidates"]} 条，得到 {g["valid"]} 条符合结构条件的候选。代理联合覆盖率 {pp(g["joint_prediction_coverage"])}%。八组 D2/D4、候选数量、随机流、选择日志与端点文件完成对齐。计费 {run["gpu_h"]:.6f} GPU·h，GPU {run["card"]["index"]}，资源释放 {run["device_released"]}。正式 104 个目标的外推 GPU 时间 {g["test_GPU_seconds_estimate_with_35pct"]:.1f} 秒，含 35% 波动。可用 {g["available_test_GPU_seconds"]:.1f} 秒。

| 模型 | 候选 | 主头 max abs | 缓存验证点 |
| --- | ---: | ---: | ---: |
'''+"\n".join(f'| {a["model"]["method"]} | {a["requests"]} | {a["chunks"][0]["parity"]["max_abs"]:.3g} | {a["chunks"][0]["parity"]["points"]} |' for a in r["timings"])+f'''

只用 Pilot 中同池距离差的 SD {g["pilot_geometry_delta_sd"]:.5f} 规划精度。在双侧 α=.05、未计三个训练 seed 的估计误差且 Pilot SD 可迁移时，104 个目标对 {g["planned_absolute_effect"]:.4f} 距离变化约有 {pp(g["normal_approx_power"])}% 功效，80% MDE {g["min_detectable_80pct_absolute"]:.5f}；三阶的最小可检测量可能更高。该估计未用于删改条件、选择指标或改变阈值。Pilot 不参与正式推断。

[运行门](../manifests/pilot_gate.json) · [账户](../manifests/pilot_lease.json) · [原始与分组数据](../data/pilot/)。
''')


def formal():
    p=D/"test"
    a=read(p/"eight_cell_summary.json")
    b=read(p/"pool_summary.json")
    e=read(p/"paired_effects.json")
    d=read(p/"decision.json")
    costs=read(p/"cost_receipt.json")
    base=read(M/"pilot_lease.json")
    lease=costs["lease"]
    gen=read(p/"generation_receipt.json")
    recon=read(p/"evaluation/work/geometry_receipt.json")
    status=sum(recon["status_counts"].values())
    assert status==gen["requests"]==9984 and gen["tapes"]==2496
    assert lease["status"]==base["status"]=="PASS" and lease["device_released"] and base["device_released"]
    assert sum(x["gpu_h"] for x in (base,lease))<=1
    stats={(q["contrast"],q["metric"]):q for q in e}
    gr={q["group"]:q for q in a}
    quality_grid=ctable(("单元","模型","选择","固定槽","CIF解析 %","合理 CIF %","形成能命中 %","带隙参考命中 %","联合命中 %"),[
        (q["group"],q["model"],q["method"],q["n_slots"],*(pp(q[f]) for f in ("parsed",*QUALITY))) for q in a])
    die=ctable(("单元","组成内距离","成对距离中位数","最近邻","唯一有效 %","几何簇/池","最大簇比例 %","E3类/池覆盖 %"),[
        (q["group"],fmt(q["geometry"]),fmt(q["median_pairwise"]),fmt(q["nearest"]),pp(q["unique_ratio"]),fmt(q["geometry_clusters"],3),
         pp(q["max_cluster_share"]),pp(q["e3_coverage"])) for q in a])
    qtable=ctable(("同池比较",*(q+" 差 pp (同时下界)" for q in QUALITY)),[
        (f"G{p}{k}1-G{p}{k}0",*(f"{pp(stats[f'G{p}{k}1-G{p}{k}0',q]['effect'])} ({pp(stats[f'G{p}{k}1-G{p}{k}0',q]['simultaneous4_lcb'])})" for q in QUALITY))
        for p,k in ((0,0),(0,1),(1,0),(1,1))])
    controls=("G111-G110","G111-G101","G111-G011","G110-G000")
    factor=("PRA","K2","D4","PRA×K2","PRA×D4","K2×D4","PRA×K2×D4","PRA×K2 at D2","PRA×K2 at D4")
    audits=rows(p/"teacher_diagnostics.csv")

    def ratio(data,num,den):
        n=sum(int(q[den] or 0) for q in data)
        return (pp(sum(int(q[num] or 0) for q in data)/n) if n else "—")+f" / {n}"

    teacher_lines=[]
    for name in ARMS:
        r=[q for q in audits if q["model"]==name]
        active=[q for q in r if q["pure_pointer_correct"]!=""]
        teacher_lines.append((name,len(r),ratio(r,"main_endpoint_correct","reference_endpoint_n"),
                              ratio(active,"pure_pointer_correct","reference_endpoint_n"),
                              ratio(r,"auxiliary_correct","auxiliary_n")))
    qual_table=ctable(("模型","候选","CIF解析 %","合理 %","形成能 %","带隙参考 %","联合 %","距离","合格/8"),
            [(arm, q["requests"],*(pp(q[f]) for f in ("parsed",*QUALITY)),fmt(q["geometry"]),fmt(q["eligible_n"],3)) for arm,q in b.items()])
    poolcmp=[r for r in rows(p/"pool_paired_effects.csv") if r["contrast"] in ("PRA-K2-K2","PRA-K2-PRA")
              and r["metric"] in (*CORE,"eligible_n","pool_mean_P0_MAE")]
    pc=ctable(("比较（全 K）","指标","差","配对目标 95% CI"),[
         (r["contrast"],r["metric"]+(" (pp)" if r["metric"] in (*QUALITY,"unique_ratio") else ""),
          fmt(float(r["effect"]),4,100 if r["metric"] in (*QUALITY,"unique_ratio") else 1),
          span(json.loads(r["ci95"]),100 if r["metric"] in (*QUALITY,"unique_ratio") else 1))
         for r in poolcmp if r["ci95"]])
    filters=defaultdict(list)
    for r in rows(p/"selection_ledger.csv"):
        if r["group"] in ("G001","G011","G101","G111") and r["eligible"]=="False":
            filters[r["group"]].append(float(r["P0_error"]) if r["P0_error"]!="" else None)
    filter_table=ctable(("D4单元","合格候选比例 %","锚点/池","MaxMin/池","回退/池","回退槽 %","过滤外候选数","其中 P0 可计算数","过滤外有限 P0 MAE","过滤外有限 P0 25/50/75%"),[
        (q["group"],pp(q["eligible_n"]/8),fmt(q["quality_anchor"],3),fmt(q["maxmin"],3),fmt(q["quality_fallback"],3),pp(q["quality_fallback"]/3),
         len(filters[q["group"]]),sum(x is not None for x in filters[q["group"]]),
         fmt(mean(filters[q["group"]]),4), quartiles(filters[q["group"]])) for q in a if q["method"]=="D4"])
    costs_table=ctable(("单元","候选数","GPU 服务秒","GPU 账本分摊 h","候选服务均值延迟 s","候选延迟 p95 s",
        "选择 ms/池","生成合理 CIF/min","合理 CIF/端到端分钟","Unique Valid CIF/GPU·h（账本分摊）","端到端 amortized s/池"),[
        (q["group"],q["candidates"],fmt(q["gpu_service_wall_s"],2),fmt(q["allocated_lease_gpu_h"],6),
         fmt(q["conditional_mean_request_service_latency_s"],3),fmt(q["conditional_p95_request_service_latency_s"],3),
         fmt(q["selector_s_per_pool"],3,1000),fmt(q["reasonable_cif_per_gpu_min"],2),
         fmt(q["reasonable_cif_per_amortized_pipeline_min"],2),fmt(q["unique_cif_per_allocated_lease_gpu_h"],1),
         fmt(q["end_to_end_amortized_s_per_pool"],3)) for q in a])

    md("Candidate_Pool_Analysis",f"""
# P113 候选池分析

{qual_table}

{pc}

每模型 {gr["G111"]["candidates"]} 条原始候选。四个模型各有 312 个目标×训练 seed 池，比较采用每池恰好八个 Slot。全 {status} 个请求保留完整状态。合法自然 EOS 的精确 SLICES+重构 seed 重用 {recon["exact_work_reuse"]} 个计算，{recon["unique_jobs"]} 个实际重构任务。同一池结构计入时按组成匹配。

## 原生预测诊断

"""+ctable(("模型","参考晶体 × seed","融合/主头端点 Top-1 % / 标签数","纯指针 Top-1 % / 标签数","t+2 Top-1 % / 标签数"),teacher_lines)+"""

参考诊断以同一已知 SLICES 的有效端点标签比较。生成与选择使用自由完成，参考序列无从参与候选选择。t+2 为普通辅助词表预测，主头端点 Top-1 相对完整词表。

[候选配对 CI](../data/test/pool_paired_effects.csv) · [池数据](../data/test/pools.json) · [逐参考标签](../data/test/teacher_diagnostics.csv)。
""")
    md("D4_Selection_Results",f"""
# P113 D4 选择机制

{filter_table}

同一行 D4 的合格率分母为每池 8。回退槽分母为每池 3。过滤外候选含不合理结构和缺失质量分数；P0 MAE 只在其有限项上计算，缺失数量由总数减分数可计算数。D4 按 P0 合格条件确定锚点，在合格剩余项 MaxMin，槽不足才使用 D2 排序。D2 与 D4 共享同一批已评价候选。

{effects_table(e,controls,("geometry","unique_ratio"))}

[逐候选选择日志](../data/test/selection_ledger.csv) · [全部最终输出](../data/test/eight_group_by_target_seed.csv)。
""")
    md("Quality_Analysis",f"""
# P113 最终候选质量

{quality_grid}

百分点与 95% 同时单侧下界，界限 −2 pp。按同模型的四项质量族进行 Bonferroni 校正。

{qtable}

{effects_table(e,controls,QUALITY)}

形成能与带隙为相同重构端点上的 ALIGNN 代理，带隙比较针对参考值，形成能为模型条件。固定 R=3 的槽分母包括缺失预测和失败结构。MAE 的有限项分母、G111 对两个双组件系统的 8 项质量同时下界与逐目标记录一起归档。[完整护栏与 CI](../data/test/decision.json) · [均值及有限分母](../data/test/eight_cell_summary.csv)。
""")
    md("Diversity_Analysis",f"""
# P113 固定组成多样性

{die}

同一目标组成及元素声明在八单元完全一样。几何主指标是固定三槽均值，失败槽涉及的成对距离记零；E3 去重为池内双向 StructureMatcher。簇以 P111 距离 .20 的 complete-linkage 定义，最大簇占比用可用指纹作分母。补充报告仅有唯一有效结构时的条件均值以及角度指纹，避免把失败变化直接解释为构型变化。

{effects_table(e,controls,("geometry","unique_ratio","unique_conditional_geometry","nearest","geometry_clusters","max_cluster_share"))}

[指纹原数组](../data/test/fingerprints.npz) · [原始配对效果](../data/test/paired_effects.csv)。
""")
    md("Factorial_Interaction_Analysis",f"""
# P113 三因素效应

三个主效应对其余因子平均。两阶对第三因子平均。三阶是 D4−D2 的模型差中差。括号中的目标区间固定这三组训练权重，训练 Seed t 区间单列。三个训练 Seed 为 9301、9302、9303。主交互终点是同组成结构距离。

{effects_table(e,factor,("geometry","unique_ratio","valid","joint"))}

P93 的历史 +0.13 pp、95% 训练 seed CI [−4.89,+5.16] 对应其历史 ALIGNN 联合产出定义，P113 的联合定义是固定组成端点同时命中形成能和参考带隙。二者保留各自口径。

[所有预设对比及终点](../data/test/paired_effects.csv) · [系数矩阵](../data/test/factorial_contrast_coefficients.csv) · [计算源码](../src/stats113.py)。
""")
    md("Compute_Cost_Analysis",f"""
# P113 计算成本

Pilot {base["seconds"]:.2f} s / {base["gpu_h"]:.6f} GPU·h（compute-2 GPU {base["card"]["index"]}），正式 {lease["seconds"]:.2f} s / {lease["gpu_h"]:.6f} GPU·h（compute-2 GPU {lease["card"]["index"]}），本轮累计 **{base["gpu_h"]+lease["gpu_h"]:.6f} GPU·h**。正式持卡包含守卫查询超时停止的 {lease["raw_stopped_gpu_h"]:.6f} GPU·h 和接续的 {lease["recovery_gpu_h"]:.6f} GPU·h。三次守卫均记录卡 UUID、进程快照和退出回收。训练复用 P93，不计入本轮。

{costs_table}

部署比较每个配置承担整池 K=8 的生成成本。实际实验中 D2/D4 共池只计一次。账本分摊包括加载、测量和守卫差额，按采样服务时钟比例分摊；模型时钟、峰值显存和产物探针原始值单列。[GPU 正式总账本](../manifests/test_completed_lease.json) · [首段停止原件](../manifests/test_lease.json) · [续接账本](../manifests/test_continuation_lease.json) · [计算原表](../data/test/eight_cell_summary.csv)。

CPU P96 {costs["cpu_stage_seconds"]["p96"]:.2f} s，P0 {costs["cpu_stage_seconds"]["p0"]:.2f} s，ALIGNN {costs["cpu_stage_seconds"]["alignn"]:.2f} s，几何/E3 {costs["cpu_stage_seconds"]["metrics"]:.2f} s。P0/ALIGNN 并行，端到端 amortized 延时是候选比例分摊后的管线时钟估计。D4 选择算术排除两方法共有的 CPU 重构、预测及指纹。不同模型候选长度和吞吐有差异，等候选数不强制等 GPU 时间。原段完整分块的 sampling 秒来自写出时保留的日志，精度 0.01 秒；原段未生成模型汇总中的额外探针时钟和峰值只在续接覆盖范围内记录。GPU 实测总账本含全部中止开销。

[P93 历史训练预算](../../P93_pra_k2_synergy_validation/reports/P93_training_results.md) · [阶段成本凭据](../data/test/cost_receipt.json)。
""")
    v=d["geometry_effect"];u=d["unique_effect"];j=d["three_way_geometry"]
    hist=stats["PRA×K2","joint"]
    verdict=d["verdict"]
    supported=j["ci95"][0]>0 and j["seed_ci95"][0]>0
    synergy=("在该组固定目标和三个训练 seed 中，两个区间都支持正三阶交互。"
             if supported else "现有结果未建立跨目标与训练 seed 均可靠的正三阶协同。")
    improv=[o for o,z in d["comparisons"].items() if z["practical_advantage"] and
            all(v>=-.02 for v in z["quality8"].values())]
    main_config=("G111 达到自身非劣效和同池多样性门，并有超过双组件对照的实际收益证据。"
                 if verdict=="GO" and len(improv)==2 else
                 "默认建议保留更简单的 PRA+D4。三者联合结果可用于补充呈现质量和多样性权衡。")
    remarks=[]
    for other, d0 in d["comparisons"].items():
        x=d0["curves"]["geometry"]; y=d0["curves"]["unique_ratio"]
        remarks.append(f'- G111−{other} 距离 {x["effect"]:+.5f}，95% CI {span(x["ci95"])}；唯一率 {y["effect"]*100:+.3f} pp，95% CI {span(y["ci95"],100)}。预注册实际优势证据 {d0["practical_advantage"]}，账本和质量护栏见完整表。')
    md("GO_STOP_Decision",f"""
# P113 裁决

**{verdict}**

G111 相对同池 G110 的同组成距离差 {v["effect"]:+.5f}（{v["relative"]*100:+.2f}%），95% CI {span(v["ci95"])}。唯一有效率差 {u["effect"]*100:+.3f} pp，95% CI {span(u["ci95"],100)}。质量四护栏同时下界（合理、形成能、带隙参考、联合）依次为 {", ".join(pp(d["quality_lcb"][q]) for q in QUALITY)} pp，非劣效通过 {d["quality_noninferior"]}。e3 与绝对质量须同时查看。

{chr(10).join(remarks)}

几何三阶交互为 {j["effect"]:+.5f}，目标 95% CI {span(j["ci95"])}、训练 seed 95% CI {span(j["seed_ci95"])}。PRA×K2 的联合属性交互为 {hist["effect"]*100:+.3f} pp，目标 CI {span(hist["ci95"],100)}。相对 G101/G011 的实用优势、可替换性或成本不足均保留各自裁决，三阶与工程组合效用分别报告。{synergy} {main_config} 正式端点 {status}，冻结训练 seed 三个，目标 104。所有命中基于代理，任务条件为固定组成。

[机器可读判定](../data/test/decision.json) · [完整阶效应](P113_Factorial_Interaction_Analysis.md)。
""")
    names=("Checkpoint_Audit","Implementation_Compatibility","Experiment_Protocol","Pilot_Results","Candidate_Pool_Analysis",
           "D4_Selection_Results","Quality_Analysis","Diversity_Analysis","Factorial_Interaction_Analysis","Compute_Cost_Analysis","GO_STOP_Decision")
    (H/"README.md").write_text(f"""# P113 | PRA-MLE × K2 Parallel MTP × D4

**{verdict}**。四模型三训练 seed，104 个固定组成条件。公平比较 9,984 个候选，D2 与 D4 每池 8 选 3。联合模型复用 P93 权重。实际 {base["gpu_h"]+lease["gpu_h"]:.6f} GPU·h。

{chr(10).join(f"- [{q}](reports/P113_{q}.md)" for q in names)}

[正式八组](data/test/eight_cell_summary.csv) · [逐 seed × 目标](data/test/eight_group_by_target_seed.csv) · [效应与区间](data/test/paired_effects.csv) · [原始数据](data/test/) · [SHA256](SHA256SUMS)。
""")
    print(verdict,v["effect"],d["quality_lcb"],j["effect"],flush=True)


def quartiles(values):
    valid=[x for x in values if x is not None]
    return span(np.quantile(valid,[.25,.5,.75]).tolist()) if valid else "—"


def mean(values):
    vals=[x for x in values if x is not None]
    return sum(vals)/len(vals) if vals else None


if __name__=="__main__":
    import sys
    if sys.argv[1]=="pilot":
        pilot()
    else:
        formal()
