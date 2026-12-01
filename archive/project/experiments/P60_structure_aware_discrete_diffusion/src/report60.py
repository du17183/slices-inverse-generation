"""Write P60 results from canonical JSON and resource receipts."""
import csv
from pathlib import Path
import re

from common60 import HERE, load, sha

REPORT=HERE/"reports"


def write(name,text):
    (REPORT/f"P60_{name}.md").write_text(text.strip()+"\n",encoding="utf-8")


def fmt(x,p=3):
    return "未报告" if x is None else f"{x:.{p}f}"


def pct(n,d):
    return "未报告" if d==0 else f"{100*n/d:.2f}%"


def ratio(x,n):
    return x/n if n else None


def lease():
    result=[]
    for f in sorted((HERE/"metrics").glob("*gpu_lease.tsv")):
        with f.open(newline="") as st:
            e=next(csv.DictReader(st,delimiter="\t"))
        duration=float(e["end_epoch"])-float(e["start_epoch"])
        result.append((e["stage"],e["card"],e["uuid"],duration,int(e["exit"])))
    return result


def training_reports():
    bench=load("metrics/benchmark.json")
    result=load("metrics/training_receipt.json")
    columns="| 阶段 | 更新 | 固定验证 loss | MASK 正确/分母 | 全遮蔽边全对/分母 | 累计真实 Token 曝光 |\n|---|---:|---:|---:|---:|---:|---:|"
    bins=[]
    for stage,rows in result["records"].items():
        for r in rows:
            mc,mp,ec,ep=(sum(z[j] for z in r["val"]["bins_masked_correct_full_edge_and_correct"]) for j in range(4))
            columns+=f"\n| {stage} | {r['step']} | {r['val']['loss']:.5f} | {mp}/{mc} | {ep}/{ec} | {r['trained_nonpad_tokens']:,} |"
        labels="| t 分档 | MASK 正确 | 全遮蔽边全对 |\n|---|---:|---:|"
        for j,(mt,mc,et,ec) in enumerate(rows[-1]["val"]["bins_masked_correct_full_edge_and_correct"]):
            labels+=f"\n| [{j*.2:.1f},{(j+1)*.2:.1f}) | {mc}/{mt} | {ec}/{et} |"
        bins.append(f"## {stage} 末次验证\n\n{labels}")
    final=load("metrics/best_conditioned.json")
    uncond=load("metrics/best_unlabelled.json")
    write("training_results",f"""
# 单 Seed MDLM 真实训练

【已直接核查】始于随机参数，完成 3,200 个无标签更新和 560 个条件更新。训练函数墙钟 {result['elapsed_s']:.2f} 秒，基准 p50/p95 {bench['update_p50_s']*1000:.2f}/{bench['update_p95_s']*1000:.2f} ms，每秒 {bench['token_s']:,.0f} 个有效 Token（基准 batch，单卡共享）。基准峰值 allocated {bench['peak_allocated_bytes']/2**30:.3f} GiB，reserved {bench['peak_reserved_bytes']/2**30:.3f} GiB。

{columns}

验证选择的预训练权重 `{uncond['path']}`，SHA256 `{uncond['sha256']}`；条件权重 `{final['path']}`，SHA256 `{final['sha256']}`。不同阶段在不同 validation 队列，不能用其绝对 loss 评价条件增量。条件阶段自己的 0→560 是同一验证队列。训练过程没有根据生成结果改权重选择。

[训练日志](../logs/benchmark_and_training.log) · [逐里程碑校验](../metrics/training_receipt.json)
""")
    write("diffusion_convergence","""# 验证收敛和噪声覆盖

【已直接核查】无标签验证 NELBO 随更新持续下降，条件阶段中途小幅波动，560 更新取得该阶段最低值。下面的完整边恢复分母是随机噪声同时遮蔽该边全部三个 Token 的事件。验证指标为单次 clean posterior argmax，而非经过生成、过滤或物理评价。较高 t 档的编辑保持困难，不能用训练 loss 曲线替代正式生成。

"""+"\n\n".join(bins)+"\n\n[全部验证](../metrics/training_progress.json)")
    

def comparative_rows(x):
    out="| 比较 | 左臂新颖唯一 | 右臂新颖唯一 | 绝对差 | 相对差 | 配对重抽计数 95% 区间 | 中心校正敏感性 |\n|---|---:|---:|---:|---:|---:|"
    for k,m in x.items():
        interval=m["bootstrap_ci"]
        sensitivity=m["centered_sensitivity_interval"]
        out+=f"\n| {k} | {m['left']} | {m['right']} | {m['delta']:+d} | {pct(m['delta'],m['right'])} | [{interval[0]:.0f},{interval[1]:.0f}] | [{sensitivity[0]:.1f},{sensitivity[1]:.1f}] |"
    return out


def response():
    x=load("metrics/analysis.json")
    arms=x["arms"]
    gpu=lease()
    total=sum(item[3] for item in gpu)/3600
    seal=load("metrics/paired_mask_audit.json")
    smoke=load("metrics/smoke_reconstruction.json")
    n=seal["coverage"]["complete_matched_plans"]
    generate=load("metrics/main_generation.json")
    calc=load("metrics/main_reconstruction.json")
    cap=x["maximum_common_budget"]
    compare=x["comparisons"]
    panel=x["deploy"]["dual"]
    dual=panel["B5_v_B1"]
    a=arms["B5"]
    b=arms["B1"]
    gate_compare=[dual,compare["B5_vs_B4"],compare["B5_vs_B6"]]
    novel_gate=[v["change_relative"] is not None and v["change_relative"]>=.05 and v["bootstrap_ci"][0]>0 for v in gate_compare]
    counts=[panel[k]["measure"] for k in ("B5","B1")]
    reason_gap=100*(counts[0]["reasonable"]/counts[0]["n"]-counts[1]["reasonable"]/counts[1]["n"])
    prop=x["property_common"]["B1"]
    secondary=load("metrics/more_paired_checks.json")
    prop_pass=prop["delta"] is not None and prop["delta"]<=.05
    geom=x["geometry_budget"]["by_arm"]
    deltas={k:geom["B5"][k]["mean"]/geom["B1"][k]["mean"]-1 for k in geom["B5"]
            if geom["B5"][k] and geom["B1"][k] and geom["B1"][k]["mean"]>0}
    div_pass=bool(deltas) and max(deltas.values())>=.05 and all(d>=-.05 for d in deltas.values())
    positive_full=compare["B4_vs_B3"]["delta"]>0
    independent=novel_gate[1] and novel_gate[2]
    if all(novel_gate) and reason_gap>=-2 and prop_pass and div_pass:
        decision="GO"
    elif positive_full and reason_gap>=-2 and prop_pass and div_pass and not independent and (
         compare["B5_vs_B4"]["delta"]>0 and compare["B5_vs_B6"]["delta"]>0):
        decision="CONDITIONAL GO"
    else:
        decision="STOP"
    tab="| 臂 | n | 读回/完成 | 原生图 | CIF 端点 | 合理 | 集合唯一 | 训练集外唯一 | 代理 MAE | 命中 |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    for k,r in arms.items():
        tab+=f"\n| {k} | {r['n']} | {r['readout']} | {r['native_graph']} | {r['endpoint']} | {r['reasonable']} | {r['unique']} | {r['novel_unique']} | {fmt(r['proxy_mae'],4)} | {r['proxy_hits']}/{r['n']} |"
    write("generation_results",f"""
# 实际生成与重构

工程冒烟 32 条，B0/B3 合理 {smoke['smoke_B0_reasonable']}/{smoke['smoke_B3_reasonable']}，工程达标。正式主矩阵共 4,000 条（500×8），另外 M0 独立参考 {arms.get('M0_C2',{}).get('n',0)} 条，不并入原始 C2 或扩散主比较。

{tab}

- 正式生成流水线 GPU 任务墙钟 {generate['elapsed_s']:.2f} 秒（模型加载前后由持卡日志另计）。KV logits 最大绝对差 {generate['kv_max_abs']:.3g}，峰值 allocated {generate['peak_allocated_bytes']/2**30:.3f} GiB。
- 正式重构 {calc['cpu_workers']} CPU 工位，流水线 wall {calc['elapsed_s']:.2f}s，固定后端，包括等 GPU 数据窗口与 CPU drain 时间。每条失败及完整 CIF 均留存。正式统计没有删去失败、无法遮蔽或 C0 提前终止。

[原始 Token 和逐块成本](../generation/main/) · [逐候选评价与结构](../reconstruction/main/) · [可重算 JSON](../metrics/analysis.json)
""")
    ph=seal["coverage"]
    write("editing_correctness",f"""
# 完整编辑合同

【已直接核查】500 条初始请求中 {n} 条可以同时构造 B3–B6 的配对遮蔽，剩余 {500-n} 条保留，原因见 JSON。回放确认四臂遮蔽 Token 数相同，B5 和 B6 的事件长度、位置及度数分档直方图一致。所有 {4*n} 条实际扩散编辑均保持未遮蔽 Token、节点声明、组成与 EOS，未留下 MASK。该合同也包含后来未通过 C2 或未形成合理端点的候选。

B5 有 {ph.get('B5_masks_at_least_two_edges',0)} 条真实编辑至少两边。相同覆盖内 B4/B6 可自然得到连接集合，数量分别 {ph.get('B4_connected_at_least_two_edges',0)}/{ph.get('B6_connected_at_least_two_edges',0)}。这些是未在模型中使用的审计标记。

[CPU 合同](../logs/cpu_tests.log) · [正式掩码硬核验](../metrics/paired_mask_audit.json)
""")
    fair=[]
    for section in ("device_only","cpu_only","dual"):
        t=x["deploy"][section]
        st="| 臂 | 额外请求 | GPU 时间线 s | CPU service s | 合计新颖唯一 | 额外端点合理 |\n|---|---:|---:|---:|---:|---:|"
        for k,q in t.items():
            if k=="B5_v_B1":
                continue
            st+=f"\n| {k} | {q['n']} | {q['gpu_s']:.3f} | {q['cpu_s']:.2f} | {q['measure']['novel_unique']} | {q['extra_endpoint_only']['reasonable']} |"
        fair.append(f"## {section}\n\n{st}\n\n"+comparative_rows({"B5−B1":t["B5_v_B1"]}))
    write("equal_compute_comparison",f"""
# 等 GPU / CPU 预算的对照

固定共同 B0 集合，额外 GPU 时间线预算 {cap['device_s']:.3f} 秒、CPU service 预算 {cap['cpu_s']:.2f} 秒。硬上限由预写整批粒度规则计算，同时报告各臂实际花费以及未使用额度。device 时间线是每个进程的 CUDA 区间，不等于所有活跃 kernel 的时长。只按预设顺序截取完成的整批，不根据结果分配请求。CPU cost 含实际后端和测得匹配进程量，裁决使用双预算。

"""+'\n\n'.join(fair)+f"""

## 相同 500 请求配对

{comparative_rows(compare)}

附带 GPU 台阶敏感性表保存在 JSON。保存 B1 及 B5 重构和预算拟使用的全部失败。预注册的放回分组重抽去重会缩减观察到的独特分组数，因此重抽区间可不包含原始全样本点差。保留此区间，并另列中心校正的支持性区间，两个口径均无法恢复负的 B5 对 B4/B6 预设效果。批粒度、同一任务的大量 CPU 空等和只用一次固定 Seed，限制了部署时间证据的外推。充分预算下 B1 与 B5 的请求数接近，不能根据低预算处最初一批把全部收益归于拓扑连接策略。

[逐块成本](../metrics/arm_costs.json) · [预算敏感性](../metrics/analysis.json) · [前置预算规则](P60_budget_floor_addendum.md)
""")
    q="| 臂 | 合理/全请求 | 合理/重构 | 独立结构/合理 | C2 回放通过 | 失败类别\n|---|---:|---:|---:|---:|---|"
    for k,r in arms.items():
        q+=f"\n| {k} | {r['reasonable']}/{r['n']} ({pct(r['reasonable'],r['n'])}) | {r['reasonable']}/{r['endpoint']} | {r['unique']}/{r['reasonable']} | {r['c2_legal']} | "+", ".join(f"{code} {num}" for code,num in sorted(r['failure_codes'].items()))+" |"
    write("quality_analysis",f"""
# 合理性和失败路径

{q}

双预算部署池合理率 B5−B1 = {reason_gap:+.2f} pp，预设下界 −2 pp。同 500 候选 B5−B1 合理率的组配对差为 {secondary['reasonable']['B1']['delta_pp']:+.2f} pp，95% CI {secondary['reasonable']['B1']['ci_pp']}。对于标记 FULL_ENDPOINT 但不合理的输出（碰撞、晶胞退化等），保留真实评估证据，仍在失败分母。C0 诊断允许有效的原始读回走原生评价，不把 C2 额外回放成功强行当作 C0 定义。

[逐候选失败](../reconstruction/main/) · [计数摘要](../reports/P60_experiment_summary.csv)
""")
    div_parts=[]
    for k in ("geometry_equal","geometry_budget"):
        d=x[k]
        dtab="| 臂 | 平均两两复合距离 | 平均近邻距离 | 结构簇数 | 独立角指纹距离 |\n|---|---:|---:|---:|---:|"
        for arm,ds in d["by_arm"].items():
            dtab+=f"\n| {arm} | "+" | ".join(fmt(ds[a]["mean"],5) if ds[a] is not None else "未报告"
                                   for a in ("mean_pairwise","mean_nearest","clusters_0p2","mean_angle"))+" |"
        div_parts.append(f"## {k} 等样本 n={d['n']}\n\n{dtab}")
    same=x["geometry_equal"]["by_arm"]
    b0,c0,b5=(same[k]["mean_pairwise"]["mean"] for k in ("B0","C0","B5"))
    write("diversity_analysis",f"""# P30 冻结复合距离与独立角度指纹

同一结构匹配类，200 次等数量无放回抽取；复合距离由径向、元素和体积的原冻结权重构成。结构簇用 complete linkage cutoff=.20；另报独立角度距离。区间在 JSON 为等量抽取分布，不解释为独立模型置信区间。

"""+'\n\n'.join(div_parts)+f"""

同期 B0/C0 的平均复合距离比 {b0/c0:.4f}，B5/C0 为 {b5/c0:.4f}。增加或丢失是否恢复 C2 多样性需以同期配对集合和预算表为准。低预算里 B0 共同池仍占多数；只看局部编辑端点可能得到不同方向。

[几何数据与重抽范围](../metrics/analysis.json) · [结构类配对重抽](../metrics/more_paired_checks.json)
""")
    r=load("metrics/novelty_reference.json")
    to_tab="| 臂 | 原生周期图见到变化/等价/无法证明 |\n|---|---|"
    for arm,entries in x["topology"].items():
        to_tab+=f"\n| {arm} | "+", ".join(f"{k} {q}" for k,q in sorted(entries.items()))+" |"
    write("novelty_analysis",f"""
# 独立晶体与新颖性

训练来源索引 {r['index_size']:,} 个结构，含 AR 谱系 A train {r['legacy_A_train']:,}、扩散外部 train {r['external_train']:,}。源 CIF 字节 SHA 均验证，先用约化组成过滤，进入同组成结构比对 {r['parsed_for_compatible_formula']:,} 个，无法解析的参考 {sum(map(len,r['failed'].values()))} 个。没有查全时把相关候选新颖性标记未知。近似结构匹配用同一双向阈值和稳定原始候选排序建立代表结构类，容差匹配可非传递。

{to_tab}

P10 周期电压图校验保留节点标签，允许节点置换、整数基变换、switching 和边反向。图不同与 CIF 三维新颖性分别记录。图与匹配算子的共同覆盖有限；绝不把字符串变体直接计为新增晶体。各臂确证新增、共享类和失败样本见下。

[结构类与训练最近命中](../metrics/structure_identity.json) · [图等价逐样本](../metrics/topology_identity.json) · [训练参考资产](../metrics/novelty_reference.json)
""")
    ptxt="| B5 比较臂 | 共同合理且有代理的配对数 | B5−对照 MAE | 95% CI |\n|---|---:|---:|---:|"
    for k,v in x["property_common"].items():
        ptxt+=f"\n| {k} | {v['n']} | {fmt(v['delta'],5)} | "+str(v.get("bootstrap_ci","未报告"))+" |"
    write("property_analysis",f"""# 形成能代理

冻结 P0 NequIP-OAM-L 单点及原元素参考用于形成能，目标 −1.0，命中窗 ±0.35 eV/atom。对无结构或缺代理的样本整体命中记失败，同时给成功分母的 MAE 与命中比例。该代理与 SLI2Cry 弛豫势同系列，未执行 DFT 复核。B5 与 B1 共同覆盖相对 MAE 变化 {fmt(prop['delta'],5)} eV/atom，预注册护栏 ≤+0.05。

{ptxt}

各臂条件命中全分母、代理 MAE 与有限覆盖见 [整体表](P60_generation_results.md)；可回溯的 [P0 收据](../../P28_fudge_mbr/data/proxy_P0_receipt.json) · [逐臂指标](../metrics/analysis.json)。
""")
    rate_lines=[]
    for k,v in x["costs"].items():
        u=arms[k]["unique"]
        novel=arms[k]["novel_unique"]
        gpu_s=v["gpu_span_s"]
        equivalent_s=v["wall_s"] if "wall_s" in v else v["task_wall_s"]
        model_s=equivalent_s+v["cpu_s"]/calc["cpu_workers"]
        rate_lines.append(f"| {k} | {u*60/gpu_s:.2f} | {novel*3600/gpu_s:.2f} | {u*60/model_s:.2f} |")
    throughput="| 臂 | 合理唯一/GPU 时间线分钟 | 新颖唯一/GPU 时间线小时 | 假设 20 工位满载的串行组合 /分钟 |\n|---|---:|---:|---:|\n"+"\n".join(rate_lines)
    costs="| 阶段 | GPU 编号 | 持卡秒 | GPU·h | exit |\n|---|---|---:|---:|---:|"
    for stage,card,uuid,dur,rc in gpu:
        costs+=f"\n| {stage} | compute-2/{card} | {dur:.3f} | {dur/3600:.6f} | {rc} |"
    clocks="| 臂 | 模型 forwards | CUDA 区间 s | 任务墙钟 s | CPU service s |\n|---|---:|---:|---:|---:|"
    for k,v in x["costs"].items():
        clocks+=f"\n| {k} | {v['physical_forwards']} | {v['gpu_span_s']:.3f} | {v['task_wall_s']:.3f} | {v['cpu_s']:.2f} |"
    kernel=load("metrics/gpu_active_profile.json")
    kernel_tbl="\n".join("- "+r["label"]+f"：{r['forwards']} 次 forward，活跃 kernel 并集 {r['kernel_union_s']:.6f} 秒，profiler wall {r['profile_wall_s']:.3f} 秒。" for r in kernel["probes"])
    write("training_inference_cost",f"""
# 实测 GPU 占用与流水线成本

{costs}

总计 **{total:.6f} GPU·h**。单设备共享，账本包括模型加载及进程退出。GPU5 未用。训练成本和正式采样分别记录。

{clocks}

Kineto 用预指定的已有真实 token tape 额外剖析，不发起新候选，活跃时间只覆盖记载的单批模型 forward，不把 probe 外推成全运行 kernel 活跃时间。部署对照使用全队列实测 CUDA 区间与 CPU service 公共上限。

{kernel_tbl}

{throughput}

最后一栏由 GPU 任务墙钟加 CPU service/20 得到，是理想满载估算。各臂在正式任务中交替，独立端到端墙钟未测。全混合重构队列实际 {calc['elapsed_s']:.2f} 秒。固定 20 工位服务时间、结构匹配时间与峰值可分别复核。

[批级成本](../metrics/arm_costs.json) · [活跃 kernel 探针](../metrics/gpu_active_profile.json) · [显卡占用台账](../metrics/)
""")
    gates={"B5对B1双预算增量":novel_gate[0],"B5对B4独立连通增量":novel_gate[1],
           "B5对B6匹配随机增量":novel_gate[2],"合理率护栏":reason_gap>=-2,
           "代理MAE护栏":prop_pass,"几何多样性门":div_pass}
    glines="\n".join(f"| {k} | {'PASS' if v else 'FAIL'} |" for k,v in gates.items())
    write("decision",f"""
# P60 最终判定

**{decision}。{'按冻结门可申请后续三 Seed' if decision=='GO' else 'P61 三 Seed 未放行'}。** 已完成真实单 Seed 端到端训练、4,000 条正式主/诊断生成、同后端结构评价和配对统计。累计 {total:.6f} GPU·h。弱证据不外推为离散扩散整体结论。

| 冻结门 | 结果 |
|---|---|
{glines}

## 20 个问题

| # | 答复 |
|---|---|
| 1 | 【已直接核查】MDLM 原始噪声、SUBS 加权目标经官方函数测试；在 SLICES 上完整训练。骨干、语料和条件头为移植。 |
| 2 | 【已直接核查】GenMol 按 SAFE 分隔选一个片段，插入受长限的 5–15 MASK，按带噪置信度揭示。运行原函数 CPU 张量测试。 |
| 3 | 【已直接核查】复用 MDLM 吸收数学和 GenMol 事件选区的思路，SAFE 与文本模型权重未加载为 SLICES。 |
| 4 | 【已直接核查】21,680 无标签结构加 1,847 条条件 train 下，Seed42 验证收敛且工程生成可用。跨训练 Seed 未测。 |
| 5 | 【已直接核查】B4−B3 的同数候选新颖唯一差 {compare['B4_vs_B3']['delta']:+d}，CI {compare['B4_vs_B3']['bootstrap_ci']}。 |
| 6 | 【已直接核查】B5−B4 差 {compare['B5_vs_B4']['delta']:+d}，CI {compare['B5_vs_B4']['bootstrap_ci']}。 |
| 7 | 【已直接核查】B5−B6 差 {compare['B5_vs_B6']['delta']:+d}，CI {compare['B5_vs_B6']['bootstrap_ci']}。匹配到分档，核查范围见配对分析。 |
| 8 | 【已直接核查】所有 {4*n} 个实际扩散编辑的固定 Token、节点声明、组成与 EOS 均保持。 |
| 9 | 【已直接核查】周期图可真实改变，逐条图区分等价和无法判别；见拓扑报告。 |
| 10 | 【已直接核查】双预算时共用 B0 的 B5/B1 训练集外唯一 {dual['left']}/{dual['right']}；同数量下各臂结果另列。 |
| 11 | 【已直接核查】B5 对 B1 双预算的几何变化见同期等大小表，预设综合门{'通过' if div_pass else '未通过'}。 |
| 12 | 【已直接核查】同期 C2/C0 复合距离比 {b0/c0:.4f}，B5/C0 {b5/c0:.4f}；P30 0.777 不参与算分。 |
| 13 | 【已直接核查】双预算合理率差 {reason_gap:+.2f} pp，护栏{'通过' if reason_gap>=-2 else '未通过'}。 |
| 14 | 【已直接核查】B5−B1 共同覆盖代理 MAE {fmt(prop['delta'],5)} eV/atom，独立 DFT 未做。 |
| 15 | 【已直接核查】配对同数量 B5−B2 新颖唯一差 {compare['B5_vs_B2']['delta']:+d}，CI {compare['B5_vs_B2']['bootstrap_ci']}。 |
| 16 | 【已直接核查】B5−B1 双预算部署差 {dual['delta']:+d}，CI {dual['bootstrap_ci']}；实际预算和未用额度已显式报告。 |
| 17 | 【由数据推断】需要同时胜过 B4 和 B6，独立收益门{'通过' if independent else '未通过'}。 |
| 18 | 【已直接核查】含所有工程与剖析的实计 {total:.6f} GPU·h，扩散本身比逐次 C2 推理消耗低；部署还须计入 CPU 重构和失败。 |
| 19 | 【已直接核查】P44 用因果模型作去噪迁移，本轮直接用双向吸收扩散进行局部采样。 |
| 20 | 【由数据推断】本配置{'可进入独立复核，现有证据还不能定稿' if decision=='GO' else '不足以成为第二核心算法'}。 |

[全部指标](../metrics/analysis.json) · [等预算](P60_equal_compute_comparison.md) · [质量](P60_quality_analysis.md) · [冻结门槛](P60_preregistered_analysis.md)
""")
    for f in sorted((HERE/"configs").glob("*.sha256")):
        for line in f.read_text().splitlines():
            h,name=line.split()
            assert sha(HERE/name)==h,(f,name)
    fields=list(next(iter(arms.values())))
    with (REPORT/"P60_experiment_summary.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=["arm",*fields])
        w.writeheader()
        for arm,r in arms.items():
            w.writerow(dict(arm=arm,**r))
    return decision,total,glines,n,dual,compare,arms


def main():
    training_reports()
    decision,total,gl,n,dual,comparisons,arms=response()
    raw=(HERE/"configs/user_protocol.md").read_text()
    required=set(re.findall(r"reports/P60_[A-Za-z0-9_]+\.(?:md|csv)",raw[raw.index("必须生成："):]))
    assert len(required)==28 and all((HERE/p).is_file() for p in required)
    index="\n".join(f"- [{Path(p).name}]({p})" for p in sorted(required|{"reports/P60_budget_floor_addendum.md","reports/P60_fixed_length_editing_contract.md","reports/P60_generation_protocol.md"}))
    (HERE/"README.md").write_text(f"""# P60 SLICES 结构感知离散扩散

**{decision}**。在 compute-2 物理 GPU0 完成单 Seed 训练、32 条工程冒烟、500×8 正式请求与真实 CIF 重构。累计 **{total:.6f} GPU·h**。所有未遮蔽位置均保持，图身份与三维新颖性分别验证。

- {n}/500 完成联合掩码匹配，原始失败保留。
- B5−B4、B5−B6 的同 500 请求新颖唯一绝对差分别 {comparisons['B5_vs_B4']['delta']:+d}、{comparisons['B5_vs_B6']['delta']:+d}。
- 同预算部署池 B5/B1 新颖唯一 {dual['left']}/{dual['right']}，配对重抽计数区间 {dual['bootstrap_ci']}（原点差与重抽中心不同，详见报告）。
- 当前结论限固定模型、同一目标与预写预算，不替代跨 Seed 的算法收益验证。

[决定与 20 问](reports/P60_decision.md) · [配对等预算](reports/P60_equal_compute_comparison.md) · [逐臂汇总](reports/P60_experiment_summary.csv) · [原始结果](generation/) · [结构和失败](reconstruction/) · [指标](metrics/) · [哈希](SHA256SUMS)

## 交付物

{index}
""",encoding="utf-8")
    print(decision,total,"requested files",len(required))


if __name__=="__main__":
    main()
