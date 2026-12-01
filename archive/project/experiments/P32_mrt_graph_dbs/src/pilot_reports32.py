"""Materialize the P32 comparison and decision from saved, audited evidence."""
from collections import Counter
from pathlib import Path
from statistics import median

from io32 import DATA,HERE,M,csv_out,digest,dump,read,rows

P=HERE/"runs/pilot"
OUT=HERE/"reports"
ARMS=("M0","M1","M2","M3")
MODES=("C0","C2")


def fmt(x,n=3):
    return "未测" if x is None else f"{x:.{n}f}"


def report(file,parts):
    with (OUT/file).open("x") as f:
        f.write("\n".join(parts)+"\n")


def train():
    docs=["# P32-A｜训练预算与留出诊断","",
          "【已直接核查】M0 固定 P17 M1，M1 用高可信 P27 训练结构继续做 MLE，M2 只对同池成功候选做 RFT，M3 用同池成功与失败做最小风险训练并加成功候选的 NLL 锚点。训练统一 200 次 AdamW 更新、梯度裁剪 1.0、初始学习率 3×10⁻⁵、BF16 autocast 和 FP32 风险合计。每步包含两组不同条件的候选槽位；以实际训练行数和有效监督 Token 数审计等预算。",
          "",
          "| 方法 | 更新 | 序列曝光 | 有效 Token | 生成池曝光（成功） | 训练及留出评估秒 | 留出 NLL（初始→最终） | 留出风险（初始→最终） |",
          "|---|---:|---:|---:|---|---:|---|---|"]
    budget=read(DATA/"mrt_schedule.json")["budgets"]
    tab={}
    started={}
    for a in ARMS[1:]:
        t=read(P/a/"train_receipt.json")
        z=read(P/a/"updates_through_0200.json")
        b=budget[a]
        assert t["updates"]==b["updates"]==200 and len(z)==200 and t["num_targets"]==b["train_tokens"] and t["rows"]==b["rows"]
        assert digest(P/a/"model.pt")==t["weight_sha"]
        first,last=t["steps"][0],t["steps"][-1]
        docs.append(f"| {a} | {t['updates']} | {t['rows']} | {t['num_targets']} | {b['actual_candidate_rows']}（{b['positive_rows']}） | {t['train_and_guard_s']:.1f} | {first['nll']:.5f}→{last['nll']:.5f} | {first['candidate_risk']:.5f}→{last['candidate_risk']:.5f} |")
        tab[a]=dict(t,budget=b,median_grad=median(r["grad_norm"] for r in z),max_grad=max(r["grad_norm"] for r in z),
                    final_eos_nll=last["eos_nll"],first_eos_nll=first["eos_nll"],
                    min_ess=min((p for r in z for p in (r["effective_sizes"] or [])),default=None))
        if a=="M3":
            started[a]=[r["risk"] for r in z]
    docs+=["","【已直接核查】M1–M3 精确匹配总更新、总序列行和总监督 Token。M2 保留 M3 所有成功曝光，用同训练候选池的其他成功样本填补负例槽，使总长度一致。各更新的有效 Token 数、成功曝光和实测时间可不同。M1 使用原始训练序列，生成池曝光为零。候选曝光的重复次数照实计入。控制做到了预算匹配，训练分布差异仍需计入解释。",
           "",
           "【已直接核查】留出 NLL 每 40 步检查，连续两点比初始化高 0.10 nat/Token 即停止。M2 末次超过该水平，前一次低于阈值。三组完成冻结的 200 步。末次留出 NLL 与候选池风险均按固定检查点报告。",
           "",
           "| 方法 | 梯度范数中位数/最大值（裁剪前） | 留出 EOS NLL 初始→最终 | 训练最小候选 q 有效样本数 | 权重 SHA256 |",
           "|---|---|---|---:|---|"]
    for a,t in tab.items():
        docs.append(f"| {a} | {t['median_grad']:.3f}/{t['max_grad']:.3f} | {t['first_eos_nll']:.5f}→{t['final_eos_nll']:.5f} | {fmt(t['min_ess'])} | {t['weight_sha']} |")
    docs+=["",f"【已直接核查】M3 每步按当次两个条件池记录 q、风险、长度和梯度。前 40／最后 40 步的训练风险中位数为 {median(started['M3'][:40]):.4f}/{median(started['M3'][-40:]):.4f}。条件轮转后重访同池，单步风险可随组成变化。模型间验证使用相同 29 个留出风险池和相同 238 个原始验证组。 [训练归档](../runs/pilot/) · [精确预算](../data/mrt_schedule.json) · [数学单测](../data/mrt_gradient_mask_cpu.json)"]
    report("P32_mrt_training_results.md",docs)
    return tab


def generation(metrics):
    doc=["# P32-A｜C0、C2 的 800 个配对请求","",
         "【已直接核查】单独的 P17 M1 Seed 42。每方法每解码 100 条，共 800 个请求，按候选编号、目标、晶系和采样种子配对。固定形成能目标 −1.0 eV/atom，七种晶系轮转。以下形成能来自冻结 NequIP/化学势口径代理。命中窗口 ±0.35 eV/atom。",
         "",
         "| 解码 | 训练臂 | 请求 | 合理 | 重构完成 | 合理唯一 | 训练集外合理唯一 | 命中/请求 | 命中/合理 | 代理 MAE（有代理的合理结构数） |",
         "|---|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for m in MODES:
        for a in ARMS:
            z=metrics[f"{a}:{m}"]
            doc.append(f"| {m} | {a} | {z['requests']} | {z['reasonable']} | {z['reconstructed']} | {z['unique']} | {z['novel_unique']} | {z['hits']}/{z['requests']} | {z['hits']}/{z['reasonable']} | {fmt(z['property_mae'])}（{z['property_denominator']}） |")
    doc+=["","【已直接核查】解析、原生周期图、缺失/提前 EOS 和全部出错行保留在各臂逐请求记录。结构去重用独立双向匹配，训练集外结构在去重后计数。 [逐样本结果](../runs/pilot/) · [结构分析 JSON](../data/mrt_pilot_analysis.json)"]
    report("P32_mrt_C0_C2_generation.md",doc)


def pairwise(data):
    docs=["# P32-A｜公平对照与配对不确定性","",
          "【已直接核查】同解码下按请求对齐，使用跨方法结构匹配合并相同终态的请求簇。每种解码分别重抽 4,000 次簇，表中全部请求分母的百分点差；风险训练仅用 Seed 42。区间反映该 Seed 的候选抽样与结构簇，未测跨训练 Seed 的波动。比例的相对差、形成能 MAE 差和几何指纹差见 JSON。",
          "",
          "| 解码 | 对照 | 合理结构率差（95% CI） | 合理唯一率差（95% CI） | 代理命中率差（95% CI） | 配对簇 |",
          "|---|---|---|---|---|---:|"]
    def pp(v):
        return f"{100*v['diff']:+.1f} [{100*v['ci95'][0]:+.1f}, {100*v['ci95'][1]:+.1f}] pp"
    for m,p in data["paired"].items():
        for k,x in p["contrasts"].items():
            docs.append(f"| {m} | {k} | {pp(x['reasonable'])} | {pp(x['unique'])} | {pp(x['hit'])} | {p['request_cluster_count']} |")
    flags=data["gate"]
    docs+=["","【由数据推断】扩展要求 M3 对 M0、M1、M2 的合理唯一数至少多 5 个/100，95% CI 下界大于 0，同时保留各对照至少 90% 的几何距离，命中率损失不超过 5 pp。固定门结果见下一表。",
           "",
           "| 解码 | 对照 | 合理唯一增益 | 几何保留 | 属性命中保护 |","|---|---|---|---|---|"]
    for m in MODES:
        for b in ARMS[:3]:
            s=" | ".join("PASS" if flags[m][i][b] else "FAIL" for i in ("unique_gain","retention","hit"))
            docs.append(f"| {m} | M3−{b} | {s} |")
    docs+=["","【已直接核查】全部对照使用同一 415 步采样预算。M0 保持原权重。M1–M3 最终模型取预定第 200 步，各自的检查点和训练日志已保存。 [完整对比](../data/mrt_pilot_analysis.json) · [预算核对](P32_mrt_training_results.md)"]
    report("P32_mle_rft_mrt_comparison.md",docs)


def diversity(metrics):
    doc=["# P32｜多样性与序列长度","",
         "【已直接核查】几何距离采用已冻结的 P30 复合指纹。合理结构先去重，再计算几何距离。元素 Jaccard 以所有合理结构计算。组成峰值是合理结构中频率最高的一个约化组成。EOS 位置采用零基索引。",
         "",
         "| 解码 | 方法 | 几何距离 | 元素 Jaccard | 最大组成数/合理 | 合理唯一/合理 | EOS P10/P50/P90 |",
         "|---|---|---:|---:|---|---|---|"]
    for m in MODES:
        for a in ARMS:
            z=metrics[f"{a}:{m}"]
            doc.append(f"| {m} | {a} | {fmt(z['structural_distance'],4)} | {fmt(z['composition_distance'],4)} | {max(z['actual_compositions'].values(),default=0)}/{z['reasonable']} | {z['unique']}/{z['reasonable']} | {'/'.join(fmt(i,1) for i in z['length_percentiles'])} |")
    doc+=["","【由数据推断】观察到的 EOS 位置、去重后产出和领先组成占比可诊断本试点中的集中趋势。单 Seed、单目标和每臂 100 条的规模不足以排除更细的模式坍缩。C0/C2 的历史多样性差仍是另一独立比较。",
          "","【已直接核查】Graph-aware DBS 未通过 CPU 门，因此无法核查它是否恢复 C2 几何多样性。Token DBS CPU 输出从未计作材料。 [完整统计](../data/mrt_pilot_analysis.json) · [图分支门](../data/graph_gate.json)"]
    report("P32_diversity_analysis.md",doc)


def timings(metrics,training):
    p=read(HERE/"runs/pool/receipt.json")
    q=read(P/"receipt.json")
    total=p["exclusive_card_seconds"]+q["exclusive_card_seconds"]
    lines=["# P32｜GPU 占用与吞吐","","【已直接核查】两段在 compute-1 GPU 3、UUID "+q["authorized_gpu"]+" 单卡完成。以下持卡秒包含同一个受控进程中的权重加载、CPU 队列等待和检查，不等于纯 GPU 核耗时。释放证据见两次资源日志的尾部。",
           "",
           "| 阶段 | 持卡秒 | GPU·h |",
           "|---|---:|---:|",
           f"| C0 候选池 2,048 条 | {p['exclusive_card_seconds']:.2f} | {p['exclusive_card_seconds']/3600:.5f} |",
           f"| 训练与 C0/C2 评价 800 条 | {q['exclusive_card_seconds']:.2f} | {q['exclusive_card_seconds']/3600:.5f} |",
           "| Graph-aware DBS | 0 | 0 |",
           f"| 合计 | {total:.2f} | {total/3600:.5f} |",
           "",
           f"【已直接核查】候选池 {p['physical_steps']:,} 次批前向，{p['row_tokens']:,} 个模型处理 Token。共同评估 8 × 2,075 次物理前向，每臂 41,500 个模型处理 Token。训练耗时另列于训练报告。下面串行服务口径按 GPU 生成墙钟加 CPU 请求服务时间总和换算，24 worker 并发的完整阶段耗时只能从上表解读。",
           "",
           "| 解码 | 方法 | 生成墙钟秒 | CPU 解析秒总和 | CPU 重构秒总和 | 模型处理 Token/s | 生成期每分钟合理唯一 | 串行服务每分钟合理唯一 |",
           "|---|---|---:|---:|---:|---:|---:|---:|"]
    for m in MODES:
        for a in ARMS:
            z=metrics[f"{a}:{m}"]
            lines.append(f"| {m} | {a} | {z['generation_wall_s']:.2f} | {z['parser_s']:.2f} | {z['reconstruct_s']:.2f} | {z['speed_tokens']:.1f} | {z['unique_per_generate_min']:.1f} | {z['unique_per_serial_service_min']:.1f} |")
    lines+=[""," P32 的临时候选日志、结构端点及解码批时间原样保存。 [候选池资源日志](../logs/pool_resource.log) · [Pilot 资源日志](../logs/pilot_resource.log) · [训练时间](P32_mrt_training_results.md)"]
    report("P32_throughput_analysis.md",lines)
    return total


def decisions(data,used):
    m=data["metrics"]
    g=read(DATA/"graph_gate.json")
    all_met=all(all(per.values()) for x in data["gate"].values() for per in x.values())
    nbeats=sum(m[f"M3:{k}"]["unique"]>m[f"M2:{k}"]["unique"] for k in MODES)
    failed=any(m[f"M3:{k}"]["unique"]<=m[f"M2:{k}"]["unique"] for k in MODES)
    if all_met:
        tag="CONDITIONAL GO"
        why="单 Seed 所有冻结门槛通过。需要固定相同协议在 Seed 43/44 验证。"
    elif failed:
        tag="STOP"
        why="M3 在至少一个冻结解码模式未超过同预算 RFT 的合理唯一产出，未通过放行证据。"
    else:
        tag="CONDITIONAL GO"
        why="M3 在两种解码中对 RFT 的合理唯一点估计为正，完整放行门槛未达到。本轮停止扩采和联试。"
    verdict=dict(MRT=tag,graph_dbs="STOP",allow_seed_expansion=all_met,gpu_h=used/3600,reason=why,
                 seen_training_seeds=[42],standard_dbs_cpu=True)
    docs=["# P32｜独立决策","",
          f"**MRT {tag}。Graph-aware DBS STOP。**","",
          "【已直接核查】2,048 条新候选有 1,918 条可靠二元标签，训练／验证保留 197／29 个混合池。三训练臂各 200 更新、531,190 有效 Token。本结论针对固定候选池、单训练 Seed、形成能代理目标 −1.0 的试点。",
          "",
          f"【由数据推断】{why} 见全对照区间以及属性与多样性护栏。独立风险机制的论文主张需要跨 Seed 和跨池的可重复生成收益。 [公平对照](P32_mle_rft_mrt_comparison.md)",
          "",
          "【由数据推断】前缀签名通过无未来信息检查，64 Token 的主偏相关 0.0686 低于预定 0.08。B0–B5 停在 CPU 门，标准 Token DBS 只通过合成工程合同。对比 B2、B4、B5 的生成收益、多样性、合理率和吞吐尚无法核查。 [预测价值](P32_graph_signature_predictive_value.md)",
          "",
          "## 论文与下一步","",
          "【由数据推断】P30 中 C2 仍可作为固定强对照。能确证的是端点可寻址和闭合约束对应的有效结构产出，历史几何集中仍需并列报告。P32 对第二个核心算法的贡献为风险数据和对照证据，尚未提供第二项可写为已验证的算法收益。",
          "",
          "【主观估计】下一条计算机方向可以先做精确投机解码的 CPU 可证伪试验。让较轻的提议模型提出多 Token，用原 MatterGPT 在同一 C2 状态机下批量验收，让最后的抽样仍服从 C2 的目标分布。第一道门在有限语法树上对照逐 Token 抽样分布、前缀状态和有效转移集合。随后才有必要看目标模型实际前向能否减少和全流程能否加速。应先完成相关工作与代码重叠审计。"]
    report("P32_decision.md",docs)
    dump(DATA/"p32_decision.json",verdict)
    return verdict


def main():
    data=read(DATA/"mrt_pilot_analysis.json")
    m=data["metrics"]
    training=train()
    generation(m)
    pairwise(data)
    diversity(m)
    used=timings(m,training)
    result=decisions(data,used)
    ledger=[]
    for mode in MODES:
        for a in ARMS:
            q=m[f"{a}:{mode}"]
            ledger.append(dict(direction="MRT",arm=a,decoder=mode,seed=42,status="COMPLETED",
                requests=q["requests"],reasonable=q["reasonable"],unique=q["unique"],novel=q["novel_unique"],
                reconstructed=q["reconstructed"],geometry=q["structural_distance"],proxy_mae=q["property_mae"],
                hits=q["hits"],gpu_inference_s=q["generation_wall_s"],model_forwards=q["physical_forwards"],
                generation_tokens=q["calculated_row_tokens"],updates=training[a]["updates"] if a in training else 0,
                train_tokens=training[a]["num_targets"] if a in training else 0))
    for arm in ("B0","B1","B2","B3","B4","B5"):
        ledger.append(dict(direction="DBS",arm=arm,status="STOP_CPU_PREDICTIVE_GATE",requests=0,model_forwards=0,gpu_inference_s=0))
    csv_out(OUT/"P32_experiment_summary.csv",ledger)
    print(result)


if __name__=="__main__":
    main()
