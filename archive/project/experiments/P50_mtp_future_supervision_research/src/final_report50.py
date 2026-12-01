"""Render the cross-method findings from the three closed stages."""
from study50 import DATA, HERE, RUNS, data


METHODS = ("TOP", "MuToR", "LightMTP")
DECODES = ("C0", "C2")


def report():
    results = {method: data(DATA / f"{method}_generation_results.json") for method in METHODS}
    findings = {method: data(DATA / f"{method}_decision.json") for method in METHODS}
    ablations = data(DATA / "LightMTP_mechanism_ablations.json")
    scores = data(DATA / "ranking.json")
    verified = data(DATA / "verification.json")
    receipt = {arm: data(RUNS / arm / "receipt.json") for arm in ("T4", "R4", "R5", "L4", "L5")}
    experiment_arms = (("TOP", "T4"), ("MuToR", "R5"), ("LightMTP", "L4"))
    authorized = [(method, arm) for method, original in experiment_arms for arm in (original, f"{original}_clock")
                  if findings[method].get(arm, {}).get("verdict") in ("GO", "CONDITIONAL GO")]
    verdict = "STOP" if not authorized else "PILOT ADMISSION"
    title = [
        f"# P50 最终判定 {verdict}", "",
        f"完成 {verified['unique_requests']:,} 条正式请求，覆盖 {verified['distinct_arm_decode_cells']} 个权重×解码单元。"
        f"共用 Seed 42、500 条成对请求/单元、50 个请求组。实际持卡 {verified['campaign_held_s']/3600:.6f} GPU·h"
        "（含失败冒烟），只使用 compute-2 物理 GPU 0。", "",
        "三种方法均完成 CPU 合同、同曝光及可用的同活跃训练时间快照、C0/C2 生成、CPU 重构和统计。"
        "训练 Seed 只有一个。所有区间属于该 Checkpoint 下的请求级变异。形成能为冻结结构代理。", "",
        "## 生成与主任务", "",
        "|臂|C0 合理唯一/500|相对 K=2 pp [95% CI]|C2 合理唯一/500|相对 K=2 pp [95% CI]|H1 NLL|判定|",
        "|---|---:|---|---:|---|---:|---|",
    ]
    common = {r["decode"]: r for r in results["TOP"]["cells"] if r["arm"] == "M2"}
    title.append(f'|Parallel K=2|{common["C0"]["unique"]}|—|{common["C2"]["unique"]}|—|'
                 f'{results["TOP"]["structural"]["M2"]["all"]["nll"]:.3f}|对照|')
    for method in METHODS:
        result = results[method]
        cells = {(x["arm"], x["decode"]): x for x in result["cells"]}
        for arm, verdict_row in findings[method].items():
            fields = []
            for dec in DECODES:
                fields += [str(cells[arm, dec]["unique"]), interval(result["effects"][f"{arm}-M2:{dec}"]["unique"])]
            title.append("|" + "|".join([arm, *fields, f'{result["structural"][arm]["all"]["nll"]:.3f}',
                                           verdict_row["verdict"]]) + "|")
    title += ["", "## 对照合同与回答", "", "### TOP（问题 1–6）", "",
        "- 真实目标按作者训练 kernel 从左移标签计算词表内首次出现距离，窗口 4096，别的词得 −∞。"
        "FP16 目标经 FP32 softmax，和模型独立排序头的 log-softmax 进入 ListNet top-one 交叉熵。"
        "只移植数学和投影，独立结构的 padding 与首 EOS 需要 MatterGPT 适配。",
        f'- 验证排序损失 {receipt["T4"]["validation"]["0"]["aux_loss"]:.3f} → '
        f'{receipt["T4"]["validation"]["2000"]["aux_loss"]:.3f}，目标顺位关联 '
        f'{receipt["T4"]["validation"]["0"]["target_proximity_rank_corr"]:.3f} → '
        f'{receipt["T4"]["validation"]["2000"]["target_proximity_rank_corr"]:.3f}。'
        "真正首现位置的学习信号受到 FP16 并列影响，语料上 94.06% 的真实位置 TOP 首分并列。",
        "- 第一端点 U 的 H1 top-1 相对标准 K=2 提高 0.70 pp，"
        "多角色同时区间 [0.09, 1.30]。同曝光远引用区间含零，等时点远引用提高 1.17 pp，"
        "同时区间 [0.16, 2.25]。C0 只较 K=2 提高 2.80 pp，较 W3 提高 0.40 pp；"
        "C2 和训练集外唯一率退化，主任务 NLL 护栏失效。已据此停止，加结构目标的 T5 未放行。",
        "", "### MuToR（问题 7–12）", "",
        "- 普通 token 只看原生因果前缀；register 看其关联前缀和自己，每层都禁止普通 token 读取 register，"
        "禁止 register 彼此交换。严格加载基座，新增 512 个训练参数。实际推理直接用该权重的原生 H1。"
        "CPU 真实权重经过扰动后普通槽逐位隔离，跨不同计算内核的 GPU BF16 logits 有有限数值变化。"
        "部署没有 register 额外计算。",
        "- R4 固定两步是本项目消融，R5 按作者范围均匀抽 1–4。"
        "R5 的 d=2 辅助 NLL 为 1.911，标准 K=2 为 1.972，top-1 则分别为 0.604 和 0.620。"
        "同曝光 R5 的 C0 正向和 C2 退化同时存在。R5 等时的 C2 为 459/500，对照为 458/500，"
        "训练集外唯一数提升至 432/500，然而两解码的形成能代理和对 W3 的收益未过门。"
        "等曝光活跃训练 R4/R5 为 303.38/301.70 秒，相对标准 126.47 秒约 2.4 倍，"
        "单种子证据不足以支撑这笔训练代价。",
        "", "### LightMTP（问题 13–18）", "",
        "- 论文公式从最终层以两层 GELU 预测中间层未来表示。目标停止梯度，按跨度分别进行单位归一化、"
        "屏蔽无效标签、计算余弦损失并把 4 个跨度的均值相加。未核实官方训练代码或权重。"
        "本轮实现 C 版和同参数同位置对照。S 版限于 CPU 数学对照。",
    ]
    l4 = receipt["L4"]["validation"]
    title += [
        f'- 目标有效秩 {l4["0"]["target_effective_rank"]:.2f} → {l4["2000"]["target_effective_rank"]:.2f}，'
        f'均方向范数 {l4["0"]["mean_direction_norm"]:.4f} → {l4["2000"]["mean_direction_norm"]:.4f}。'
        f'辅助余弦和 {l4["0"]["aux_loss"]:.3f} → {l4["2000"]["aux_loss"]:.3f}。'
        f'H1 NLL {l4["2000"]["h1_nll"]:.3f}，标准 K=2 为 {results["TOP"]["structural"]["M2"]["all"]["nll"]:.3f}。'
        "潜在坍塌规则与主任务规则分别报告。初始与收尾均按相同 238 个验证组计算。",
        "- 同参数量对照用于区分未来索引和增加 MLP/辅助监督。下表中的差值以 L4 为实验臂。",
        "", "|解码与时钟|L4 相对 L5 合理唯一 pp [95% CI]|训练外唯一 pp [95% CI]|", "|---|---|---|",
    ]
    for key, row in ablations.items():
        title.append(f'|{key}|{interval(row["unique"])}|{interval(row["novel"])}|')
    primary = [r for r in scores if r["arm"] in ("T4", "R5", "L4")]
    best_clock = next(r for r in scores if r["full_or_clock"] == "clock" and r["arm"] != "L5_clock")
    ordered = ", ".join("{} {:.1f}".format(row["arm"], row["total"]) for row in primary)
    title += ["", "### 创新与选择（问题 19–25）", "",
        "- TOP 是本轮最容易复查的迁移，作者明确给出目标和训练代码，额外参数 93,696。"
        "LightMTP-C 在 H20 上的训练耗时接近 TOP，但存在官方初始化和代码细节未核实的复现边界。"
        "MuToR 只有 512 个额外参数，稠密训练 attention 的成本明显更高。",
        f'- 冻结排序的三个主要同曝光候选依次为 {ordered}。'
        f'同活跃时间方案最高的是 {best_clock["arm"]}（{best_clock["total"]:.1f}）。'
        "排序用于区分有代价的单侧收益与复现难度。放行仍按共同门槛。",
        "- 三种监督形式在技术上分别改变排序目标、注意力的信息通路和预测表示空间。"
        "作者已有这些核心机制，当前 SLICES 端口和同架构消融支持报告计算机实验及限制。"
        "第一个论文候选仍由上游结构约束解码证据独立支撑，P50 不重判此前 K=2 结果。",
    ]
    if not authorized:
        title += ["- 现有三方向都未建立跨 C0/C2、两个强对照和全面护栏的独立收益。"
                  "没有候选作为第二算法创新放行，三个新训练 Seed 的正式验证未启动。"]
    else:
        title += [f"- 满足 Pilot 审查的运行臂为 {authorized}。论文正式归因仍需新训练 Seed 和独立机制。"]
    title += ["", "## 失败、恢复与交付", "",
        "- TOP 初次冒烟的 24 次更新结束后，验证报告存在一个排序 API 错误。"
        "修复未使用诊断变量，CPU 回归后继续，旧失败和卡秒完整记账。",
        "- LightMTP 初测的共享 fixture 被验证函数恢复为 train，导致等价性检查开启 dropout。"
        "明确固定 eval 模式后测试逐位通过。正式 GPU 数据全部生成；会话中断时 CPU 部分没有形成完整单元。"
        "归档部分结构后用同一后端和 CPU 设置重新评价已存的 4,000 条请求，原始预测 SHA 核对通过。",
        "- [TOP](../TOP/reports/P50_TOP_pilot.md) · [MuToR](../MuToR/reports/P50_MuToR_pilot.md) · "
        "[LightMTP](../LightMTP/reports/P50_LightMTP_pilot.md) · [全量实验表](P50_experiment_summary.csv) · "
        "[算力表](P50_resource_summary.md) · [排序](P50_candidate_ranking.md) · "
        "[逐请求身份复核](../data/verification.json)",
    ]
    path = HERE / "reports/P50_final_decision.md"
    path.write_text("\n".join(title) + "\n")


def interval(row):
    if row["ci"] is None:
        return "NA"
    low, high = row["ci"]
    return f'{100*row["delta"]:+.2f} [{100*low:+.2f}, {100*high:+.2f}]'


if __name__ == "__main__":
    report()
