"""Render descriptive and paired results from the saved CPU receipts."""
import csv

from p19_common import HERE,read

REPORTS=HERE/"reports"
CONTRASTS=read(HERE/"data/confirm_contrasts.json")
SUPPLEMENT=read(HERE/"data/complementary_analysis.json")
ARMS=("M1_init","L0","L1_0.25","L2_2")
COMPARISONS=("L2_vs_L0","L2_vs_L1","L1_vs_L0")


def write(name,lines):
    with (REPORTS/name).open("x") as output:
        output.write("\n".join(lines)+"\n")


def estimate(entry,scale=1,digits=5):
    return (f"{entry['delta']*scale:+.{digits}f} "
            f"[{entry['lo']*scale:+.{digits}f}, {entry['hi']*scale:+.{digits}f}]")


def gradient_report():
    result=read(HERE/"data/gradient_tests.json")
    real=read(HERE/"data/real_logit_gradients.json")
    lines=[
        "# CPU 梯度与数值分析","",
        "| 检查 | 结果 |","| --- | --- |",
        f"| 全词表与合法集合 CE 分解 | 最大误差 {result['identity_max_error']:.3e} |",
        f"| 双边有限差分 | 最大误差 {result['finite_difference_error']:.3e} |",
        f"| 非法 logits 的合法辅助梯度 | 最大绝对值 {result['masked_grad_max']:.1f} |",
        f"| 合法 logits 的梯度和 | 最大绝对值 {result['legal_grad_row_sum_max']:.3e} |",
        "| λ=0、新批没有端点、只有一个候选 | 分别与 L0 等价或辅助项为零 |",
        "| ±10,000 的极端 logits | 损失与梯度有限 |",
        "| 空集合、真值缺失、非有限 logit、越界标签 | 均显式拒绝 |",
        "| 合法 logits 同幅平移、改变非法 logits | 合法内部 CE 一致 |",
        "", "数值测试包含一个可复现反例。沿合法辅助梯度更新一次，内部 CE 从 "
        "2.696734 降至 2.390241，合法概率质量从 0.767943 降至 0.745880。"
        "这说明只限制辅助梯度的支持集无法保证全词表质量。","",
        "## 未更新 M1 的实际验证 Logits","",
        "238 个结构的 19,386 个端点，按角色和候选数分组。下面是逐端点均值，"
        "梯度范数为对每个端点的未缩放 logit 梯度求 L2 范数后再平均。"
        "完整的粗节点数分层见 JSON，合法 CE 减 log K 与未中心化 CE 均保存。","",
        "| 端点 | 候选数 | n | 平均节点数 | 全词表 CE | 合法 CE | 全词表梯度范数 | 合法梯度范数 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in real["rows"]:
        if row["kind"]!="size":
            continue
        role="U" if row["role"]==1 else "V"
        label=row["subgroup"]
        lines.append(
            f"| {role} | {label} | {row['n']} | {row['mean_nodes']:.2f} | {row['raw_vocab_ce']:.5f} | "
            f"{row['legal_ce']:.5f} | {row['full_gradient_l2']:.5f} | {row['legal_gradient_l2']:.5f} |"
        )
    lines.extend([
        "", "节点数和候选数在记录语料中一致，故分组梯度差同时反映词表规模和晶体任务难度。"
        "V 较 U 具有更大梯度与内部预测误差。增加候选数时，均匀预测参考损失也随 log K 增长。"
        "按端点数归一化用于训练，推断各桶的效果仍以组内配对为准。",
        "", "测试日志含一条 PyTorch 提示，记录单候选检查时把带梯度张量转换成标量。数值断言与实验均通过。",
        "", "[数学测试](../data/gradient_tests.json) · [原生 Logits 分层](../data/real_logit_gradients.json) · [日志](../logs/test_objectives.log)",
    ])
    write("P19_cpu_gradient_analysis.md",lines)


def ranking_report(rows):
    pooled={row["arm"]:row for row in rows
            if row["stage"]=="confirm_pooled" and row["subgroup"]=="nontrivial"}
    assert set(ARMS)<=pooled.keys()
    lines=[
        "# 端点排序与分组验证","",
        "确认联合 158 个结构，12,300 个真实端点。主集合含 12,288 个候选数≥2 的端点，"
        "U/V 各 6,144 个，覆盖 157 个 Group ID。下面第一张表按端点加权。"
        "Macro-F1 对 20 个冻结编号求宏平均，缺失类别计零。排名在共享候选中按预测概率评估。","",
        "| 输出头 | Top‑1 % | Top‑3 % | MRR | Macro-F1 | 真值排名中位数 / P90 | 正确端点数 / 12,288 |",
        "| --- | ---: | ---: | ---: | ---: | --- | ---: |",
    ]
    for arm in ARMS:
        r=pooled[arm]
        acc=float(r["accuracy"])
        lines.append(f"| {arm} | {acc*100:.4f} | {float(r['top3'])*100:.4f} | {float(r['mrr']):.5f} | "
                     f"{float(r['macro_f1']):.5f} | {r['rank_median']} / {r['rank_p90']} | {round(acc*int(r['n']))} |")
    lines.extend([
        "", "## 结构级配对主比较","",
        "差值为方法减右侧对照。误差栏用双侧 95% percentile bootstrap。组内按角色平均，"
        "按 Group ID 重抽并对两个确认组等权。全表含单候选诊断与 U/V×候选数交叉分组。","",
        "| 比较 | Top‑1 pp | Top‑3 pp | MRR | 合法 CE nat |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for comparison in COMPARISONS:
        target=CONTRASTS[comparison]["nontrivial"]
        lines.append(f"| {comparison} | "+" | ".join(estimate(target[key]) for key in ("acc","top3","mrr","subset_ce"))+" |")
    lines.extend([
        "", "## 两个端点及候选数消融","",
        "| 组 | 端点数 | L2−L0 Top‑1 pp | L2−L0 合法 CE nat | L2−L1 Top‑1 pp | L2−L1 合法 CE nat |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for label in ("U","V","K2_4","K5_8","K9_plus"):
        n=next(row["n"] for row in rows if row["stage"]=="confirm_pooled" and row["arm"]=="L0" and row["subgroup"]==label)
        values=[estimate(CONTRASTS[c][label][m]) for c in COMPARISONS[:2] for m in ("acc","subset_ce")]
        lines.append(f"| {label} | {n} | "+" | ".join(values)+" |")
    lines.extend([
        "", "两小候选桶的 Top‑1 在已观测确认配对上相同。二次端点 V 的合法 CE 有下降，排名未改善。"
        "候选桶支持预注册非退化护栏。缺少全桶一致的收益。",
        "", "## 权重对照（确认后敏感性）","",
        "| 相同 λ | L2−L1 合法 CE nat | L2−L1 Top‑1 pp | L2−L1 合法 mass pp |",
        "| ---: | ---: | ---: | ---: |",
    ])
    for weight,row in SUPPLEMENT["same_lambda"].items():
        lines.append(f"| {weight} | "+" | ".join(estimate(row[m]) for m in ("subset_ce","acc","mass"))+" |")
    initial=SUPPLEMENT["vs_initial"]["L2_2"]
    lines.extend([
        "", f"初始 M1 的补充对照显示，120 步后 L2 的合法 CE 变化为 {estimate(initial['subset_ce'])} nat。"
        "继续训练的这组控制使相对排序比较有效，也说明相对 L0/L1 的 CE 优势未转化为对起点模型的绝对优势。",
        "", "## 与结构生成有关的观测","",
        "上表的正确端点数以真实前缀为条件。真实后续中距离首次满足原生终止还需的边数与词数写入逐端点元数据。"
        "初始 M1 的 U/V 对应边数均值见梯度分组报告。这个量沿日志真实续写计算，模型之间共享，"
        "不能用它估计生成过程实际补边数。C0/C2 的合理结构率、合理且唯一结构数及其每分钟产出均未测。",
        "", "[逐臂全指标](P19_experiment_summary.csv) · [组级配对](../data/confirm_contrasts.json) · "
        "[对初始 M1、相同 λ 与原始排名](../data/complementary_analysis.json) · [逐端点图及闭合元数据](../data/full_endpoint_metadata.jsonl.gz)",
    ])
    write("P19_endpoint_ranking_results.md",lines)


def probability_report(rows):
    pooled={row["arm"]:row for row in rows
            if row["stage"]=="confirm_pooled" and row["subgroup"]=="nontrivial"}
    lines=[
        "# 概率质量和合法 mass","",
        "同一确认语料上，记录候选内部与完整词表的不同概率。主诊断按 Group ID 配对。"
        "这一张绝对量表按端点加权，整段 CE 对完整 415 位平均。"
        "合法 ECE 使用最大合法概率、Top‑1 是否正确和 10 个等宽桶。"
        "Brier 定义为各类别概率与 one-hot 差平方求和。","",
        "| 输出头 | 合法 CE | 端点全词表 CE | 整段全词表 CE | 合法 mass % | 真值条件概率均值 | 真值全词表概率均值 | 合法 Brier | 全词表 Brier | 合法 ECE |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    metrics=("subset_ce","vocab_ce","ce_all_415","mass","prob_gold","prob_vocab_gold","brier","vocab_brier","ECE")
    for arm in ARMS:
        lines.append(f"| {arm} | "+" | ".join(f"{float(pooled[arm][m]):.6f}" for m in metrics)+" |")
    lines.extend([
        "", "## 预注册范围的组级配对","",
        "| 指标 | L2−L0 | L2−L1 |",
        "| --- | ---: | ---: |",
    ])
    for key,label in (
        ("subset_ce","合法 CE（nat）"),("vocab_ce","端点全词表 CE（nat）"),
        ("ce_all_415","整段全词表 CE（nat）"),("mass","合法 mass（pp）"),
        ("prob_gold","真值条件概率（pp）"),("prob_vocab_gold","真值全词表概率（pp）"),
        ("brier","合法 Brier"),("vocab_brier","全词表 Brier"),
    ):
        scale=100 if key.startswith("prob") else 1
        pair=[estimate(CONTRASTS[c]["nontrivial"][key],scale) for c in COMPARISONS[:2]]
        lines.append(f"| {label} | "+" | ".join(pair)+" |")
    lines.extend([
        "", "相对 L1 的合法 CE 小幅下降，但合法 mass 降约 0.235 pp，端点全词表 CE 上升。"
        "两者仍在预注册容忍区间。真值候选内概率的算术平均也略降，"
        "与 CE 同时下降可以共存，因为 CE 平均的是真值概率的负对数。"
        "真值完整词表平均概率约降低 0.202 pp。"
        "端点全词表 CE 与整段 CE 可有相反方向，后者纳入了其他位置与 PAD。",
        "", "逐位置检查 CE 分解到 FP32 误差 3×10⁻⁵ nat 以内。"
        "端点的概率重分配只在真实前缀上测量，完整采样的结构效应待验证。",
        "", "[损失恒等式](P19_loss_derivation.md) · [配对原始统计](../data/confirm_contrasts.json) · "
        "[所有概率诊断](P19_experiment_summary.csv)",
    ])
    write("P19_probability_mass_analysis.md",lines)


if __name__=="__main__":
    with (REPORTS/"P19_experiment_summary.csv").open() as source:
        rows=list(csv.DictReader(source))
    assert len(rows)==700
    assert "confirm_pooled" in {row["stage"] for row in rows}
    gradient_report()
    ranking_report(rows)
    probability_report(rows)
