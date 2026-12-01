"""Build the two research surveys from primary-source notes."""
import csv
from pathlib import Path

root = Path(__file__).resolve().parents[1]
with (root / "data/literature_sources.tsv").open() as stream:
    rows = list(csv.DictReader(stream, delimiter="\t"))
assert len(rows) >= 10
notes = {
    "conditional": ("连续条件表示", """
【由数据推断】P40 输入已经有效，深层没有观测到条件消失。只试能测量条件路由增量的局部调制，比较参数量相当的静态适配器。FiLM 在残差特征上调制，AdaLN 调整归一化后的比例与平移，Prefix-Tuning 改变各层注入的注意力 K/V。三者应独立消融，不能视作三条论文创新。

FiLM 计算 h'=γ(c)⊙h+β(c)。DiT 在每个块用条件输出归一化统计后的尺度和平移，并零初始化残差门。MatterGPT 现有 LayerNorm 是静态参数，P17 的条件记忆与门控是另外的注意力支路。可在冻结预归一化归约后加动态增量，保持原权重函数在初值精确复现。单标量 z-score 的等价仿射已经 CPU 验证，单做归一化没有独立贡献。

β-VAE/FactorVAE 关注潜空间归纳偏置；强迫属性与结构独立会直接破坏可观察关联。Conditional VAE 的目标是 E_q log p(S|z,c)−β KL(q(z|S,c)∥p(z|c))，分别记录 KL、有效潜维、oracle 与 prior 的结构读出，以及失败和多样性。InfoGAN 启发条件互信息下界；在本任务可用等容量分类器或条件置换估计组成/晶系/长度/来源/结构分组后的增量。现有重复配方极少，不能把无条件 MI 或事件条件 CE 写成受控结构信息。本阶段只算证据、没有训练。Flow Matching 仅适合确立低维计划后再比较，模型每次多步调用成本须计入。
"""),
    "hierarchy": ("层次化生成", """
以离散计划 z 解释 p(S|c,s)=Σ_z p(z|c,s)p(S|z,c,s)。区分三层证据：z 的验证 NLL／Brier，真实 z 输入作为 oracle 上界，推理从 p(z|c,s) 采样的端点结果。只用训练真实标签辅助学习；无法从部署时提供的条件取得的图、边数和未来 Token，不准在推理当输入。P40 的节点与边密度先验通过离线预测门，结构增量生成门仍失败。

两阶段分子模型提供分解方法。直接拷贝化学 motif 或 junction tree 会漏掉周期边、整数平移与多分量，VQ-VAE 则须先证实编号/重排后编码稳定、非塌缩、E2/E3 恢复。Graph2SMILES 的图是已知输入，逆向生成需付出另一个先验。VAR 跨尺度与 SEDD 外层离散先验可借鉴，但额外编码器、先验、生成调用和训练数据都计入。BLT 提供局部事件与全局路由的工程模式，必须从因果可见位置决定分块，保持 183-token 格式和 415 窗口。只合并词元无法说明为什么闭合或结构产出改善。

1,847 家族支持低维标签和小型适配器的证伪试验。它不足以预设可稳定学习无监督多级潜空间、通用周期图生成器和量化字典。从头搭整套模型需要单独的数据与算力证据。成熟公开实现是代码参考，公开图像/分子/字节权重不能直接载进 MatterGPT。
"""),
}
picks = "优先复核五个实现 DiT 的 AdaLN、Prefix-Tuning、FiLM、HierG2G 的分层图解码、BLT 的局部–全局事件接口。评分和 P41 放行分开。"
for group, (title, overview) in notes.items():
    out=[f"# P40 {title}文献核验", "访问日期 2026-11-23（Asia/Shanghai）。【已直接核查】链接为论文或作者发布页；未确认的权重与原版代码原样标记。未下载权重。", picks, overview.strip()]
    for row in rows:
        if row["group"] != group:
            continue
        src = row["author_code"]
        code = f"[作者代码]({src})" if src.startswith("https://") else src
        out.extend([f'## {row["title"]} · {row["venue_year"]}',
                    f'{row["authors"]}。{row["original"]}。 [论文]({row["paper"]}) · {code}',
                    f'训练代码 {row["training_code"]}。预训练权重 {row["public_weights"]}。',
                    f'【由数据推断】迁移方法为{row["task_transfer"]}。拟新增 {row["local_files"]}。训练及单机约束为{row["train_and_feasibility"]}。差异为{row["difference"]}。'])
    suffix = "conditional_representation_survey" if group == "conditional" else "hierarchical_generation_survey"
    (root / f"reports/P40_{suffix}.md").write_text("\n\n".join(out) + "\n")
