# P105：等价类边际似然数学推导与概率估计可行性研究

# Equivalence-Class Marginal Likelihood: Mathematical Formulation and Estimation Feasibility

## 一、研究背景与目标

项目：

`@PROJECT_ROOT@`

硕士论文：

《基于深度学习的材料逆向生成》

当前研究定位：

| 方法 | 定位 |
|---|---|
| C2 | 第一创新点候选：动态约束解码 |
| K2 | 强训练基线：Parallel MTP |
| PRA | SLICES 结构化生成任务适配 |
| REVA | 已完成探索，降低序列化敏感性但未改善自由生成 |
| ECML | 当前第二创新点候选 |

### P104 实验结论

P104 已完成，裁决为 STOP。

在相同训练预算下：

| 指标 | MLE | REVA | 差值 |
|---|---:|---:|---:|
| 测试重排视图 NLL | 3.2226 | 1.8377 | -1.3849 |
| 同结构两视图 NLL 方差 | 1.6837 | 0.3195 | -81.0% |
| 合理唯一结构产出率 | 86.67% | 86.33% | -0.33 pp |
| 共同库外合理唯一率 | 83.67% | 83.89% | +0.22 pp |

三个训练 Seed 的合理唯一率差：

- -1.33 pp
- -0.67 pp
- +1.00 pp

REVA 明显改善了模型对不同边事件排列的概率分配，但没有提高自由生成的合理唯一结构产出。

P104 的训练合同：

- 六个训练分支。
- 每个分支625次更新。
- 每个分支20,000次结构曝光。
- 每个分支2,876,001个有效 Token。
- 替代视图占 REVA 训练曝光约4.5%—4.7%。
- 正式生成1,800条请求。
- GPU消耗0.24129 GPU·h。

Canonical Serialization 未通过准入。

ECML 仅完成初步理论分析。

### 本轮核心假设

对于一个周期晶体结构 \(G\)，可能存在多个合法 SLICES 序列：

\[
\mathcal E(G)=\{s_1,s_2,\ldots,s_K,\ldots\}
\]

普通 MLE 优化某一条具体序列：

\[
L_{\mathrm{MLE}}
=
-\log P_\theta(s_i\mid c)
\]

REVA 优化等价视图采样分布下的平均序列对数似然：

\[
L_{\mathrm{REVA}}
=
-\mathbb E_{s\sim q(s\mid G)}
\log P_\theta(s\mid c)
\]

ECML 则尝试直接优化整个等价类的概率质量：

\[
\boxed{
P_\theta(G\mid c)
=
\sum_{s\in\mathcal E(G)}
P_\theta(s\mid c)
}
\]

\[
\boxed{
L_{\mathrm{ECML}}
=
-\log
\sum_{s\in\mathcal E(G)}
P_\theta(s\mid c)
}
\]

本轮真正要回答：

1. 等价类概率是否能够被严格定义？
2. 是否能够枚举足够多的合法等价序列？
3. 是否能够构造无偏或可控偏差的概率估计器？
4. 有限视图概率质量是否具有可比较性？
5. ECML 是否真的不同于 REVA？
6. 是否值得训练一个 ECML 模型？
7. 是否存在计算机算法层面的独立创新空间？

**本轮只做 CPU 理论研究、历史数据复算和估计器设计，不进行训练、GPU Forward 或自由生成。**

最终不要求必须得到 GO。

---

# 二、历史数据恢复

首先恢复以下实验。

## 2.1 P103

目录：

`experiments/P103_equivalence_rollout_transformer/`

读取：

- `reports/P103_equivalence_definition.md`
- `reports/P103_equivalent_dataset_audit.md`
- `reports/P103_equivalence_sensitivity.md`
- `reports/P103_equivalence_aware_algorithm_design.md`
- `reports/P103_literature_review.md`
- `reports/P103_final_decision.md`

恢复：

- 1,734个结构组。
- 6,904条合格替代序列。
- 238对边事件重排样本。
- 11对三维互配失败视图。
- 结构身份 Manifest。
- 周期图证书。
- 节点映射。
- 边映射。
- 变换记录。
- 训练、验证、测试划分。

## 2.2 P104

目录：

`experiments/P104_equivalence_aware_transformer_pilot/`

读取：

- `reports/P104_final_decision.md`
- `reports/P104_reva_algorithm_definition.md`
- `reports/P104_equivalence_invariance_results.md`
- `reports/P104_generation_results.md`
- `reports/P104_three_seed_statistics.md`
- `reports/P104_ecml_feasibility.md`
- `reports/P104_compute_efficiency.md`
- `manifests/P104_equivalence_admission.csv`

恢复：

- MLE三个训练Seed。
- REVA三个训练Seed。
- 各自Checkpoint SHA256。
- 每个结构的等价视图集合。
- 逐视图 NLL。
- 逐请求自由生成结果。
- 等价视图采样记录。
- 结构曝光次数。
- Token曝光次数。

不得重新训练或重新运行模型 Forward。

## 2.3 D20000

恢复：

- 原始训练结构。
- Structure ID。
- Material ID。
- 形成能标签。
- 数据划分。
- 初始权重。
- Tokenizer。
- 训练配置。

## 2.4 P96

恢复：

`experiments/P96_component_aware_backend_repair/`

使用冻结的周期图解析、结构身份和 CIF 评价合同。

本轮不重新运行批量重构。

## 2.5 历史文件保护

P14—P104全部历史实验只读。

不得覆盖：

- 原始SLICES。
- Checkpoint。
- Tokenizer。
- 结构指纹。
- 周期图证书。
- 共同参考库。
- P96后端。
- 历史统计结果。

所有新产物放入 P105 独立目录。

---

# 三、P105-A：严格定义结构等价类

这是本轮第一道门。

必须先确定 ECML 中的 \(G\) 究竟代表什么。

不能把周期图等价和三维晶体等价混为一谈。

## A1. 三种等价类

分别建立：

### Level 1：序列化等价类

\[
\mathcal E_{\mathrm{seq}}(G)
\]

表示能够被 Parser 正确解析，并映射到同一规范化周期图的全部合法 SLICES 序列。

### Level 2：周期图等价类

\[
\mathcal E_{\mathrm{graph}}(G)
\]

要求保持：

- 元素标签。
- 节点对应关系。
- 有向边语义。
- 多重边。
- 自环。
- 周期位移。
- 周期轴信息。
- 周期子群。

### Level 3：三维晶体等价类

\[
\mathcal E_{\mathrm{3D}}(G)
\]

使用 P96 冻结的 StructureMatcher 合同验证：

- 晶胞。
- 原子种类。
- 周期坐标。
- 晶格等价。
- 原子排列。
- 三维周期结构。

不能将一个周期图等价类自动视为唯一三维晶体。

特别是 P96 的参数化结构族：

如果当前输入没有足够几何信息，不得将其任意指定成一个唯一 CIF。

## A2. ECML 的主要研究对象

首先以 Level 2 周期图等价类为数学研究对象。

Level 3 只作为严格几何验证子集单独报告。

必须说明：

优化 Level 2 的结构概率，不等于已经优化真实三维晶体的概率。

## A3. 序列概率

每个 SLICES 序列必须包含完整 EOS：

\[
P_\theta(s\mid c)
=
\prod_{t=1}^{|s|}
P_\theta(s_t\mid s_{<t},c)
\]

对应对数概率：

\[
\log P_\theta(s\mid c)
=
\sum_{t=1}^{|s|}
\log P_\theta(s_t\mid s_{<t},c)
\]

必须使用完整序列概率。

不能直接使用平均 Token NLL 代替完整序列概率。

不能忽略 EOS。

不同长度的等价序列必须保留各自真实长度。

## A4. 等价类概率

如果所有合法序列均可枚举：

\[
P_\theta(G\mid c)
=
\sum_{s\in\mathcal E(G)}
P_\theta(s\mid c)
\]

由于不同 Token 序列在自回归模型中属于互斥事件，该求和具有概率意义。

必须通过程序验证：

\[
0\leq P_\theta(G\mid c)\leq1
\]

如果等价类只枚举了部分视图：

\[
\mathcal E_K(G)
\subseteq
\mathcal E(G)
\]

则：

\[
P_{\theta,K}(G\mid c)
=
\sum_{s\in\mathcal E_K(G)}
P_\theta(s\mid c)
\]

只能称为有限视图概率质量或下界。

不能直接称为完整结构概率。

输出：

`reports/P105_equivalence_class_definition.md`

---

# 四、P105-B：分析 REVA 和 ECML 的本质差异

必须完成严格数学比较。

不能只写两种方法的直观解释。

## B1. REVA

REVA：

\[
L_{\mathrm{REVA}}
=
-\mathbb E_{s\sim q(s\mid G)}
\log P_\theta(s\mid c)
\]

如果 q 是对 K 个已知视图的均匀分布：

\[
L_{\mathrm{REVA}}
=
-\frac{1}{K}
\sum_{i=1}^{K}
\log P_\theta(s_i\mid c)
\]

它优化的是等价视图采样分布下的平均对数似然。

## B2. ECML

\[
L_{\mathrm{ECML}}
=
-\log
\sum_{i=1}^{K}
P_\theta(s_i\mid c)
\]

这是对有限等价视图集合的精确边际似然。

必须强调：

只有在完整等价类被枚举时，才能称为完整 ECML。

如果只使用有限视图：

应称为 Finite-View Marginal Likelihood。

## B3. 两者的优化差异

必须分析：

1. REVA 是否更倾向于提升所有被采样视图的概率？
2. ECML 是否允许模型集中概率于少数高概率视图？
3. 等价视图数量是否影响目标值？
4. 不同视图概率差异很大时，两者的梯度有什么不同？
5. ECML 是否可能忽略低概率但合法的序列化方式？
6. REVA 是否可能过度惩罚困难视图？
7. 哪种目标更符合结构级生成的真实需求？

重点研究：

REVA 的平均对数似然与 ECML 的对数概率和之间的数学关系。

对于有限等价视图集合，推导：

\[
-\log\sum_i P_\theta(s_i\mid c)
\]

与：

\[
-\frac{1}{K}\sum_i\log P_\theta(s_i\mid c)
\]

的上下界关系。

必须给出完整推导。

## B4. 重要研究问题

ECML 最大化等价类总概率，不一定要求各个等价视图概率均匀。

因此：

如果目标是结构级生成，而不是序列化不变性本身，ECML 可能比 REVA 更符合目标。

但如果有限等价视图没有覆盖完整等价类：

ECML 可能只是让模型记住一小部分已知序列。

必须明确这一风险。

输出：

`reports/P105_reva_vs_ecml_mathematics.md`

---

# 五、P105-C：有限等价视图概率质量

这是本轮最重要的历史数据分析。

使用 P104 已经保存的逐视图概率结果。

不允许重新 Forward。

## C1. 有限视图概率

对每个结构 G，计算：

\[
Z_K(G)
=
\sum_{i=1}^{K}
P_\theta(s_i\mid c)
\]

在 Log Space 计算：

\[
\log Z_K(G)
=
\operatorname{LogSumExp}
\left(
\log P_\theta(s_1\mid c),
\ldots,
\log P_\theta(s_K\mid c)
\right)
\]

同时计算：

\[
\bar P_K(G)
=
\frac{1}{K}Z_K(G)
\]

但必须严格区分：

- \(Z_K\)：有限视图总概率质量。
- \(\bar P_K\)：有限视图平均概率。

二者不是同一个指标。

不能用平均概率冒充结构总概率。

## C2. 同结构配对比较

MLE 和 REVA 必须使用相同的：

- Structure ID。
- 等价视图集合。
- 视图数量。
- 视图身份。
- 属性条件。

比较：

\[
\Delta Z_K
=
Z_K^{\mathrm{REVA}}
-
Z_K^{\mathrm{MLE}}
\]

报告：

- 每个结构的差值。
- 三个训练 Seed。
- 平均差。
- 标准差。
- 结构级 Bootstrap。
- Seed 级差值。

## C3. 视图覆盖率

必须统计：

- 每个结构已有视图数。
- 不同结构视图数量分布。
- 边顺序覆盖。
- 变换类型覆盖。
- 未见过排列比例。
- 训练视图与测试视图重叠。

不能认为6,904条替代序列已经覆盖完整等价类。

## C4. 固定视图数量分析

为了公平比较：

优先对每个结构选择相同数量 K 的等价视图。

例如：

\[
K\in\{1,2,4,8\}
\]

仅在样本数量支持时计算。

同一个结构在 MLE 和 REVA 中必须使用完全相同的视图子集。

不能让拥有更多视图的结构在总概率比较中获得不成比例的统计权重。

## C5. 增量概率曲线

计算：

\[
Z_1,Z_2,Z_4,Z_8,\ldots
\]

分析：

增加已知等价视图后，有限视图总概率质量如何变化。

但必须明确：

这只是对已采样视图的累积质量。

不能据此推断剩余未枚举等价类的概率质量。

## C6. P104 现有有限两视图结果

重点复核：

P104 中已经报告的：

固定两视图概率质量下降。

分析：

1. 哪些结构出现下降？
2. 是否被少数结构主导？
3. 原始序列和重排序列的概率如何变化？
4. REVA 是否将概率从原始视图重新分配到其他视图？
5. 总概率下降是否具有跨 Seed 一致性？

输出：

`reports/P105_finite_view_probability_mass.md`

---

# 六、P105-D：完整等价类概率估计器研究

这是本轮最重要的理论部分。

必须研究至少三种估计方案。

## D1. 精确枚举

如果某些结构的合法等价视图集合足够小：

直接枚举全部视图。

计算：

\[
Z(G)
=
\sum_{s\in\mathcal E(G)}
P_\theta(s\mid c)
\]

将其作为精确基准。

统计：

- 等价视图总数。
- 枚举时间。
- Parser 通过率。
- 周期图认证通过率。
- 三维匹配通过率。
- 计算复杂度。

优先寻找小型结构，建立完整枚举测试集。

不能因为某个结构只生成了几十个视图，就默认其完整等价类只有几十个。

必须证明枚举完整。

## D2. Importance Sampling

假设：

\[
s_i\sim q(s\mid G)
\]

且 q 是定义在完整等价类上的归一化提议分布，并且对所有目标序列具有充分支持。

那么：

\[
Z(G)
=
\sum_{s\in\mathcal E(G)}
P_\theta(s\mid c)
\]

可以写为：

\[
Z(G)
=
\mathbb E_{s\sim q}
\left[
\frac{P_\theta(s\mid c)}
{q(s\mid G)}
\right]
\]

Monte Carlo 估计：

\[
\widehat Z_K(G)
=
\frac{1}{K}
\sum_{i=1}^{K}
\frac{P_\theta(s_i\mid c)}
{q(s_i\mid G)}
\]

必须检查：

1. q 是否归一化。
2. q 是否覆盖完整等价类。
3. q(s|G) 是否可以精确计算。
4. 节点置换和边置换是否存在重复映射。
5. 不同变换是否生成同一 Token 序列。
6. 重复序列概率如何聚合。
7. 拒绝采样后的条件概率如何计算。
8. 采样分布是否存在极端长尾。

如果 q 无法精确计算：

不能声称该估计器无偏。

如果 q 只覆盖有限的已知视图：

估计目标只能是该有限子集的概率质量。

## D3. 重要性采样方差

统计：

- Importance Weight。
- 最大权重。
- 权重分布。
- 有效样本量。
- 方差。
- 不同 K 下的估计稳定性。

ESS：

\[
ESS=
\frac{
(\sum_i w_i)^2
}{
\sum_i w_i^2
}
\]

其中：

\[
w_i=
\frac{P_\theta(s_i\mid c)}
{q(s_i\mid G)}
\]

比较：

- 均匀视图采样。
- 边顺序随机采样。
- 结构感知采样。
- 其他能够精确计算 q 的提议分布。

不能仅根据 ESS 一个指标认定估计器可靠。

## D4. 对数估计偏差

这是必须单独研究的数学问题。

虽然：

\[
\mathbb E[\widehat Z_K]=Z
\]

但一般：

\[
\mathbb E[\log\widehat Z_K]
\neq
\log Z
\]

由于 Jensen 不等式：

\[
\mathbb E[\log\widehat Z_K]
\leq
\log Z
\]

必须分析：

- K 对偏差的影响。
- K 对方差的影响。
- 小概率结构的估计稳定性。
- 不同 q 对估计偏差的影响。

不能把无偏的 Z 估计器直接称为无偏的 Log-Marginal-Likelihood 估计器。

## D5. 有限视图下界

如果：

\[
\mathcal E_K(G)\subseteq\mathcal E(G)
\]

那么：

\[
Z_K(G)\leq Z(G)
\]

因此：

\[
\log Z_K(G)\leq\log Z(G)
\]

必须明确这个下界成立的前提：

- 每个视图都属于同一个严格等价类。
- 序列互不重复。
- 每个序列概率计算正确。
- 序列包含 EOS。
- 使用相同条件 c。

如果视图存在重复，必须先去重。

如果部分视图只达到 Level 1，而目标定义为 Level 2 或 Level 3，不能混合计算。

## D6. 其他估计方案

研究：

- Stratified Importance Sampling。
- Sequential Monte Carlo。
- Sequential Importance Sampling。
- Variational Lower Bound。
- Annealed Importance Sampling。
- Enumeration with Symmetry Reduction。

必须评估它们是否适合 SLICES 的合法序列化空间。

不要仅仅因为某种方法在一般生成模型中存在，就认为它适合本项目。

输出：

`reports/P105_importance_sampling_analysis.md`

`reports/P105_estimator_comparison.md`

---

# 七、P105-E：变分等价类边际似然

这是一个值得单独研究的算法候选。

假设 q(s|G) 是完整等价类上的归一化分布。

有：

\[
\log Z(G)
=
\log
\sum_{s\in\mathcal E(G)}
P_\theta(s\mid c)
\]

可以写成：

\[
\log Z(G)
=
\log
\mathbb E_{s\sim q}
\left[
\frac{P_\theta(s\mid c)}{q(s\mid G)}
\right]
\]

利用 Jensen 不等式：

\[
\log Z(G)
\geq
\mathbb E_{q}
\left[
\log P_\theta(s\mid c)
-
\log q(s\mid G)
\right]
\]

定义：

\[
\mathcal L_{\mathrm{ELBO}}
=
\mathbb E_q
\left[
\log P_\theta(s\mid c)
-
\log q(s\mid G)
\right]
\]

对应训练目标：

\[
L_{\mathrm{ELBO}}
=
-\mathcal L_{\mathrm{ELBO}}
\]

必须分析：

1. q 是否需要学习？
2. q 是否可以由周期图变换器定义？
3. q 是否可以精确计算？
4. q 是否覆盖完整等价类？
5. q 的熵是否具有明确意义？
6. REVA 是否可以看作某种特殊 q 下的简化目标？
7. q 的分布偏差是否会导致结构偏置？
8. 如何控制不同结构的等价类规模差异？
9. 变分下界是否具有实际优化价值？
10. 是否值得引入可学习的等价视图提议分布？

不能将有限视图平均 NLL 直接称为完整 ELBO。

如果 q 只定义在有限视图集合上：

必须明确对应的是有限集合的边际概率。

输出：

`reports/P105_variational_ecml.md`

---

# 八、P105-F：REVA 与 ECML 的结构级比较

本轮需要利用 P104 的现有概率数据，判断两种目标的差异是否足够重要。

对同一结构和相同的有限视图集合：

比较：

1. MLE。
2. REVA。
3. Finite-View Marginal Likelihood。
4. Variational ECML（仅在 q 完整可计算时）。

统计：

- 每视图 NLL。
- 每结构视图 NLL 方差。
- 有限视图总概率质量。
- 平均视图概率。
- 最高概率视图占比。
- 概率集中度。
- 有效视图数量。
- 结构级排名。

特别关注：

### F1. 概率集中

计算：

\[
r_{\max}(G)
=
\frac{
\max_i P_\theta(s_i\mid c)
}{
Z_K(G)
}
\]

如果 r_max 接近1：

说明有限视图概率集中于少数序列。

如果 r_max 较低：

说明多个视图共享概率质量。

这不是完整等价类的覆盖率，只能描述已观测视图内部的概率分布。

### F2. 有效视图数量

可以计算：

\[
N_{\mathrm{eff}}(G)
=
\exp
\left(
-\sum_i \pi_i\log\pi_i
\right)
\]

其中：

\[
\pi_i=
\frac{P_\theta(s_i\mid c)}{Z_K(G)}
\]

该指标表示有限视图内部的概率分散程度。

不能将其解释为完整等价类的真实有效大小。

### F3. 结构级概率排序

检查：

REVA 是否改善单个序列 NLL，却降低有限结构概率质量。

ECML 是否能够避免这种目标错位。

所有比较必须使用相同的结构、相同的视图集合和相同的模型条件。

输出：

`reports/P105_reva_ecml_comparison.md`

---

# 九、P105-G：已有文献与算法创新性审计

必须研究 ECML 是否已经被已有工作覆盖。

至少核查30篇相关研究。

重点领域：

### G1. Marginal Likelihood Generative Models

- Latent Variable Models。
- Marginalized Sequence Models。
- Latent Sequence Representations。
- Sum over Equivalent Representations。
- Set-Valued Generation。
- Permutation-Invariant Generation。

### G2. Group-Invariant Generative Models

- Group-Invariant Models。
- Equivariant Generative Models。
- Symmetry-Aware Generation。
- Orbit Marginalization。
- Quotient-Space Learning。

重点：

已有工作是否已经将同一对象的多个表示概率求和，优化对象级概率。

### G3. Graph Generation

- GraphRNN。
- GraphAF。
- GraphDF。
- GraphGDP。
- GraphVAE。
- Graph Diffusion。
- Graph Canonicalization。
- Graph Autoregressive Generation。

研究：

图级概率如何从不同节点顺序和边顺序的序列概率中得到。

### G4. Molecular Generation

- SMILES Randomization。
- Molecular Graph Likelihood。
- Molecular String Marginalization。
- Enumeration of Molecular Representations。
- Canonical SMILES。
- Random SMILES Training。

重点比较：

分子结构的多种 SMILES 表示与 SLICES 的周期图序列化是否具有相同或不同的数学问题。

### G5. Crystal Generation

- MatterGPT。
- MatterGen。
- CrystalFormer。
- CDVAE。
- DiffCSP。
- FlowMM。
- CrystalLLM。
- SLICES。
- 其他周期晶体生成工作。

### G6. 重要性采样和变分估计

研究：

- Importance Weighted Autoencoders。
- Importance Weighted Bounds。
- Sequential Monte Carlo。
- Annealed Importance Sampling。
- Variational Inference。
- Monte Carlo Marginal Likelihood。

### G7. 文献要求

至少30篇。

每篇记录：

- 完整标题。
- 作者。
- 年份。
- 会议/期刊。
- DOI/arXiv。
- 官方代码。
- 核心算法。
- 数学目标。
- 概率空间。
- 等价类定义。
- 估计方法。
- 与 ECML 的相同点。
- 与 ECML 的不同点。
- 是否存在直接重复。

必须优先核查原始论文方法章节。

已发表论文与 Preprint 分开标记。

不能编造文献。

不能把一般的 Importance Sampling 直接包装成新的 ECML 创新。

输出：

`reports/P105_ecml_related_work.md`

`reports/P105_literature_catalog.csv`

---

# 十、P105-H：ECML 是否具有可学习性？

这是进入下一阶段训练的必要条件。

不能只证明一个公式在数学上成立。

必须回答它能否以合理计算成本进行优化。

## H1. 梯度

对于完整有限等价视图集合：

\[
L_{\mathrm{ECML}}
=
-\log\sum_iP_\theta(s_i\mid c)
\]

推导：

\[
\nabla_\theta L_{\mathrm{ECML}}
\]

分析每条等价视图对梯度的贡献权重：

\[
w_i=
\frac{P_\theta(s_i\mid c)}
{\sum_jP_\theta(s_j\mid c)}
\]

说明：

高概率视图和低概率视图分别贡献多少梯度。

## H2. 梯度集中问题

研究：

- 最大视图概率占比。
- 梯度有效视图数量。
- 梯度方差。
- 低概率视图是否几乎没有训练贡献。
- 模型是否可能只记住少数容易生成的视图。

与 REVA 比较：

REVA 对被采样视图采用平均对数似然。

ECML 按结构概率分配梯度权重。

二者的训练行为可能明显不同。

## H3. 计算复杂度

分析：

- 每个结构需要多少等价视图。
- 每次更新需要多少序列 Forward。
- 是否能共享 Prefix。
- 不同视图是否具有共同前缀。
- 是否可以缓存公共部分。
- 是否可以使用小批量 LogSumExp。
- 是否可以进行结构级动态采样。

不能假设等价视图一定能够共享 KV Cache。

必须检查不同视图的序列化顺序。

## H4. 训练预算

使用 P104 的实际数据：

- 每个结构平均替代视图数。
- 每个结构 Token 数。
- 不同结构等价视图数量分布。
- 视图长度。
- 训练成本。
- GPU 时间。

估算：

MLE、REVA、有限视图 ECML 在相同 Token 和相同 CUDA 时间下的计算开销。

本轮只估算，不训练。

## H5. 学习目标风险

重点研究：

1. ECML 是否偏向等价视图数量多的结构？
2. 不同结构的有限视图覆盖是否公平？
3. 是否需要固定 K？
4. 是否需要结构级权重？
5. 是否需要对视图数量进行修正？
6. 是否会造成概率集中？
7. 是否会损害结构多样性？
8. 是否会降低库外生成能力？

输出：

`reports/P105_ecml_optimization_analysis.md`

`reports/P105_compute_feasibility.md`

---

# 十一、P105-I：算法候选最终筛选

本轮最多保留两个候选。

### 候选一：Finite-View Marginal Likelihood

目标：

\[
L_{\mathrm{FVML}}
=
-\log
\sum_{s\in\mathcal E_K(G)}
P_\theta(s\mid c)
\]

特点：

- 使用已知的有限合法视图。
- 可以精确计算有限集合的概率质量。
- 不要求完整等价类被枚举。
- 只能优化有限视图集合概率质量。

必须明确：

它不能直接代表完整结构概率。

### 候选二：Importance-Weighted ECML

目标：

使用完整支持的 q 对完整等价类进行重要性采样。

\[
\widehat Z_K(G)
=
\frac{1}{K}
\sum_i
\frac{P_\theta(s_i\mid c)}
{q(s_i\mid G)}
\]

必须证明：

- q 归一化。
- q 具有完整支持。
- q(s|G) 可以计算。
- 重复序列处理正确。
- 估计器方差可控。
- 有效样本量足够。

否则不允许进入训练。

### 候选三：Variational ECML

使用：

\[
\mathcal L_{\mathrm{ELBO}}
=
\mathbb E_q
\left[
\log P_\theta(s\mid c)
-
\log q(s\mid G)
\right]
\]

必须证明：

- q 的定义合理。
- q 的熵可以计算。
- 下界成立。
- 采样偏差可控。
- 不会退化成普通 REVA。

如果没有可计算的完整 q：

标记 BLOCKED。

### 候选四：REVA

保留为历史对照。

不重新启动训练。

---

# 十二、P105-J：最终研究决策标准

不设置人为的3个百分点性能门槛。

本轮主要看数学正确性、估计可靠性和训练可行性。

## GO

需要：

1. 等价类定义明确。
2. 有严格合法视图。
3. 估计器目标明确。
4. 采样分布可计算。
5. 概率估计偏差可控。
6. 梯度可计算。
7. 训练成本合理。
8. 与已有 Marginal Likelihood 方法存在明确的任务机制差异。

允许进入 P106 小规模训练。

## CONDITIONAL GO

如果：

- 有限视图边际似然可以精确计算。
- 但完整等价类概率暂时不可估计。
- 训练目标具有一定研究价值。
- 仍有可能通过小规模 Pilot 验证。

允许进入 P106，但必须将研究范围限制为有限视图边际似然。

不能宣称优化了完整结构等价类概率。

## STOP

如果：

- ECML 与已有分子生成或图生成方法完全重复。
- 有限视图概率质量不能解释自由生成收益。
- 估计器方差过大。
- 训练成本无法接受。
- 目标函数退化为 REVA 的简单重写。

则停止 ECML 路线。

## BLOCKED

如果：

- 历史序列概率缺失。
- 等价视图不完整。
- q 无法归一化。
- q(s|G) 无法计算。
- 数据划分无法恢复。

则标记 BLOCKED。

不启动训练。

---

# 十三、P105-K：资源与服务器

服务器：

`compute-2`

本轮只使用 CPU。

GPU预算：

**0 GPU·h。**

允许：

- 历史文件读取。
- CPU LogSumExp。
- CPU 概率计算。
- CPU Monte Carlo 模拟。
- CPU Importance Sampling 模拟。
- 数学推导。
- 梯度推导。
- 复杂度估算。
- 文献检索。

禁止：

- GPU Forward。
- GPU 训练。
- 新模型生成。
- 新 CIF 重构。
- ALIGNN/P0 新推理。
- DFT。
- 修改历史 Checkpoint。
- 修改 C2。
- 修改 K2。
- 修改 PRA。
- 修改 P104 实验结果。

如果历史逐视图概率缺失：

不能重新运行模型补齐。

如果只保存了平均 NLL：

不能直接恢复完整序列概率。

启动前执行：

```bash
hostname
nvidia-smi
lscpu
free -h
df -h
```

不独占 CPU。

不终止其他任务。

不影响服务器已有训练。

---

# 十四、P105-L：交付目录

新建：

`experiments/P105_equivalence_class_marginal_likelihood/`

历史 P14—P104 全部只读。

核心报告：

1. `reports/P105_equivalence_class_definition.md`
2. `reports/P105_reva_vs_ecml_mathematics.md`
3. `reports/P105_finite_view_probability_mass.md`
4. `reports/P105_importance_sampling_analysis.md`
5. `reports/P105_estimator_comparison.md`
6. `reports/P105_variational_ecml.md`
7. `reports/P105_reva_ecml_comparison.md`
8. `reports/P105_ecml_optimization_analysis.md`
9. `reports/P105_ecml_related_work.md`
10. `reports/P105_compute_feasibility.md`
11. `reports/P105_algorithmic_novelty_assessment.md`
12. `reports/P105_next_stage_recommendation.md`
13. `reports/P105_final_decision.md`

CSV：

- `reports/P105_view_probability_manifest.csv`
- `reports/P105_finite_mass_results.csv`
- `reports/P105_importance_sampling_results.csv`
- `reports/P105_ess_analysis.csv`
- `reports/P105_seed_level_results.csv`
- `reports/P105_estimator_comparison.csv`
- `reports/P105_compute_comparison.csv`
- `reports/P105_literature_catalog.csv`

保存：

- 原始数据 SHA256。
- P104 Checkpoint SHA256。
- P104 训练合同。
- 视图 Manifest。
- 结构等价证书。
- 分析源码。
- 数学公式。
- Monte Carlo 随机种子。
- CPU 资源账本。
- SHA256SUMS。

---

# 十五、最终必须提供的结果表

## 表一：有限等价类概率

| 模型 | Seed | K | 有限视图总概率质量 | 平均视图概率 | 最大视图占比 | 有效视图数 |
|---|---|---:|---:|---:|---:|---:|
| MLE | | 1 | | | | |
| MLE | | 2 | | | | |
| MLE | | 4 | | | | |
| REVA | | 1 | | | | |
| REVA | | 2 | | | | |
| REVA | | 4 | | | | |

只在每个结构具有足够视图时填写对应 K。

## 表二：估计器对比

| 估计器 | 目标是否明确 | q是否可计算 | 是否无偏 | 方差 | 计算成本 | 是否可训练 |
|---|---|---|---|---|---|---|
| 精确枚举 | | | | | | |
| 有限视图求和 | | | | | | |
| Importance Sampling | | | | | | |
| Stratified IS | | | | | | |
| Variational ECML | | | | | | |
| REVA | | | | | | |

## 表三：概率估计质量

| 方法 | K | ESS | 估计方差 | Log估计偏差 | 覆盖情况 |
|---|---:|---:|---:|---:|---|
| Uniform | | | | | |
| Edge-order sampling | | | | | |
| Structure-aware sampling | | | | | |

## 表四：训练成本估算

| 方法 | 每结构序列数 | Forward次数 | Token数 | 估算GPU时间 | 显存需求 |
|---|---:|---:|---:|---:|---:|
| MLE | | | | | |
| REVA | | | | | |
| Finite-View ECML | | | | | |
| Importance-Weighted ECML | | | | | |
| Variational ECML | | | | | |

## 表五：最终算法决策

| 候选 | 数学正确性 | 估计可靠性 | 训练可行性 | 与REVA差异 | 文献原创空间 | 决策 |
|---|---|---|---|---|---|---|
| Finite-View ML | | | | | | |
| Importance-Weighted ECML | | | | | | |
| Variational ECML | | | | | | |
| REVA | | | | | | |

---

# 十六、最终必须回答的20个问题

1. SLICES 等价类的严格定义是什么？
2. Level 2 与 Level 3 等价类是否具有不同的概率意义？
3. REVA 与 ECML 的数学目标有什么本质区别？
4. REVA 是否更倾向于提高所有采样视图的概率？
5. ECML 是否可能把概率集中在少数视图？
6. 有限视图概率质量是否能够准确计算？
7. 有限视图总概率质量能否作为完整结构概率的下界？
8. 不同结构的视图数量不同会造成什么问题？
9. 是否能够精确枚举部分结构的完整等价类？
10. 重要性采样是否存在完整支持的 q？
11. q(s|G) 是否能够精确计算？
12. 重复变换生成同一序列时如何计算采样概率？
13. 重要性采样的方差和 ESS 是否可接受？
14. 无偏 Z 估计是否意味着无偏 log Z 估计？
15. 变分 ECML 是否具有合理的下界？
16. REVA 是否是某种特殊 q 下的 ECML 近似？
17. ECML 是否已经被分子生成或图生成领域覆盖？
18. ECML 是否有可行的训练梯度和计算成本？
19. 是否值得进入 P106 小规模训练？
20. 如果 ECML 无法可靠估计，是否应该停止等价类概率路线？

---

# 十七、研究纪律

- 不修改 P104 的 STOP 裁决。
- 不重新训练 REVA。
- 不重新启动 Canonical。
- 不重新启动 SACL。
- 不重新启动 Rollout-Aware。
- 不重新启动 NIAM。
- 不修改 C2。
- 不修改 K2。
- 不修改 PRA。
- 不修改 Tokenizer。
- 不修改 D20000。
- 不修改训练划分。
- 不修改形成能目标。
- 不修改共同参考库。
- 不将有限视图总概率称为完整结构概率。
- 不将平均视图概率称为边际似然。
- 不将无偏 Z 估计称为无偏 log Z。
- 不使用未知归一化常数的 q 进行无偏 Importance Sampling。
- 不忽略重复序列的采样概率。
- 不将周期图等价直接当作三维结构等价。
- 不将6,904条视图当作完整等价类。
- 不将有限视图 NLL 改善当作自由生成改善。
- 不将历史请求级 Bootstrap 当作训练 Seed 级统计。
- 不虚构历史概率。
- 不重新运行模型 Forward。
- 不启动 GPU。
- 不进行新生成。
- 不运行 DFT。
- 不修改历史 Checkpoint。
- 不超过0 GPU·h。
- 保留全部阴性结果和估计失败案例。

---

# 十八、开始执行

现在正式启动 P105。

服务器：

`compute-2`

模式：

CPU Only。

GPU预算：

**0 GPU·h。**

### 第一阶段：数据准入

1. 恢复1,734个结构组。
2. 恢复6,904条等价视图。
3. 恢复 P104 的逐视图概率。
4. 检查 MLE/REVA 三 Seed。
5. 检查序列是否包含 EOS。
6. 检查等价视图是否重复。
7. 检查概率是否可精确恢复。
8. 建立有限视图 Manifest。

如果没有逐视图完整序列概率：

立即标记 BLOCKED。

不能重新 Forward。

### 第二阶段：数学定义

1. 严格定义 Level 2/Level 3 等价类。
2. 推导 REVA 与 ECML 的关系。
3. 推导有限视图概率下界。
4. 推导 Importance Sampling。
5. 分析 Log 估计偏差。
6. 推导 Variational ECML。
7. 推导训练梯度。
8. 比较各方法计算复杂度。

### 第三阶段：历史概率分析

1. 计算有限视图总概率质量。
2. 计算平均视图概率。
3. 计算最大视图占比。
4. 计算有效视图数量。
5. 分析不同 K。
6. 比较 MLE/REVA。
7. 进行三个 Seed 的配对统计。
8. 检查视图覆盖不足造成的偏差。

### 第四阶段：估计器研究

1. 精确枚举小型等价类。
2. 研究完整支持的 q。
3. 研究 Importance Sampling。
4. 研究 ESS。
5. 研究分层采样。
6. 研究变分下界。
7. 比较估计偏差与计算成本。

### 第五阶段：创新性和可训练性审计

1. 完成至少30篇文献核查。
2. 判断 ECML 与已有图生成和分子生成方法的差异。
3. 判断是否具有独立算法空间。
4. 判断是否可以进行端到端梯度训练。
5. 估算 P106 训练成本。
6. 判断是否值得进行自由生成验证。

### 第六阶段：最终裁决

如果有限视图概率可以准确计算，但完整等价类概率无法估计：

允许保留 Finite-View Marginal Likelihood 作为候选，但必须明确范围。

如果完整支持的 q 无法建立：

不允许宣称完整 ECML 已经实现。

如果有限视图概率质量改善无法转化为合理的生成假设：

STOP。

如果估计器数学正确、计算可行、与已有方法有明确区别：

GO，进入 P106 小规模训练。

如果只有理论可行性，没有可靠数据：

CONDITIONAL GO。

如果数据缺失：

BLOCKED。

**本轮最终目标：判断能否从单条 SLICES 序列的最大似然学习，真正转向周期晶体等价类的边际概率建模。如果数学、估计和计算三方面都成立，ECML 才值得成为下一项 Transformer 算法研究。**