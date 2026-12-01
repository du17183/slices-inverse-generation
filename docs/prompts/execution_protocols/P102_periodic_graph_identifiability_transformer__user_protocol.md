# P102：周期晶体结构可识别性建模与 Transformer 创新方向探索

# Periodic Crystal Geometric Identifiability and Constraint-Aware Transformer Research

## 一、研究背景与目标

项目目录：

`@PROJECT_ROOT@`

硕士论文：

《基于深度学习的材料逆向生成》

当前研究成果：

### 第一创新点候选

C2：Dynamic Endpoint Reference and Closure-Budget Constrained Decoding。

解决自回归 SLICES 生成过程中的局部合法性、节点引用和序列闭合问题。

### 当前训练强基线

K2：Parallel Multi-Token Prediction。

### 结构生成增强方法

PRA：Pointer Reference Attention。

目前定位为 L2 级 SLICES 结构化生成任务适配，有三 Seed 的结构生成正向证据，但暂不作为独立算法创新点。

### 已停止的研究路线

- NIAM：P101 自由生成未取得稳定收益，STOP。
- RCRQ：STOP。
- ICRA：STOP。
- PRA-K2：没有证明稳定的多目标属性控制优势。
- FixedCoverage：STOP。
- BSP：STOP。
- 通用 MoE、Attention 和其他架构候选：当前配置未取得足够收益。

不得重新启动这些已停止的实验。

### P96 的关键发现

P96 已完成重构后端工程验收：

- 194 次矩阵维度异常全部复现并修复。
- 199 个合法断连周期图均被识别为参数化结构族。
- 24 条历史成功 CIF 的 SHA256 全部一致。
- 24 条历史失败输入获得明确分类。
- P92/P93 共 8,100 条请求完成统一后端复评。

对于存在 k 个独立分量的部分图，在固定整体原点后，仍可能存在：

\[
3(k-1)
\]

个相对平移自由度。

这些结构不能在缺少独立跨分量几何约束时被强行转换为唯一 CIF。

### P101 的最终结果

NIAM 裸 Pointer 预测收益没有稳定传递到自由生成。

| 方法 | 三 Seed 平均合理唯一率 |
|---|---:|
| K2 | 92.00% |
| Original PRA | 93.20% |
| B0 | 89.07% |
| NIAM | 89.00% |
| 同参数对照 | 88.27% |

NIAM 相对 B0 的合理唯一率差为 -0.07 pp，95% CI 为 [-1.32,+1.18]。

正式停止 NIAM 路线。

---

## 二、本轮真正要解决的问题

本轮研究一个新的计算机算法问题：

**Transformer 在生成 SLICES 时，能否提前理解整个周期晶体图的结构约束是否充分，以及当前生成的结构还有哪些无法确定的几何自由度？**

当前 MatterGPT 主要使用自回归 Token 预测。

C2 进一步保证局部生成约束。

但一个序列即使：

- Token 合法。
- 节点引用合法。
- 周期图通过原生检查。
- 序列成功 EOS。

也不代表它一定能够唯一重构为三维晶体。

P96 已经提供了实际证据。

因此需要研究：

1. 周期图拓扑是否能够预测几何重构的可识别性？
2. 是否可以从 SLICES 前缀增量计算结构约束状态？
3. 能否将全局约束信息编码进 Transformer？
4. 能否在不改变合法数据分布的前提下改善结构生成？
5. 这种方法是否与 C2 具有独立的算法贡献？
6. 能否形成比简单增加 Pointer Head 更有研究深度的第二创新点？

注意：

本轮不能预设断连图一定是不合法晶体。

也不能预设所有结构都必须是唯一可重构的。

多分量、欠定结构可能对应真实存在的结构描述，但当前 SLICES 和重构输入没有提供足够的跨分量几何信息。

必须先确认数据定义和物理含义。

---

# 三、P102-A：历史证据恢复

首先恢复以下实验。

### A1. P73

`experiments/P73_c2_failure_mechanism_audit/`

重点：

- `reports/P73_final_decision.md`
- `reports/P73_per_request_failure_attribution.csv`
- `reports/P73_cpu_verifier_results.md`

### A2. P74

`experiments/P74_disconnected_graph_reconstruction_audit/`

重点：

- `reports/P74_final_decision.md`
- `connectivity/disconnected_145.csv`
- 原始矩阵公式。
- 矩阵秩分析。
- 零空间分析。
- 周期图连通性证明。

### A3. P75

`experiments/P75_component_aware_reconstruction/`

重点：

- `reports/P75_final_decision.md`
- `src/component_reconstructor.py`
- 参数化结构族实现。
- 合成唯一解测试。

### A4. P96

`experiments/P96_component_aware_backend_repair/`

重点：

- `reports/P96_final_decision.md`
- `reports/P96_component_aware_reconstruction.md`
- `reports/P96_disconnected_199_reconstruction.md`
- `reports/P96_matrix_dimension_repair.md`
- `reports/P96_historical_model_re_evaluation.md`
- `reports/P96_backend_regression.md`

恢复：

- 199 个断连周期图。
- 194 个矩阵异常。
- 48 条历史回归。
- 参数化结构族。
- 约束矩阵。
- 矩阵秩。
- 零空间。
- 共同晶胞约束。
- 相对平移自由度。
- CIF 结果。

### A5. C2

恢复 C2 的：

- 原始算法源码。
- 合法 Token 集合。
- 动态端点引用。
- 闭合预算。
- EOS 预留。
- 周期图约束。
- 解码时序。

必须明确 C2 已经解决什么、没有解决什么。

### A6. P93/P101

只用于恢复训练模型和自由生成结果。

不得重新训练。

不得重新生成。

不得重新评价历史代理。

所有历史文件只读。

---

# 四、P102-B：建立严格的几何可识别性定义

这是本轮最重要的理论工作。

不能将连通性、矩阵满秩、几何唯一性和物理合理性混为一谈。

必须分别研究以下概念。

## B1. 周期图连通性

区分：

1. 商图连通性。
2. 无限周期提升图连通性。
3. 分量内部连通性。
4. 分量之间的周期联系。

不得仅根据商图连通分量数量判断无限周期晶体的全部连通性质。

## B2. 约束系统

读取 P96 实际矩阵构造公式。

以真实源码为准，建立：

\[
A(\mathcal G,\mathcal C)x=b
\]

其中：

- \(\mathcal G\)：周期图。
- \(\mathcal C\)：当前已有几何约束。
- \(x\)：待确定的几何变量。
- \(A\)：约束矩阵。
- \(b\)：约束右端项。

如果实际重构器使用非线性约束：

必须单独建立非线性表达：

\[
F(x;\mathcal G,\mathcal C)=0
\]

不能为了方便把所有几何约束强行简化成线性方程。

## B3. 约束矩阵秩

研究：

\[
r=\operatorname{rank}(A)
\]

以及：

\[
d_{\mathrm{null}}
=
n-r
\]

其中 n 是未知变量数量。

必须考虑：

- 整体平移规范自由度。
- 晶胞周期等价。
- 旋转规范自由度（如果适用）。
- 独立分量的相对平移。
- 约束之间的线性依赖。
- 数值精度。

不能直接将矩阵零空间维度当作真实晶体的物理自由度。

需要区分：

1. 数学坐标自由度。
2. 晶格等价自由度。
3. 几何嵌入自由度。
4. 物理结构自由度。

## B4. 局部与全局可识别性

研究：

- Local Identifiability。
- Global Identifiability。
- Geometric Rigidity。
- Periodic Rigidity。
- Constraint Sufficiency。
- Parameter Identifiability。

对于非线性约束，可以研究约束 Jacobian：

\[
J(x)=\frac{\partial F(x)}{\partial x}
\]

在消除规范自由度后，分析：

- Jacobian Rank。
- Nullity。
- Singular Values。
- Condition Number。
- 局部自由度。

特别注意：

Jacobian 在某个解处满秩，只能提供局部可识别性证据，不一定证明全局唯一。

矩阵满秩也不自动证明存在物理合理的唯一晶体。

## B5. 约束充分性分类

建立明确的状态分类：

| 状态 | 含义 |
|---|---|
| FULLY_IDENTIFIABLE | 当前观测模型下约束充分 |
| LOCALLY_IDENTIFIABLE | 局部可识别，但全局唯一性未证明 |
| UNDERDETERMINED | 存在无法消除的自由度 |
| INCONSISTENT | 约束系统无解 |
| ILL_CONDITIONED | 数值条件较差 |
| INSUFFICIENT_OBSERVATION | 当前输入缺少必要几何信息 |
| UNKNOWN | 现有证据无法分类 |

不得将这些状态简单合并为 SUCCESS/FAILURE。

输出：

`reports/P102_identifiability_definition.md`

`reports/P102_constraint_mathematics.md`

---

# 五、P102-C：199 个参数化结构族专项研究

这是本轮最重要的实际数据集。

恢复 P96 中的 199 个断连周期图。

逐个分析：

- 商图连通分量。
- 无限周期提升信息。
- 节点数量。
- 边数量。
- 连通分量数量。
- 周期轴覆盖。
- 共同晶胞。
- 矩阵秩。
- 零空间维度。
- 相对平移自由度。
- 是否有独立跨分量几何约束。

建立：

`reports/P102_disconnected_graph_identifiability.csv`

## C1. 自由度分布

统计：

- 每个图的未知变量数量。
- 约束数量。
- 独立约束数量。
- 秩。
- 零空间维度。
- 消除规范自由度后的剩余自由度。

检查 P74 的：

\[
3(k-1)
\]

是否在这些历史样本上全部成立。

如果不成立，逐条解释原因。

不能机械套用该公式。

## C2. 约束贡献分析

判断哪些边和周期标签对秩有贡献。

对每个图分析：

- 新增边带来的秩变化。
- 周期轴标签带来的秩变化。
- 多重边是否提供独立约束。
- 自环是否提供有效约束。
- 不同分量之间是否存在约束联系。

区分：

- 图结构上的边数量。
- 线性代数上的独立约束数量。
- 实际几何上的独立约束数量。

边数量增加不意味着秩一定增加。

## C3. 参数化结构族

对每个结构族输出：

- 已确定的分量内部形状。
- 共同晶胞。
- 相对平移参数。
- 剩余自由度。
- 约束残差。
- 可识别性状态。

不能随意选取相对平移生成唯一 CIF。

## C4. 反事实约束分析

在数学模拟中，对部分参数化结构族添加独立跨分量距离或坐标锚点。

研究：

- 约束增加多少。
- 秩增加多少。
- 自由度减少多少。
- 是否能够恢复局部可识别性。
- 是否能够证明全局唯一。

这些约束只能用于数学模拟。

不能将合成锚点当作真实观测。

输出：

`reports/P102_199_graph_analysis.md`

---

# 六、P102-D：可识别性是否是有价值的生成目标？

这是最重要的科学问题。

必须验证：

**一个结构是否可识别，是否真的能够预测其重构成功、几何合理性和最终唯一 CIF 产出？**

否则，即使可以计算矩阵秩，也不代表值得将它加入 Transformer。

## D1. 数据集恢复

优先使用：

- P96 的 199 个参数化结构。
- P96 的48条历史回归。
- P92/P93 的8100条请求。
- P101 的7500条自由生成请求。
- 已有 D20000 结构数据。

不同实验轮次必须分别报告。

不能直接合并不同请求作为新的确认性实验。

## D2. 数据对应

对每个结构建立：

- SLICES。
- 周期图。
- CIF（如果存在）。
- 重构状态。
- 可识别性状态。
- 合理性状态。
- StructureMatcher。
- 组成。
- 节点数。
- 边数。
- 训练数据暴露状态。

必须核对同一结构的不同 SLICES 表示，防止数据泄漏。

## D3. 可识别性与重构成功率

统计：

\[
P(\mathrm{UNIQUE\ CIF}\mid\mathrm{IDENTIFIABLE})
\]

\[
P(\mathrm{UNIQUE\ CIF}\mid\mathrm{UNDERDETERMINED})
\]

以及：

\[
P(\mathrm{GEOMETRY\ VALID}\mid\mathrm{IDENTIFIABILITY\ FEATURES})
\]

但不能直接将相关性解释为因果。

需要控制：

- 节点数量。
- 边数量。
- 组成复杂度。
- 图连通性。
- 周期轴覆盖。
- 后端版本。
- 几何优化参数。

## D4. 与简单指标比较

比较可识别性指标是否优于：

- 连通分量数量。
- 节点数量。
- 边数量。
- 周期轴覆盖。
- 图密度。
- 节点平均度。
- 自环数量。

建立 CPU 基线：

- Logistic Regression。
- Random Forest（如已有依赖）。
- Gradient Boosting（如已有依赖）。

使用结构级隔离的训练/验证/测试划分。

不能将同一个结构的等价 SLICES 视图放进不同数据集。

重点回答：

矩阵秩和零空间是否提供了超出简单图统计的独立信息？

## D5. 标签正确性

特别检查：

P96 的参数化结构族并不等于真实晶体不合理。

如果 SLICES 没有编码跨分量几何关系：

应将其视为当前观测模型下不可唯一确定。

不能将其直接标记为负样本。

如果某些历史 CIF 可以提供独立几何信息：

可以研究这些结构在 SLICES 输入下是否仍然不可识别。

但必须区分：

- 输入信息不足。
- 重构器能力不足。
- 模型生成错误。
- 真实物理结构不存在。

输出：

`reports/P102_identifiability_predictive_validity.md`

---

# 七、P102-E：可识别性与 C2 的关系

这是第二创新点必须解决的问题。

C2 已经是第一创新点候选。

不能把 C2 的动态合法集合和闭合预算换一个名称重新包装成第二创新点。

必须建立机制边界。

## E1. C2 已解决的问题

根据真实源码，恢复：

- 局部 Token 合法性。
- 历史节点引用。
- 闭合预算。
- EOS 预留。
- 序列终止。

## E2. 全局可识别性可能解决的问题

研究：

- 最终周期图约束是否充分。
- 约束矩阵是否具有足够秩。
- 还剩多少全局自由度。
- 多分量相对位置是否能够确定。
- 是否存在无法消除的几何欠定。

## E3. 独立性测试

比较：

1. 原始 MLE。
2. MLE + C2。
3. MLE + 可识别性诊断。
4. MLE + C2 + 可识别性诊断。

本轮不实际训练。

只进行数学定义、历史数据分析和机制可行性检查。

重点回答：

- C2 是否已经间接控制了大部分可识别性？
- 可识别性是否需要完整图才能计算？
- 是否能在生成过程中增量计算？
- 当前前缀的不完整性会不会造成误判？
- 可识别性与序列合法性是否具有独立信息？

## E4. 前缀可识别性问题

必须研究：

当前前缀通常尚未包含完整周期图。

因此：

\[
d_{\mathrm{null}}(G_t)
\]

随着新边生成可能发生变化。

当前前缀欠定不代表最终图欠定。

不得在生成早期直接惩罚所有欠定前缀。

需要研究：

- Prefix Constraint State。
- Rank Increment。
- Nullspace Evolution。
- Future Constraint Potential。
- Final Graph Identifiability。

不能使用未来 Token 计算当前决策。

如果需要预测最终可识别性：

必须明确这是模型预测，而不是直接读取未来结构。

输出：

`reports/P102_c2_identifiability_comparison.md`

---

# 八、P102-F：可识别性是否能够形成 Transformer 算法？

这是本轮最重要的计算机创新研究。

只有 D 阶段证明可识别性具有独立预测价值，才允许继续研究具体网络。

预先考虑以下四种候选。

## F1. Constraint-State Transformer

暂定名称：

**CST：Constraint-State Transformer**

核心思想：

在普通 Transformer Hidden State 之外，维护一个随生成前缀更新的全局结构约束状态。

状态可能包含：

- 当前节点数量。
- 当前边数量。
- 连通分量。
- 约束矩阵秩。
- 零空间维度。
- 周期轴约束覆盖。
- 当前结构自由度。

形式：

\[
s_t=
\operatorname{ConstraintState}(G_{<t})
\]

\[
h_t'=
\operatorname{Transformer}(h_t,s_t)
\]

其中：

\[
G_{<t}
\]

只包含当前前缀中已经生成的结构事件。

必须研究：

1. 状态如何增量更新。
2. 是否需要保存完整矩阵。
3. 是否可以使用低维充分统计量。
4. 如何避免 O(T²) 的额外计算。
5. 如何保证严格因果性。
6. 状态是否具有图重标号不变性。
7. 状态是否能够区分拓扑合法性和几何可识别性。

不能只把节点数量和边数量拼接到 Hidden State，就称为新的 Constraint-State Transformer。

必须提出真正有数学含义的状态表示。

## F2. Identifiability-Aware Training Objective

暂定名称：

**IATO：Identifiability-Aware Training Objective**

研究是否可以在原始语言模型训练目标上增加结构可识别性辅助监督：

\[
L=
L_{\mathrm{MLE}}
+
\lambda L_{\mathrm{identifiability}}
\]

但必须先回答：

- 标签如何定义？
- 是否可以从 SLICES 单独计算？
- 是否存在标签不确定性？
- 是否会偏向某些组成或结构规模？
- 是否会惩罚物理上有效但当前输入欠定的结构？
- 是否会让模型只学习避免多分量图？
- 是否与 C2 重复？

不能将所有参数化结构族直接标记为非法。

## F3. Incremental Constraint-Aware Decoding

暂定名称：

**ICD：Incremental Constraint Decoding**

研究生成每条边后，如何增量更新：

\[
A_t,\quad
\operatorname{rank}(A_t),\quad
\operatorname{Nullity}(A_t)
\]

并研究候选结构事件对最终约束充分性的影响。

重点：

- 新增边是否提供独立约束。
- 新增周期标签是否提供独立约束。
- 新增节点是否引入新的自由度。
- 当前候选是否可能增加约束不足。
- 是否存在不影响最终物理结构的冗余边。

必须注意：

不能要求每一步都立即消除所有自由度。

最终结构可能需要后续边补充约束。

如果 C2 已经覆盖全部合法性问题：

必须明确 ICD 的独立贡献在哪里。

## F4. Identifiability Prediction Head

研究一个轻量级辅助 Head：

\[
\hat y_{\mathrm{id}}
=
f_\phi(h_t,s_t)
\]

预测：

- 最终图可识别性。
- 剩余自由度。
- 结构约束充分程度。

但训练时只能使用真实前缀及对应最终标签。

推理时不能访问未来结构。

必须评估：

- 分类准确率。
- 回归误差。
- 校准。
- 不同节点规模泛化。
- 不同组成泛化。

如果只有最终完整图标签：

可以训练辅助预测，但不能将未来真实标签直接输入生成模型。

---

# 九、P102-G：Transformer 相关工作大规模调研

本轮必须进行广泛文献研究。

不能再次局限于 MTP 或 Pointer Network。

至少核查40篇高相关工作。

覆盖以下方向：

### G1. Graph Generative Models

- GraphRNN。
- GraphAF。
- GraphDF。
- GraphGDP。
- Graph Transformer。
- Graphormer。
- GraphGPS。
- GraphGen。
- 其他结构化图生成工作。

重点：

- 自回归图生成。
- 节点和边状态。
- 图级约束。
- 结构合法性。
- 生成时约束状态维护。

### G2. Rigidity Theory and Geometric Identifiability

检索：

- Graph Rigidity。
- Generic Rigidity。
- Periodic Rigidity。
- Crystal Framework Rigidity。
- Global Rigidity。
- Infinitesimal Rigidity。
- Distance Geometry。
- Euclidean Distance Matrix。
- Framework Realization。

重点核查：

- 秩条件。
- Jacobian。
- 零空间。
- 刚性矩阵。
- 周期晶格。
- 全局唯一性。

必须区分已有数学理论与我们可以做的计算机算法创新。

### G3. Constraint-Aware Neural Networks

检索：

- Constraint-Aware Transformer。
- Physics-Informed Transformer。
- Differentiable Constraints。
- Neural Constraint Solving。
- Structured Prediction。
- Neural Combinatorial Optimization。
- Differentiable Optimization Layers。

重点：

如何把全局结构约束嵌入 Transformer。

### G4. Algorithmic State Tracking

检索：

- Neural Algorithmic Reasoning。
- Algorithmic Transformers。
- State-Space Augmented Transformers。
- Graph State Tracking。
- Incremental Constraint Propagation。
- Neural Execution of Graph Algorithms。

重点：

如何让 Transformer 在自回归过程中维护结构状态。

### G5. Crystal Generation

检索：

- MatterGPT。
- MatterGen。
- CrystalFormer。
- CDVAE。
- DiffCSP。
- FlowMM。
- CrystalLLM。
- SLICES。
- 其他晶体生成和结构预测工作。

研究：

- 生成表示。
- 周期边。
- 结构约束。
- 晶胞参数。
- 对称性。
- 几何可识别性。
- 属性条件。

### G6. 文献要求

至少40篇。

每篇记录：

| 论文 | 年份 | 发表情况 | 核心算法 | 网络结构 | 约束机制 | 与P102关系 |
|---|---:|---|---|---|---|---|

必须提供：

- 完整标题。
- 作者。
- 会议或期刊。
- DOI/arXiv。
- 官方项目地址。
- 核心数学机制。
- 与 P102 的区别。
- 是否有公开代码。

使用原始论文和官方项目优先。

不能编造文献。

不能仅凭摘要判断算法机制。

预印本和已发表工作分开标记。

输出：

`reports/P102_literature_review.md`

---

# 十、P102-H：候选创新点筛选

最终最多保留两个候选进入 P103。

每个候选必须通过以下八道门。

| 门槛 | 需要证明什么 |
|---|---|
| H1 数学定义 | 有明确、可计算的结构可识别性定义 |
| H2 数据支持 | 历史数据中确实存在相关问题 |
| H3 独立信息 | 超出节点数、边数和连通性等简单指标 |
| H4 与C2不同 | 不是重复已有动态约束解码 |
| H5 可学习 | 能从训练数据构建可靠监督 |
| H6 可实现 | 能以合理成本嵌入 Transformer |
| H7 可证伪 | 有明确实验对照和 STOP 条件 |
| H8 预期收益 | 有合理理由预期改善自由生成 |

候选打分：

- 算法创新性：25%。
- 证据充分性：20%。
- 实现可行性：15%。
- 预期生成收益：20%。
- 与 C2 的互补性：10%。
- 计算成本：10%。

不得因为某个方向听起来有创新就给高分。

如果所有候选都无法通过准入：

P102 正式 STOP，不启动 P103。

---

# 十一、P102-I：特别检查数据和监督标签是否可靠

这是非常重要的部分。

如果可识别性监督标签本身有问题，那么再复杂的 Transformer 也没有意义。

必须回答：

1. 可识别性是否能够只从 SLICES 计算？
2. 是否需要 CIF 中的真实几何坐标？
3. 是否需要共同晶胞？
4. 是否需要独立跨分量距离？
5. 训练数据中的结构是否全部满足相同的约束定义？
6. 不同结构表示是否具有一致的可识别性？
7. 等价 SLICES 是否得到相同标签？
8. 是否存在同一周期图对应多个合法三维构型？
9. 是否会把真实存在的多晶型误判为不合理？
10. 是否会因为训练集组成分布而产生偏差？

必须区分：

**结构可识别性不是结构物理合理性。**

一个结构可能：

- 物理合理，但当前输入无法唯一确定。
- 约束充分，但几何不合理。
- 图合法，但几何不存在。
- 几何可重构，但形成能不符合目标。

这些标签不能混为一个二分类任务。

如果监督信号需要未来 CIF 坐标：

必须明确标记其属于训练阶段监督信息。

推理阶段不得访问未来 CIF。

如果某项标签只能通过重构器产生：

必须评估其是否受到 P96 后端偏差影响。

不能将后端错误作为监督信号。

输出：

`reports/P102_supervision_validity.md`

---

# 十二、P102-J：CPU 实验与理论验证

本轮只做 CPU。

GPU预算：

**0 GPU·h。**

允许：

- 历史数据恢复。
- 矩阵秩计算。
- 零空间计算。
- Jacobian 分析。
- 图连通性分析。
- 结构级数据统计。
- CPU 机器学习基线。
- 论文检索。
- 源码审计。
- 复杂度分析。

不允许：

- GPU 训练。
- GPU Forward。
- 新模型生成。
- 新 CIF 批量重构。
- ALIGNN/P0 新推理。
- DFT。
- 修改历史 Checkpoint。
- 修改 C2。
- 修改 P96 正式后端。

对于计算量较大的矩阵：

使用共享 CPU。

优先复用 P96 已有矩阵。

没有必要不要重新构建全部历史矩阵。

如果必须复算：

记录 CPU 时间和峰值内存。

不得影响其他服务器任务。

---

# 十三、P102-K：最终交付目录

新建：

`experiments/P102_periodic_graph_identifiability_transformer/`

P14—P101 全部历史文件只读。

建议目录：

```text
P102_periodic_graph_identifiability_transformer/
├── manifests/
│   ├── P102_historical_data_manifest.csv
│   ├── P102_199_graph_manifest.csv
│   └── P102_structure_split_manifest.csv
├── src/
│   ├── identifiability_analysis.py
│   ├── constraint_rank_analysis.py
│   ├── nullspace_analysis.py
│   ├── periodic_graph_analysis.py
│   └── predictive_baselines.py
├── reports/
│   ├── P102_identifiability_definition.md
│   ├── P102_constraint_mathematics.md
│   ├── P102_199_graph_analysis.md
│   ├── P102_identifiability_predictive_validity.md
│   ├── P102_c2_identifiability_comparison.md
│   ├── P102_supervision_validity.md
│   ├── P102_literature_review.md
│   ├── P102_candidate_algorithm_designs.md
│   ├── P102_novelty_assessment.md
│   ├── P102_compute_feasibility.md
│   ├── P102_next_stage_recommendation.md
│   └── P102_final_decision.md
├── data/
├── logs/
├── figures/
└── SHA256SUMS
```

数据文件：

- `P102_disconnected_graph_identifiability.csv`
- `P102_constraint_rank_results.csv`
- `P102_nullspace_results.csv`
- `P102_predictive_validity.csv`
- `P102_baseline_comparison.csv`
- `P102_literature_catalog.csv`
- `P102_candidate_ranking.csv`

保存：

- 原始输入 SHA256。
- P96 源码版本。
- 分析脚本。
- 数据划分。
- 统计配置。
- CPU 资源账本。
- 输出 SHA256SUMS。

---

# 十四、最终必须提供的汇总表

## 表一：199个参数化结构族

| 指标 | 数量或统计 |
|---|---:|
| 图数量 | 199 |
| 不同分量数量分布 | |
| 平均节点数量 | |
| 平均边数量 | |
| 平均约束秩 | |
| 平均零空间维度 | |
| 消除规范自由度后的剩余自由度 | |
| 有独立跨分量约束的图 | |
| 完全欠定的图 | |
| 数值病态的图 | |

## 表二：可识别性预测能力

| 特征 | AUROC | AUPRC | F1 | 相对简单基线的增益 |
|---|---:|---:|---:|---:|
| 连通分量数量 | | | | |
| 节点/边数量 | | | | |
| 周期轴覆盖 | | | | |
| 矩阵秩 | | | | |
| 零空间维度 | | | | |
| 联合约束特征 | | | | |

如果标签无法可靠定义，不得强行计算 AUROC。

## 表三：C2 与全局可识别性

| 机制 | 局部合法性 | 序列闭合 | 全局拓扑 | 几何约束充分性 |
|---|---|---|---|---|
| MLE | | | | |
| C2 | | | | |
| 可识别性诊断 | | | | |
| C2 + 可识别性 | | | | |

## 表四：候选算法

| 候选 | 数学定义 | 历史数据支持 | 独立于C2 | 可学习性 | 预期收益 | 决策 |
|---|---|---|---|---|---|---|
| CST | | | | | | |
| IATO | | | | | | |
| ICD | | | | | | |
| Identifiability Head | | | | | | |

## 表五：最终第二创新点候选

| 方向 | 创新性 | 实验依据 | 实现成本 | 与C2互补性 | 综合评分 | 决策 |
|---|---|---|---|---|---|---|
| Constraint-State Transformer | | | | | | |
| Identifiability-Aware Objective | | | | | | |
| Incremental Constraint Decoding | | | | | | |
| 其他发现 | | | | | | |

---

# 十五、最终必须回答的20个问题

1. P96 的199个参数化结构族究竟存在什么自由度？
2. 3(k-1) 相对平移自由度在什么条件下成立？
3. 商图连通性和无限周期提升连通性有什么区别？
4. 当前矩阵秩是否足以判断结构可识别性？
5. 是否需要非线性 Jacobian 和周期刚性分析？
6. 如何区分规范自由度和真正的几何自由度？
7. 可识别性是否能够仅从 SLICES 计算？
8. 可识别性与重构成功率之间是否存在独立预测关系？
9. 可识别性是否提供了超过简单图统计的额外信息？
10. 参数化结构族是否应该被当作训练负样本？
11. C2 是否已经解决了部分全局结构约束问题？
12. C2 与几何可识别性是否具有独立机制？
13. 是否能够在自回归生成中增量维护约束状态？
14. 当前前缀欠定是否会被未来合法边消除？
15. CST 是否有明确的数学和计算优势？
16. IATO 是否具有可靠的监督标签？
17. ICD 是否会与 C2 重复？
18. 哪个方向最值得进入 P103？
19. 该方向能否形成计算机算法层面的独立创新？
20. 是否应该继续可识别性方向，还是重新搜索其他 Transformer 架构？

---

# 十六、研究纪律

- 不修改 P96 的数学结论。
- 不修改 P101 的 STOP 裁决。
- 不重新启动 NIAM。
- 不重新启动 RCRQ。
- 不重新启动 ICRA。
- 不修改 C2。
- 不修改 K2。
- 不修改 PRA。
- 不修改历史 Checkpoint。
- 不修改 Tokenizer。
- 不修改训练数据。
- 不修改形成能目标。
- 不修改共同参考库。
- 不使用未来 Token。
- 不使用未来 CIF 坐标作为推理信息。
- 不把参数化结构族直接标记为非法晶体。
- 不把连通性等同于几何唯一性。
- 不把矩阵满秩等同于全局唯一性。
- 不把局部可识别性等同于物理合理性。
- 不将后端缺陷作为训练负标签。
- 不将请求级统计当作训练 Seed 级统计。
- 不虚构论文。
- 不将已有理论换一个名称当作算法创新。
- 不启动 GPU。
- 不启动 DFT。
- 不重新训练。
- 不进行新生成。
- 不超过0 GPU·h。
- 保留全部阴性结果。
- 所有结论必须能够追溯到数学推导、原始数据和源码。

---

# 十七、开始执行

现在正式启动 P102。

本轮严格使用 CPU。

GPU预算：

**0 GPU·h。**

第一阶段：理论恢复。

1. 恢复 P96 实际矩阵公式。
2. 恢复199个参数化结构族。
3. 推导约束矩阵秩和零空间。
4. 区分规范自由度和物理自由度。
5. 建立严格可识别性定义。

第二阶段：数据验证。

1. 分析199个断连周期图。
2. 复核历史正常结构。
3. 复核历史唯一 CIF。
4. 建立可识别性与重构结果的数据对应。
5. 控制节点数量、边数量、组成和周期轴覆盖。
6. 检查可识别性是否提供独立预测价值。

第三阶段：算法探索。

1. 分析 C2 已经解决的问题。
2. 分析全局可识别性与局部约束的差异。
3. 研究 Constraint-State Transformer。
4. 研究 Identifiability-Aware Objective。
5. 研究 Incremental Constraint Decoding。
6. 研究轻量 Identifiability Prediction Head。
7. 完成至少40篇相关论文的核查。

第四阶段：创新点决策。

1. 判断监督标签是否可靠。
2. 判断是否存在独立于 C2 的算法机制。
3. 判断能否嵌入 Transformer。
4. 估计训练和推理成本。
5. 最多保留两个候选进入 P103。
6. 给出明确 GO、CONDITIONAL GO、STOP 或 INCONCLUSIVE 裁决。

如果可识别性无法从当前输入中可靠定义：

停止该路线。

如果只能预测后端重构成功率，但不能预测真实结构合理性：

必须将贡献限制为重构可识别性建模，不得宣称物理合理性提升。

如果该指标与连通分量数量、边数量等简单特征没有独立差异：

不值得专门设计新的 Transformer。

如果 C2 已经覆盖大部分可识别性约束：

停止重复开发。

如果发现真正独立、可学习、具有实际生成收益潜力的机制：

再进入 P103。

**本轮最终目标不是强行创造一个新架构，而是判断周期晶体的几何可识别性是否能够成为一种新的、可学习的全局结构信息，并将其转化为具有独立算法贡献的 Transformer 机制。**