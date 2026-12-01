# P99：PRA 合法端点概率质量校准与融合机制验证
# Legal-Endpoint Probability Mass Calibration for Pointer Reference Attention

## 一、研究目标

项目目录：

`@PROJECT_ROOT@`

当前第一创新点候选：

C2：Dynamic Endpoint Reference and Closure-Budget Constrained Decoding。

当前训练强基线：

K2：Parallel Multi-Token Prediction。

结构生成候选：

PRA：Pointer Reference Attention。

PRA-K2：Pointer Reference Attention + K2。

P98 最终裁决：

CONDITIONAL GO。

PRA 保留为 SLICES 结构化生成贡献，但暂不确定为独立第二算法创新点。

P98 发现：

1. PRA-MLE 相对 MLE，合理唯一结构产出率提高 3.47 pp。
2. PRA-K2 相对 K2，合理唯一结构产出率提高 3.20 pp。
3. PRA 的词表与 Pointer 融合采用经典 Pointer-Generator 概率混合形式。
4. >96 Token 的裸 Pointer Top-1 有一定改善，但最终融合头的预测准确率几乎没有提高。
5. 完整融合 Logits 不齐全。
6. Pointer 与 Vocabulary 的概率质量分配机制尚未充分解释。
7. PRA-K2 推理耗时比 K2 增加17.47%。

本轮不再修改 PRA 的网络结构，不增加 Pointer Head，不增加 Gate，不增加隐藏维度。

**核心假设：PRA 的主要问题可能不在于 Pointer 无法识别正确节点，而在于 Pointer 分布与原始 Vocabulary 分布之间的概率融合不够合理。**

本轮研究：

- 合法端点总概率质量。
- 合法端点条件概率分布。
- Pointer 节点身份概率。
- Pointer/Vocabulary 概率融合。
- 节点身份与 Token ID 映射。
- 不同引用距离下的概率校准。
- 不同候选节点数量下的概率校准。

本轮只做历史数据离线分析。

不训练模型。

不生成新样本。

不运行 GPU Forward。

不修改历史 Checkpoint。

不修改 C2。

不修改 P96 重构后端。

不进行 DFT。

GPU 预算严格为 **0 GPU·h**。

---

# 二、历史实验恢复

首先恢复以下实验目录。

## 2.1 P92：原始 PRA

`experiments/P92_structured_transformer_architecture/`

重点读取：

- PRA 源码。
- Pointer Query。
- Pointer Key/Value。
- Pointer Candidate Mask。
- Pointer Distribution。
- Vocabulary Head。
- Fusion Gate。
- Pointer Memory。
- Node Declaration Position。
- Pointer 训练日志。
- 已保存的 Logits。
- 已保存的 Pointer Scores。
- 已保存的 Gate。
- Checkpoint SHA256。
- `reports/P92_final_decision.md`

## 2.2 P93：PRA-K2 三 Seed

`experiments/P93_pra_k2_synergy_validation/`

恢复：

- Seed 9301。
- Seed 9302。
- Seed 9303。

四个模型臂：

- MLE。
- K2。
- PRA-MLE。
- PRA-K2。

重点读取：

- `reports/P93_protocol.md`
- `reports/P93_generation_results.md`
- `reports/P93_long_range_reference_analysis.md`
- `reports/P93_factorial_interaction_analysis.md`
- `reports/P93_architecture_and_causality_validation.md`

## 2.3 P96：修复后端

`experiments/P96_component_aware_backend_repair/`

只用于确认历史结构评价合同。

不需要重新运行重构。

## 2.4 P97：多目标实验

`experiments/P97_multitarget_pra_k2_validation/`

恢复：

- 四目标条件。
- 三个训练 Seed。
- 原始 Checkpoint。
- 已保存的条件响应结果。
- Pointer 相关历史记录。

## 2.5 P98：创新性审计

`experiments/P98_pra_algorithmic_novelty_audit/`

重点读取：

- `reports/P98_pra_algorithm_source_audit.md`
- `reports/P98_pra_algorithm_equations.md`
- `reports/P98_pra_mechanism_novelty_comparison.md`
- `reports/P98_pointer_functional_analysis.md`
- `reports/P98_compute_value_analysis.md`
- `reports/P98_next_algorithm_recommendation.md`
- `reports/P98_final_decision.md`

尤其核对 P98 已经确认的缺失数据。

不能将缺失的融合 Logits、Gate 或 Pointer Scores 当作已保存数据。

---

# 三、P99-A：历史数据准入审计

这是本轮第一道门。

必须先确认现有数据是否足以进行合法端点概率质量分析。

## A1. 需要的历史数据

优先查找以下数据：

| 数据 | 用途 |
|---|---|
| Vocabulary Logits | 原始词表概率 |
| Pointer Scores | 节点身份打分 |
| Pointer Distribution | Pointer 条件概率 |
| Fusion Gate | 原始融合权重 |
| Fusion Logits | 原始融合结果 |
| Node ID | 节点身份 |
| Declaration Position | 节点声明位置 |
| Endpoint Token | 正确端点 Token |
| C2 Legal Endpoint Set | 当前合法端点集合 |
| Prefix Tokens | 当前已生成前缀 |
| Request ID | 请求配对 |
| Training Seed | 训练独立性 |
| Token Position | 预测位置 |

逐项检查：

1. 数据是否存在。
2. 是否与同一模型、同一请求对应。
3. 是否能够恢复预测位置。
4. 是否能够恢复节点身份。
5. 是否能够恢复当时的合法端点集合。
6. 是否能够恢复正确目标节点。
7. 是否能够与 P93 原始结果对应。

## A2. 数据完整性

对每个文件检查：

- SHA256。
- 模型臂。
- Seed。
- Request ID。
- Token Position。
- 数据版本。
- 保存时间。
- 是否存在截断。
- 是否存在重复记录。

建立统一索引：

`reports/P99_offline_artifact_inventory.csv`

## A3. 准入等级

将数据分成三种情况：

**LEVEL A：完整概率数据**

同时具有：

- Vocabulary Logits。
- Pointer Scores。
- Fusion Gate。
- 节点身份映射。
- 合法端点集合。

允许完整重建原始融合概率，并开展反事实概率质量校准。

**LEVEL B：部分概率数据**

具有：

- Vocabulary Logits。
- Pointer Scores 或 Pointer Distribution。
- 节点身份映射。

但缺少原始融合 Gate 或完整 Fusion Logits。

允许开展固定概率质量的离线反事实实验。

但不得宣称复现了原始 PRA 的实际融合结果。

**LEVEL C：只有预测结果或准确率**

没有足够的原始 Logits/Pointer Scores。

只允许复算历史准确率和可用的统计指标。

不能进行概率质量校准。

如果关键原始数据属于 LEVEL C：

本轮立即停止需要这些数据的部分，标记：

`BLOCKED_INSUFFICIENT_HISTORICAL_LOGITS`

不能通过读取 Checkpoint 在 CPU 上偷偷执行新模型 Forward。

不能启动 GPU 补数据。

不能伪造概率分布。

输出：

`reports/P99_data_admission.md`

`reports/P99_offline_artifact_inventory.csv`

---

# 四、P99-B：建立严格的合法端点概率空间

这是本轮最核心的数学工作。

必须首先准确理解原始 C2 合法端点集合。

在预测位置 t：

\[
\mathcal V_t=
\{v_1,v_2,\ldots,v_n\}
\]

表示当前位置允许使用的合法端点 Token 集合。

它由当前位置之前已经声明的节点决定。

必须使用当时真实可见的节点。

不能使用未来节点。

## B1. Vocabulary Distribution

恢复原始 Vocabulary Logits：

\[
z_t^{\mathrm{vocab}}
\]

得到原始词表概率：

\[
p_{\mathrm{vocab}}(v\mid x_{<t},c)
=
\operatorname{Softmax}(z_t^{\mathrm{vocab}})_v
\]

合法端点总概率质量：

\[
M_t=
\sum_{v\in\mathcal V_t}
p_{\mathrm{vocab}}(v\mid x_{<t},c)
\]

这是本轮重点研究的指标。

它表示：

**原始语言模型分配给当前所有合法端点 Token 的总概率质量。**

注意：

M_t 不等于 Pointer Accuracy。

M_t 也不等于合法端点内部的预测准确率。

必须分别统计。

## B2. 合法端点条件分布

当：

\[
M_t>0
\]

定义：

\[
q_{\mathrm{vocab}}(v\mid\mathcal V_t)
=
\frac{
p_{\mathrm{vocab}}(v)
}{
M_t
}
\]

其中：

\[
v\in\mathcal V_t
\]

这是原始 Vocabulary 在合法端点集合内部的条件概率分布。

它只反映：

在已经分配给合法端点的概率质量中，各个节点 Token 如何排序。

## B3. Pointer Distribution

恢复原始 Pointer Scores：

\[
s_{t,j}
\]

对已经声明的节点身份进行归一化：

\[
p_{\mathrm{ptr}}(j)
=
\operatorname{Softmax}_{j\in\mathcal N_t}(s_{t,j})
\]

其中：

\[
\mathcal N_t=
\{j\mid j\text{ 已在位置 }<t\text{ 声明}\}
\]

必须核查：

- 节点身份。
- 声明位置。
- Pointer Candidate。
- 当前 C2 合法节点。
- 正确目标节点。

## B4. Node ID 到 Endpoint Token 映射

这是必须单独实现的步骤。

Pointer 的输出空间是节点身份：

\[
j\in\mathcal N_t
\]

Vocabulary 的输出空间是 Token ID：

\[
v\in\mathcal V_t
\]

两者不能直接混为一谈。

建立映射：

\[
\phi_t:j\rightarrow v
\]

如果多个 Pointer 槽位映射到同一个 Endpoint Token：

必须聚合对应概率：

\[
q_{\mathrm{ptr}}(v)
=
\sum_{j:\phi_t(j)=v}
p_{\mathrm{ptr}}(j)
\]

然后只保留满足：

\[
v\in\mathcal V_t
\]

的合法端点。

对合法候选重新归一化：

\[
q_{\mathrm{ptr}}(v\mid\mathcal V_t)
=
\frac{
q_{\mathrm{ptr}}(v)
}{
\sum_{u\in\mathcal V_t}q_{\mathrm{ptr}}(u)
}
\]

如果 Pointer Candidate 不覆盖某个合法端点：

该端点的 Pointer 概率为零。

不能通过复制其他节点概率填补。

必须记录 Pointer Coverage：

\[
C_t=
\sum_{v\in\mathcal V_t}q_{\mathrm{ptr}}(v)
\]

在归一化之前的覆盖质量。

如果没有合法 Pointer Candidate：

不进行 Pointer 混合。

回退到 Vocabulary 条件分布，并单独记录。

## B5. 节点身份准确率

必须区分：

- Node Identity Accuracy。
- Endpoint Token Accuracy。

如果正确节点身份与其他候选具有不同 Token ID：

分别统计。

如果出现多个身份映射到同一 Token：

同时报告身份级和 Token 级结果。

不能将 Token 预测正确等同于节点身份预测正确。

输出：

`reports/P99_legal_endpoint_probability_definition.md`

`reports/P99_node_identity_mapping.md`

---

# 五、P99-C：固定合法端点总概率质量

这是本轮核心算法假设。

目标：

**保持原始模型分配给合法端点集合的总概率质量 M_t 不变，只研究合法端点集合内部的概率分配是否可以改善。**

定义 Pointer 混合分布：

\[
q_{\mathrm{mix}}(v)
=
(1-\alpha)q_{\mathrm{vocab}}(v)
+
\alpha q_{\mathrm{ptr}}(v)
\]

其中：

\[
0\leq\alpha\leq1
\]

然后构造完整输出分布：

\[
p_{\mathrm{cal}}(v)=
\begin{cases}
M_tq_{\mathrm{mix}}(v),&v\in\mathcal V_t\\
p_{\mathrm{vocab}}(v),&v\notin\mathcal V_t
\end{cases}
\]

这样可以保证：

\[
\sum_{v\in\mathcal V_t}p_{\mathrm{cal}}(v)=M_t
\]

并且：

\[
\sum_vp_{\mathrm{cal}}(v)=1
\]

这意味着：

- 合法端点总概率质量保持不变。
- 非端点 Token 的概率质量保持不变。
- 只重新分配合法端点内部的概率。

这是本轮要研究的关键机制。

## C1. 对照方法

至少比较：

| 方法 | 说明 |
|---|---|
| Vocab-Conditional | 只使用原始词表条件分布 |
| Pointer-Only | 只使用 Pointer 条件分布 |
| Fixed-Mass Mix 25% | Pointer 权重25% |
| Fixed-Mass Mix 50% | Pointer 权重50% |
| Fixed-Mass Mix 75% | Pointer 权重75% |
| Original PRA Fusion | 原始融合，数据完整时才执行 |

25%、50%、75%是预先指定的敏感性分析点。

不得根据正式测试结果选择最好的 α。

## C2. 原始 PRA Fusion

如果历史 Gate 和 Fusion Logits 完整：

重建原始融合结果。

逐位置比较：

- 原始 Fusion Logits。
- 原始融合概率。
- 原始 Gate。
- 固定质量混合概率。

验证数值误差。

如果缺少 Gate：

Original PRA Fusion 标记 NOT AVAILABLE。

不能假设 Gate 是固定0.5。

不能用固定质量混合冒充原始 PRA。

## C3. 保留质量与重新分配的对照

至少比较：

1. 原始 Vocabulary 完整分布。
2. 合法端点条件分布。
3. 固定合法端点总质量的 Pointer 混合。
4. 原始 PRA 融合（如果可恢复）。

这四种分布必须分别报告。

不能把固定质量混合后的条件准确率当作整个语言模型的自由生成准确率。

输出：

`reports/P99_fixed_mass_mixing.md`

---

# 六、P99-D：合法端点概率质量诊断

本轮必须查明原始 Vocabulary 对合法端点的概率分配情况。

## D1. M_t 分布

分别统计：

- 均值。
- 中位数。
- 标准差。
- P5。
- P25。
- P75。
- P95。
- 最小值。
- 最大值。

比较：

- MLE。
- K2。
- PRA-MLE。
- PRA-K2。

注意：

MLE/K2 没有 Pointer 模块，但可以统计它们的原始 Vocabulary 合法端点总质量。

## D2. 引用距离

沿用 P93/P98 定义：

- 0—32 Token。
- 33—64 Token。
- 65—96 Token。
- 97—128 Token。
- 128 Token 以上。

分别统计：

- M_t。
- Pointer Coverage。
- Vocabulary Top-1。
- Pointer Top-1。
- 固定质量融合 Top-1。
- 最终合法端点准确率。

## D3. 候选节点数量

按照当前前缀中已经声明的节点数量分组。

分析：

- M_t。
- Pointer Entropy。
- Vocabulary Entropy。
- Pointer Coverage。
- Top-1。
- Top-k。

判断：

候选节点数量增加时，原始 Vocabulary 是否将越来越多概率分配给非法或非端点 Token？

Pointer 是否改善合法候选内部的排序？

## D4. U/V 端点分别分析

U 和 V 端点可能具有不同的结构角色。

分别统计：

- U Endpoint。
- V Endpoint。

不能将二者简单合并。

如果历史数据不足以区分：

标记 NOT AVAILABLE。

## D5. 结构复杂度

按照节点数量、边数量和候选节点规模分层。

检查：

M_t 是否随结构复杂度变化。

Pointer 的条件排序是否随结构复杂度退化。

输出：

`reports/P99_legal_mass_distribution.md`

`reports/P99_probability_by_distance.csv`

`reports/P99_probability_by_candidate_count.csv`

---

# 七、P99-E：Pointer 是否真正改善合法端点排序？

这是本轮最重要的性能验证。

重点不是 Pointer 自身 Top-1，而是：

**在固定合法端点总概率质量之后，Pointer 是否改善了合法端点内部的预测排序？**

## E1. Top-k

对每种分布统计：

- Top-1。
- Top-3。
- Top-5。
- Top-10。

包括：

- Vocabulary Conditional。
- Pointer Conditional。
- Fixed-Mass Mix。

如果原始融合 Logits 不完整：

不补算 Original PRA Top-k。

## E2. MRR

计算：

\[
MRR=
\frac{1}{N}\sum_i\frac{1}{rank_i}
\]

分别报告：

- Node Identity MRR。
- Endpoint Token MRR。

## E3. Conditional NLL

计算：

\[
NLL_{\mathrm{endpoint}}
=
-\frac{1}{N}
\sum_i\log q(y_i\mid\mathcal V_i)
\]

分别比较：

- Vocabulary Conditional。
- Pointer Conditional。
- Fixed-Mass Mix。

必须明确这是合法端点条件 NLL，不是完整 Token NLL。

## E4. Calibration

统计：

- Brier Score。
- Expected Calibration Error。
- Reliability Diagram。
- Entropy。
- Top-1 Confidence。

按样本量确定合理的分箱。

不要在样本很少的长距离分组中强行解释 ECE。

## E5. 关键判定

如果：

Pointer Top-1 高于 Vocabulary，但 Fixed-Mass Mix 没有提高：

说明 Pointer 的信息可能没有被合理利用，或其错误概率质量过多。

如果：

Fixed-Mass Mix 提高 Top-k 和 Conditional NLL：

说明 Pointer 可能提供了可利用的条件排序信息。

如果：

只有短距离引用改善：

需要明确其适用范围。

如果：

所有分组都没有改善：

停止当前概率质量校准方向。

输出：

`reports/P99_endpoint_ranking_results.md`

`reports/P99_endpoint_calibration.csv`

---

# 八、P99-F：α 参数选择与独立测试

不能直接在所有历史数据上选择最好的 α，然后又在相同数据上报告收益。

必须防止测试集调参。

## F1. 数据划分

优先按 Request ID 划分：

- Development。
- Held-out Evaluation。

同一个请求产生的所有 Token 位置必须放在同一分区。

不能将同一请求的不同 Token 随机拆入开发集和测试集。

三个训练 Seed 分别保留。

P92 单 Seed 数据仅作为探索性结果。

P93 三 Seed 作为主要确认性数据。

## F2. α 选择

开发集：

比较：

\[
\alpha\in\{0.25,0.50,0.75\}
\]

选择规则在计算前冻结。

例如：

以合法端点 Conditional NLL 为主要选择指标。

若多个 α 表现接近：

选择更小的 Pointer 权重。

不得根据正式测试集选择 α。

## F3. Held-out Evaluation

冻结开发集选定的 α。

在未参与 α 选择的 Request ID 上评价。

报告：

- α。
- Development 指标。
- Held-out 指标。
- 各 Seed 结果。
- 不同引用距离结果。
- 候选节点数量结果。

如果数据量不足以划分独立 Evaluation：

明确标记 EXPLORATORY ONLY。

不能伪造独立验证。

## F4. 多 Seed 统计

三个训练 Seed：

9301、9302、9303。

分别计算每个 Seed 的指标差值。

请求级 Bootstrap 只能作为辅助结果。

Seed 级结果是主要统计依据。

不能把数万个 Token 位置当成独立训练 Seed。

输出：

`reports/P99_alpha_selection_and_validation.md`

---

# 九、P99-G：节点身份与 Pointer 映射的专项分析

这是一个可能比简单概率混合更重要的问题。

SLICES 中：

不同节点可能具有相同元素类型。

但节点身份不同。

Pointer 预测的是 Node ID，而 Vocabulary 预测的是 Endpoint Token。

因此必须核查两个概率空间是否正确对齐。

## G1. Node ID

对每个节点记录：

- Node ID。
- 元素类型。
- 声明位置。
- 对应 Endpoint Token。
- 当前是否已声明。
- 当前是否在 C2 合法集合内。

## G2. 多重映射

如果多个 Pointer 槽位映射到相同 Token：

正确聚合概率。

如果一个节点身份具有多个历史表示：

明确它们是否指向同一个 Node ID。

不能将不同 Node ID 的概率简单合并为一个节点身份概率。

## G3. 身份与 Token 错误分类

分别统计：

1. Token 预测错误。
2. Token 正确但 Node ID 错误。
3. Node ID 正确。
4. Pointer Candidate 缺失。
5. C2 合法集合排除。
6. 节点身份映射错误。

如果历史数据不足以区分：

标记 NOT AVAILABLE。

## G4. 关键问题

判断：

PRA 的收益是否主要来自 Token 层面，而不是 Node Identity 层面？

如果是：

现有 PRA 可能仍然主要属于 Pointer-Generator 的任务适配。

如果 Node Identity 级别具有独立的稳定预测收益：

才值得进一步研究真正的节点身份概率建模。

输出：

`reports/P99_node_identity_probability_analysis.md`

---

# 十、P99-H：不同模型臂的机制比较

必须分别比较：

- MLE。
- K2。
- PRA-MLE。
- PRA-K2。

主要分析：

1. MLE 的合法端点概率质量。
2. K2 的合法端点概率质量。
3. PRA 是否改变 M_t。
4. K2 是否改变 M_t。
5. PRA 是否改善合法端点内部排序。
6. PRA-K2 是否保持这种改善。
7. 不同 Seed 是否具有相同趋势。

需要区分：

### 情况一

PRA 只提高合法端点内部排序。

说明 Pointer 对候选节点选择有帮助，但没有改变模型愿意生成合法端点的概率。

### 情况二

PRA 主要改变 M_t。

说明它可能改变了合法端点整体概率质量，而不是只改善节点身份检索。

### 情况三

PRA 同时改善 M_t 和条件排序。

说明可能存在更广泛的结构生成分布改善。

### 情况四

Pointer 自身指标提高，但融合后没有收益。

说明问题可能位于：

- 概率映射。
- Gate。
- 概率空间。
- 融合权重。
- 候选集合。

但必须依据实际数据确定。

输出：

`reports/P99_model_arm_comparison.md`

---

# 十一、P99-I：算法候选的严格边界

本轮只允许研究固定质量混合机制。

暂时不开发新的复杂算法。

如果离线证据支持，后续才考虑：

**Legal-Endpoint Mass-Preserving Pointer Calibration。**

候选核心思想：

1. 使用原始 Vocabulary 决定合法端点总概率质量。
2. 使用 Pointer 提供节点身份条件排序。
3. 将 Pointer 信息用于合法端点集合内部重新分配。
4. 不改变非端点 Token 的原始概率。
5. 保持 C2 的原始合法集合。
6. 保持自回归因果性。

数学形式：

\[
M_t=
\sum_{v\in\mathcal V_t}p_{\mathrm{vocab}}(v)
\]

\[
q_{\mathrm{mix}}(v)
=
(1-\alpha)q_{\mathrm{vocab}}(v)
+
\alpha q_{\mathrm{ptr}}(v)
\]

\[
p_{\mathrm{new}}(v)=M_tq_{\mathrm{mix}}(v)
\]

这里：

M_t 决定合法端点的总概率预算。

Pointer 只调整合法端点内部的分布。

这是待验证的研究假设，不是已确立的新算法。

## I1. 重要限制

不能因为固定质量混合改善 Teacher-Forced Top-k，就直接认定自由生成会提高。

本轮不生成。

如果离线指标改善：

下一阶段必须通过真实自回归生成验证。

## I2. 算法创新性

还必须核查：

- Pointer-Generator。
- Pointer Networks。
- CopyNet。
- Dynamic Vocabulary。
- Constrained Decoding。
- Conditional Probability Calibration。

如果相同的固定质量机制已经存在：

不能直接宣称原创。

需要进一步研究 SLICES 特有的节点身份、C2 合法集合和动态 Pointer 映射机制。

## I3. STOP 条件

如果：

- Pointer 条件分布没有提高 Endpoint NLL。
- Fixed-Mass Mix 没有提高 Top-k。
- 不同 Seed 方向不一致。
- Node Identity 级别没有独立收益。
- 结果仅仅来自 Token 频率。

则停止该算法方向。

不进入训练。

---

# 十二、P99-J：资源与服务器

服务器：

`compute-2`

使用 CPU。

GPU：

物理 GPU 0、6 不启动本项目任务。

本轮 GPU 预算：

**0 GPU·h。**

启动前：

```bash
hostname
nvidia-smi
lscpu
free -h
df -h
```

允许：

- 读取历史 Logits。
- 读取 Pointer Scores。
- CPU Softmax。
- CPU 概率映射。
- CPU Bootstrap。
- CPU 统计。
- 数学公式核查。
- 源码审计。

禁止：

- GPU Forward。
- GPU 训练。
- 新样本生成。
- 新 CIF 重构。
- ALIGNN/P0 新推理。
- DFT。
- 修改历史 Checkpoint。
- 修改历史 PRA。
- 修改 C2。
- 修改 K2。
- 修改历史评价合同。

如果缺少数据：

标记 BLOCKED。

不能通过加载 Checkpoint 在 CPU 上补算历史 Logits。

不能将未保存的历史概率称为实际观测结果。

---

# 十三、P99-K：交付目录

新建：

`experiments/P99_legal_endpoint_probability_calibration/`

P14—P98 全部历史文件只读。

核心报告：

1. `reports/P99_data_admission.md`
2. `reports/P99_legal_endpoint_probability_definition.md`
3. `reports/P99_node_identity_mapping.md`
4. `reports/P99_fixed_mass_mixing.md`
5. `reports/P99_legal_mass_distribution.md`
6. `reports/P99_endpoint_ranking_results.md`
7. `reports/P99_endpoint_calibration.md`
8. `reports/P99_alpha_selection_and_validation.md`
9. `reports/P99_node_identity_probability_analysis.md`
10. `reports/P99_model_arm_comparison.md`
11. `reports/P99_algorithmic_novelty_assessment.md`
12. `reports/P99_next_stage_recommendation.md`
13. `reports/P99_final_decision.md`

CSV：

- `reports/P99_offline_artifact_inventory.csv`
- `reports/P99_legal_mass_results.csv`
- `reports/P99_pointer_mapping_results.csv`
- `reports/P99_endpoint_ranking_results.csv`
- `reports/P99_distance_stratification.csv`
- `reports/P99_candidate_count_stratification.csv`
- `reports/P99_seed_level_results.csv`
- `reports/P99_alpha_sensitivity.csv`

保存：

- 分析源码。
- 数学公式。
- 原始输入 SHA256。
- 数据映射关系。
- 统计配置。
- CPU 资源账本。
- 输出 SHA256SUMS。

---

# 十四、最终必须提供的结果表

## 表一：数据准入

| 数据 | P92 | P93 | P97 | 是否可用 |
|---|---|---|---|---|
| Vocabulary Logits | | | | |
| Pointer Scores | | | | |
| Pointer Distribution | | | | |
| Fusion Gate | | | | |
| Fusion Logits | | | | |
| Node ID | | | | |
| C2 Legal Set | | | | |

## 表二：合法端点总概率质量

| 方法 | Seed | M_t均值 | P5 | P50 | P95 |
|---|---|---:|---:|---:|---:|
| MLE | | | | | |
| K2 | | | | | |
| PRA-MLE | | | | | |
| PRA-K2 | | | | | |

## 表三：合法端点内部预测能力

| 方法 | Pointer权重α | Top-1 | Top-3 | Top-5 | MRR | Conditional NLL |
|---|---:|---:|---:|---:|---:|---:|
| Vocab Conditional | 0 | | | | | |
| Pointer Conditional | 1 | | | | | |
| Fixed-Mass Mix | 0.25 | | | | | |
| Fixed-Mass Mix | 0.50 | | | | | |
| Fixed-Mass Mix | 0.75 | | | | | |

## 表四：不同引用距离

| 距离 | 样本数 | Vocabulary Top-1 | Pointer Top-1 | Fixed-Mass Top-1 |
|---|---:|---:|---:|---:|
| 0—32 | | | | |
| 33—64 | | | | |
| 65—96 | | | | |
| 97—128 | | | | |
| >128 | | | | |

## 表五：不同候选节点数量

| 候选节点数 | 样本数 | M_t | Pointer Entropy | Pointer Top-1 | Fixed-Mass Top-1 |
|---|---:|---:|---:|---:|---:|
| 小 | | | | | |
| 中 | | | | | |
| 大 | | | | | |

## 表六：算法候选最终决策

| 候选 | 离线收益 | Seed稳定性 | 概率质量保持 | 节点身份收益 | 创新性 | 决策 |
|---|---|---|---|---|---|---|
| 原始PRA | | | | | | |
| Fixed-Mass Mix | | | | | | |
| 改进PRA候选 | | | | | | |

---

# 十五、最终必须回答的20个问题

1. P92/P93是否保存了完整Vocabulary Logits？
2. 是否保存了Pointer Scores？
3. 是否保存了Fusion Gate？
4. 是否能够准确恢复每个位置的C2合法端点集合？
5. M_t在不同模型和Seed之间有什么差异？
6. PRA是否提高了合法端点总概率质量？
7. PRA是否提高了合法端点内部排序？
8. Pointer是否比Vocabulary更擅长预测正确节点身份？
9. Pointer和Vocabulary的候选空间是否正确映射？
10. 固定M_t后Pointer是否仍然有收益？
11. Fixed-Mass Mix是否提高Top-1？
12. Fixed-Mass Mix是否提高Top-k和MRR？
13. Conditional NLL是否下降？
14. 不同引用距离下收益是否一致？
15. 候选节点数量增加是否造成Pointer退化？
16. U/V端点是否存在不同表现？
17. PRA-MLE和PRA-K2是否具有相同趋势？
18. 是否存在不依赖Gate调参的稳定概率质量改进？
19. Fixed-Mass Mix是否值得进入自由生成验证？
20. 是否有充分依据将其发展为第二创新点候选？

---

# 十六、研究纪律

- 不修改P98最终裁决。
- 不修改P92/P93/P97历史文件。
- 不重新训练。
- 不重新生成。
- 不运行GPU Forward。
- 不运行新的ALIGNN/P0。
- 不启动DFT。
- 不修改PRA原始代码。
- 不修改K2。
- 不修改C2。
- 不修改Tokenizer。
- 不修改D20000。
- 不修改形成能目标。
- 不修改共同参考库。
- 不访问未来节点。
- 不访问未来Token。
- 不将Node ID和Token ID混为一谈。
- 不将Pointer Top-1当作融合头准确率。
- 不将条件NLL当作自由生成成功率。
- 不将固定质量混合当作原始PRA融合。
- 不使用正式测试集选择α。
- 不将请求级Bootstrap当作Seed级置信区间。
- 不将代理评价称为真实DFT。
- 不因离线Top-k提升直接宣称生成收益。
- 不虚构缺失Logits。
- 不超过0 GPU·h。
- 所有阴性结果和数据缺失均保留。

---

# 十七、开始执行

现在正式启动P99。

使用：

`compute-2`

CPU模式。

GPU预算：

**0 GPU·h。**

第一阶段：

1. 恢复P92/P93/P97历史概率数据。
2. 核查Vocabulary Logits。
3. 核查Pointer Scores。
4. 核查Fusion Gate。
5. 核查C2合法端点集合。
6. 核查Node ID映射。
7. 输出数据准入裁决。

第二阶段：

只有数据达到LEVEL A或LEVEL B，才继续：

1. 构造Vocabulary Conditional Distribution。
2. 构造Pointer Conditional Distribution。
3. 计算合法端点总概率质量M_t。
4. 实现Node ID到Endpoint Token概率映射。
5. 实现固定质量混合。
6. 比较不同α。
7. 计算Top-k、MRR、Conditional NLL。
8. 进行引用距离和候选数量分层。

第三阶段：

1. 开发集选择α。
2. Held-out Evaluation。
3. 三Seed统计。
4. 检查不同模型臂。
5. 检查U/V差异。
6. 检查Node Identity准确率。

第四阶段：

1. 判断Pointer是否真正改善合法端点内部排序。
2. 判断改善是否独立于合法端点总概率质量。
3. 判断是否值得进入自回归自由生成验证。
4. 评价算法与已有Pointer-Generator的区别。
5. 给出P100研究建议。

如果历史概率数据不足：

立即停止相应分析。

不要通过新Forward补齐。

如果只有部分数据：

完成能够支持的部分，并明确标记缺失范围。

不要将探索性结果包装成确认性结论。

**本轮真正要验证的是：在不增加合法端点总概率预算、不修改C2、不改变模型主干的条件下，Pointer 是否能够更准确地分配节点身份概率。如果答案是肯定的，我们就找到了一个具体且可继续发展的算法改进机制；如果答案是否定的，就应该停止当前PRA概率校准路线。**