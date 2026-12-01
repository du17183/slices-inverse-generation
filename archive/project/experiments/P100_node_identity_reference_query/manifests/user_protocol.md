# P100：节点身份表示与角色条件引用查询机制研究
# Node Identity Representation and Role-Conditioned Reference Query for SLICES

## 一、研究目标

项目：

`@PROJECT_ROOT@`

硕士论文：

《基于深度学习的材料逆向生成》

第一创新点候选：

C2：Dynamic Endpoint Reference and Closure-Budget Constrained Decoding。

训练强基线：

K2：Parallel Multi-Token Prediction。

结构化生成方法：

PRA：Pointer Reference Attention。

PRA-K2：PRA + K2。

P98 将 PRA 定位为 L2 任务适配。

P99 因缺少原始 Vocabulary Logits，裁决为：

`LEVEL C — BLOCKED_INSUFFICIENT_HISTORICAL_LOGITS`。

P99 已经确认：

| 指标 | PRA-MLE | PRA-K2 |
|---|---:|---:|
| 原词表合法质量相对无PRA基线 | +0.170 pp | +0.261 pp |
| Vocabulary 条件 NLL | 1.324 | 1.351 |
| Pointer 条件 NLL | 2.842 | 2.852 |

三个 Seed 上，裸 Pointer 的 NLL 均明显高于 Vocabulary 条件 NLL。

当前尚未确定：

1. Pointer 是否具有与 Vocabulary 互补的信息。
2. 历史节点 Hidden State 是否具有足够的身份区分能力。
3. Pointer Query 是否能够有效识别当前需要引用的节点。
4. U/V 端点是否需要不同的查询表示。
5. 节点数量和引用距离是否影响 Pointer 检索。
6. Pointer 的结构生成收益究竟来自节点身份建模，还是其他概率分布变化。

**本轮研究目标：从节点表示和查询机制入手，找到 PRA 的真实能力瓶颈，并验证一种针对 SLICES 节点引用关系的可学习表示机制。**

本轮不训练完整 MatterGPT。

不重新训练 K2。

不重新训练 Backbone。

不进行自由生成。

不运行 ALIGNN/P0。

不进行 DFT。

允许：

- 冻结 Backbone 的定向 GPU Forward。
- 精确采集原始 Vocabulary Logits。
- 精确采集 Pointer Scores。
- 小规模 Pointer 子模块训练。
- CPU 离线概率分析。

最终裁决：

- GO：找到稳定改善节点身份预测的机制，值得进入自由生成验证。
- CONDITIONAL GO：存在局部收益，但需要补充实验。
- STOP：没有发现独立有效的节点身份或查询机制。
- BLOCKED：缺少可靠数据或工程条件。

---

# 二、历史实验恢复

首先恢复以下实验。

## 2.1 P92

目录：

`experiments/P92_structured_transformer_architecture/`

读取：

- PRA 源码。
- Pointer Query。
- Pointer Key/Value。
- Pointer Candidate Mask。
- Pointer Distribution。
- Vocabulary Head。
- Fusion Gate。
- Pointer Memory。
- Node Declaration Position。
- Checkpoint。
- 训练日志。
- 预测日志。

## 2.2 P93

目录：

`experiments/P93_pra_k2_synergy_validation/`

恢复三个训练 Seed：

- 9301。
- 9302。
- 9303。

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

## 2.3 P96

目录：

`experiments/P96_component_aware_backend_repair/`

只恢复重构后端版本和历史结构评价合同。

不重新运行重构。

## 2.4 P97

目录：

`experiments/P97_multitarget_pra_k2_validation/`

恢复多目标条件输入和三个 Seed 的 Checkpoint。

## 2.5 P98

目录：

`experiments/P98_pra_algorithmic_novelty_audit/`

重点读取：

- `reports/P98_pra_algorithm_source_audit.md`
- `reports/P98_pra_algorithm_equations.md`
- `reports/P98_pointer_functional_analysis.md`
- `reports/P98_compute_value_analysis.md`
- `reports/P98_algorithmic_novelty_assessment.md`
- `reports/P98_final_decision.md`

## 2.6 P99

目录：

`experiments/P99_legal_endpoint_probability_calibration/`

重点读取：

- `reports/P99_data_admission.md`
- `reports/P99_fixed_mass_mixing.md`
- `reports/P99_legal_mass_distribution.md`
- `reports/P99_endpoint_ranking_results.md`
- `reports/P99_node_identity_mapping.md`
- `reports/P99_final_decision.md`

必须明确 P99 的实际数据边界。

不能将 P99 没有保存的 Vocabulary Logits 当成已有数据。

---

# 三、P100-A：首先审计 C2 的概率归一化行为

这是本轮必须优先完成的理论检查。

P99 研究了合法端点的原始概率质量：

\[
M_t=\sum_{v\in\mathcal V_t}p_{\mathrm{vocab}}(v)
\]

但有一个重要问题：

如果 C2 在端点位置将所有非法 Token Mask 掉，并对剩余合法 Token 重新 Softmax，那么：

\[
p_{\mathrm{C2}}(v)
=
\frac{p_{\mathrm{vocab}}(v)}
{\sum_{u\in\mathcal V_t}p_{\mathrm{vocab}}(u)}
\]

也就是：

\[
p_{\mathrm{C2}}(v)
=
q_{\mathrm{vocab}}(v\mid\mathcal V_t)
\]

此时原始合法端点总概率质量 \(M_t\) 会被归一化抵消。

因此：

**固定合法端点总概率质量不一定能够改变 C2 最终的端点选择。**

必须读取真实 C2 源码，确定：

1. C2 在哪个阶段执行。
2. Pointer/Vocabulary Fusion 在哪个阶段执行。
3. 是否先融合再 Mask。
4. 是否先 Mask 再融合。
5. Mask 后是否重新归一化。
6. 温度在什么阶段应用。
7. Top-k/Top-p 在什么阶段应用。
8. 是否存在多个 Token 角色同时合法的情况。

建立完整概率流：

`Vocabulary Logits → Pointer Fusion → C2 Mask → Renormalization → Temperature/Sampling`

实际顺序以源码为准。

如果合法端点总质量在 C2 之后完全抵消：

将 \(M_t\) 保留为诊断指标，不再把保持 \(M_t\) 作为生成算法收益假设。

本轮重点转向：

**合法节点集合内部的概率排序和节点身份预测。**

输出：

`reports/P100_c2_probability_flow_audit.md`

---

# 四、P100-B：建立原始概率数据采集能力

这是 P99 阻塞的直接解决方案。

允许使用冻结 P93 Checkpoint 执行有限 GPU Forward。

但是只采集必要的数据，不保存完整的大型 Logits 张量。

## B1. 模型范围

优先使用：

- PRA-MLE。
- PRA-K2。

同时使用：

- MLE。
- K2。

作为 Vocabulary 预测基线。

三个训练 Seed：

9301、9302、9303。

必须核验：

- Checkpoint SHA256。
- Tokenizer。
- 模型配置。
- 属性条件归一化。
- Pointer 配置。
- K2 配置。

不得修改任何历史权重。

## B2. 数据范围

优先使用 D20000 中没有参与训练和 Checkpoint 选择的独立测试结构。

必须核实原始数据划分。

禁止：

- 将训练样本伪装成独立测试。
- 将验证集和测试集混合。
- 使用生成模型自己的输出代替真实序列端点标签。
- 根据正式结果选择样本。

采用 Teacher-Forced Prefix：

\[
x_{<t}\rightarrow x_t
\]

只在当前真实前缀已经声明目标节点的位置进行预测。

必须通过原始 Parser 恢复：

- Node ID。
- Declaration Position。
- Endpoint Token。
- U/V 角色。
- C2 合法集合。
- 正确引用节点。

如果没有未参与训练和选步的独立测试数据：

标记 `BLOCKED_NO_CLEAN_HELDOUT`。

不能通过重新切分已经训练过的数据制造独立测试集。

## B3. 样本分层

使用相同 Request ID 和相同 Token Position 对齐所有模型。

按照以下维度分层：

### 引用距离

- 0—32 Token。
- 33—64 Token。
- 65—96 Token。
- 97—128 Token。
- 128 Token 以上。

### 候选节点数量

- 少量候选。
- 中等候选。
- 大量候选。

具体分界根据真实数据分布冻结。

### 节点类型

- 不同元素类型。
- 相同元素类型的多个不同节点。
- 被多条边反复引用的节点。
- 声明位置较早的节点。
- 声明位置较晚的节点。

### 结构角色

- U Endpoint。
- V Endpoint。

不能只统计整体准确率。

## B4. 原始 Vocabulary Logits 采集

对每个预测位置，取得：

\[
z_t^{\mathrm{vocab}}\in\mathbb R^{|\mathcal V|}
\]

但不必保存完整词表 Logits。

需要保存：

1. 当前全部合法端点 Token 对应的原始 Logits。
2. 全词表 LogSumExp。
3. 合法端点 LogSumExp。
4. 当前 Temperature。
5. C2 Mask 前的原始 Logits 信息。

合法端点总概率质量：

\[
M_t=
\exp\left(
\operatorname{LSE}(z_{\mathcal V_t})
-
\operatorname{LSE}(z_{\mathrm{all}})
\right)
\]

实现要求：

- 使用精确的 Chunked Vocabulary Projection 或等价计算。
- 必须保留原始输出层权重、Bias 和模型实际缩放。
- 必须正确处理 Tied Embedding。
- 不得近似计算全词表 LogSumExp。
- 不得只计算 Top-k 后假装得到完整概率质量。

使用随机抽样位置与完整 Vocabulary Logits 进行数值一致性测试。

验证：

- 全词表 LogSumExp。
- 合法端点 LogSumExp。
- 合法端点总质量。
- 条件概率分布。

数值误差必须满足冻结的精度合同。

## B5. Pointer 数据采集

同时保存：

- 原始 Pointer Scores。
- Pointer Distribution。
- Pointer Candidate。
- Node ID。
- Declaration Position。
- Pointer Gate。
- Pointer/Vocabulary 映射。
- 当前 Prefix。
- 当前 Edge Context。

不能只保存 Pointer Top-1。

## B6. Hidden State 采集

为后续小模块研究，保存必要的：

- 当前 Query Hidden State。
- 历史节点 Declaration Hidden State。
- 当前边上下文表示。
- U/V 角色。
- 节点元素类型。
- 声明位置。

优先只保存必要位置和候选节点的 Hidden States。

记录精度：

- FP32。
- FP16/BF16（如果使用）。

不得将压缩后的 Hidden State 与原始 FP32 结果混为一谈。

输出：

`reports/P100_raw_probability_capture.md`

`reports/P100_probability_manifest.csv`

---

# 五、P100-C：Node Identity Representation 机制研究

这是本轮第一个算法候选。

## C1. 当前 PRA 的潜在问题

目前 PRA 直接读取历史节点声明位置的 Hidden State。

但是：

普通 Transformer Hidden State 的训练目标主要是预测下一个 Token。

它不一定天然具备稳定的节点身份表示能力。

特别是：

同一种元素可能声明多个不同节点。

例如：

- Na 节点 0。
- Na 节点 1。
- Na 节点 2。

它们具有相同元素类型，但在晶体结构中是不同的节点身份。

模型必须区分：

元素语义和节点身份。

## C2. 设计候选

研究：

**Node Identity-Aware Memory，NIAM。**

暂定公式：

\[
m_j=
\operatorname{LN}
\left(
W_hh_{d_j}
+
E_{\mathrm{elem}}(e_j)
+
E_{\mathrm{decl}}(d_j)
\right)
\]

其中：

- \(h_{d_j}\)：节点声明位置 Hidden State。
- \(e_j\)：元素类型。
- \(d_j\)：声明位置或相对位置。
- \(m_j\)：节点身份记忆表示。

节点身份通过序列内部独立 Memory Slot 表示。

特别注意：

不能把一个跨晶体固定的 Node ID Embedding 直接作为节点身份。

因为不同晶体的 Node ID 是局部编号。

必须保持：

- 同元素不同节点具有独立 Slot。
- 同一节点多次被引用时保持同一 Slot。
- 不同序列的 Node ID 不发生跨样本身份混淆。
- Pointer 只能访问已经声明的节点。

## C3. 对照

比较：

1. Original PRA。
2. PRA + Element Feature。
3. PRA + Declaration Position Feature。
4. PRA + Node Identity Memory。
5. Parameter-Matched Control。

Parameter-Matched Control 必须具有相近的新增参数量，但不引入显式节点身份信息。

目的：

排除仅仅因为增加参数量导致收益的可能。

## C4. 机制指标

统计：

- Node Identity Top-1。
- Node Identity Top-3。
- Node Identity MRR。
- Endpoint Token Top-1。
- Endpoint Token Top-3。
- Node Identity NLL。
- 同元素不同节点的区分准确率。
- 同一节点多次引用的一致性。
- Pointer Entropy。

不能仅用 Token Accuracy 代替 Node Identity Accuracy。

输出：

`reports/P100_node_identity_mechanism.md`

---

# 六、P100-D：Role-Conditioned Reference Query

这是第二个算法候选。

## D1. 当前问题

U/V 端点在结构事件中承担不同角色。

普通 PRA 可能使用同一种 Query 投影处理所有端点。

这可能造成：

- 不同端点角色的查询需求混合。
- 当前边上下文利用不足。
- 不同候选节点规模下的查询行为不稳定。

## D2. 候选设计

暂定名称：

**Role-Conditioned Reference Query，RCRQ。**

定义：

\[
q_t=
W_q
\left[
h_t;
E_{\mathrm{role}}(r_t);
h_{\mathrm{edge},t}
\right]
\]

其中：

- \(h_t\)：当前端点预测 Hidden State。
- \(r_t\)：U/V 角色。
- \(h_{\mathrm{edge},t}\)：当前前缀中已经可见的边上下文。

Pointer Score：

\[
s_{t,j}
=
\frac{q_t^\top k_j}{\sqrt d}
\]

Pointer Distribution：

\[
p_{\mathrm{ptr}}(j)
=
\operatorname{Softmax}_{j\in\mathcal N_t}(s_{t,j})
\]

## D3. 因果性

只能使用：

- 当前前缀 Hidden State。
- 已经出现的 U/V 角色。
- 当前已生成的边上下文。
- 已经声明的节点 Memory。

禁止：

- 未来 V Endpoint。
- 未来周期标签。
- 未来边事件。
- 完整目标 CIF。
- 未来结构统计。

必须分别验证 U/V 的候选集合和 Pointer 分布。

## D4. 对照

比较：

1. Original PRA。
2. PRA + Role Embedding。
3. PRA + Edge Context。
4. PRA + Role + Edge Context。
5. Parameter-Matched Control。

输出：

`reports/P100_role_conditioned_query.md`

---

# 七、P100-E：Node Identity 与 Query 联合机制

如果 C 和 D 单独表现出正向信号，再测试联合方案。

暂定名称：

**Identity-Conditioned Reference Attention，ICRA。**

核心结构：

\[
m_j=\operatorname{NodeMemory}(h_{d_j},e_j,d_j)
\]

\[
q_t=\operatorname{RoleQuery}(h_t,r_t,h_{\mathrm{edge},t})
\]

\[
s_{t,j}=
\frac{q_t^\top W_km_j}{\sqrt d}
\]

\[
p_{\mathrm{ptr}}(j)=
\operatorname{Softmax}_{j\in\mathcal N_t}(s_{t,j})
\]

这里：

- Node Memory 负责区分历史节点身份。
- Role Query 负责表达当前端点的引用需求。
- Pointer 负责选择已经声明的节点。

必须与：

- Original PRA。
- NIAM。
- RCRQ。
- ICRA。
- Parameter-Matched Control。

进行比较。

不能因为 ICRA 参数最多就默认它最好。

如果 NIAM 和 RCRQ 单独均没有收益：

不得直接训练 ICRA。

---

# 八、P100-F：固定 Backbone 的小规模机制训练

这是本轮允许的唯一训练任务。

不训练完整 MatterGPT。

冻结：

- Transformer Backbone。
- Token Embedding。
- 原始 Vocabulary Head。
- 原始属性条件模块。
- K2 主干（如果使用 PRA-K2 Checkpoint）。

只训练：

- Pointer Query。
- Pointer Key。
- Node Identity Memory 新增参数。
- Role Query 新增参数。
- 必要的融合参数。

## F1. 基础模型

优先使用 PRA-MLE 的三个 P93 Checkpoint：

- Seed 9301。
- Seed 9302。
- Seed 9303。

先在 PRA-MLE 上研究机制。

如果机制有效，再考虑迁移到 PRA-K2。

本轮不需要对 MLE、K2 全部重新训练。

## F2. 实验组

| 实验 | 机制 |
|---|---|
| B0 | Original PRA Pointer Recalibration |
| B1 | Node Identity Memory |
| B2 | Role-Conditioned Query |
| B3 | Node Identity + Role Query |
| B4 | Parameter-Matched Control |

所有实验：

- 使用相同 D20000 训练划分。
- 使用相同有效端点样本。
- 使用相同训练 Token。
- 使用相同训练步数。
- 使用相同优化器。
- 使用相同学习率。
- 使用相同 Batch Size。
- 使用相同 Loss Normalization。

冻结 Backbone。

只训练 Pointer 子模块。

## F3. 训练数据划分

必须按 Material ID/Structure ID 划分。

确保：

- 训练结构。
- 开发结构。
- 独立测试结构。

不发生结构级泄漏。

同一个晶体的不同 SLICES 等价视图不能同时进入训练和测试。

不能将同一个请求的不同 Token 位置随机拆入不同分区。

## F4. 训练目标

主要任务：

\[
L_{\mathrm{pointer}}
=
-\log p_{\mathrm{ptr}}(j^*\mid x_{<t})
\]

其中 \(j^*\) 是正确 Node ID。

辅助评价：

\[
L_{\mathrm{endpoint}}
=
-\log q_{\mathrm{vocab}}(v^*\mid\mathcal V_t)
\]

如果需要训练融合参数，必须在开发集冻结其选择规则。

不能根据独立测试集调节融合权重。

如果新增身份一致性损失：

必须单独报告。

不能将它与 Pointer Cross Entropy 混为一个不可解释的总损失。

## F5. 训练预算

每个实验 Seed、每个实验臂：

最多1000次 Pointer 子模块更新。

允许开发集提前停止。

不能使用正式测试集选步。

所有实验臂必须采用统一训练预算。

如果预算不足：

在开始正式训练前统一降低所有实验臂的更新次数。

不得只保留表现最好的实验臂。

## F6. 独立验证

冻结训练后的 Pointer 子模块。

在未参与训练的独立结构上测试。

报告：

- Seed 9301。
- Seed 9302。
- Seed 9303。

每个 Seed 分别报告原始 PRA 和改进 PRA 的差值。

输出：

`reports/P100_frozen_backbone_training.md`

---

# 九、P100-G：概率质量与排序分析

本轮必须完成 P99 未完成的关键分析。

## G1. Vocabulary 条件分布

对原始 Vocabulary Logits：

\[
q_{\mathrm{vocab}}(v\mid\mathcal V_t)
=
\frac{p_{\mathrm{vocab}}(v)}
{\sum_{u\in\mathcal V_t}p_{\mathrm{vocab}}(u)}
\]

## G2. Pointer 条件分布

将 Node ID 概率映射到 Endpoint Token。

如果多个节点映射到相同 Token：

先聚合概率，再在合法 Token 集合内归一化。

分别报告：

- Node Identity Distribution。
- Endpoint Token Distribution。

## G3. 固定质量混合

在开发集比较：

\[
q_{\mathrm{mix}}
=
(1-\alpha)q_{\mathrm{vocab}}
+
\alpha q_{\mathrm{ptr}}
\]

候选：

\[
\alpha\in\{0.25,0.50,0.75\}
\]

选择规则必须在独立测试前冻结。

如果 C2 在端点位置只允许合法端点，并且 Mask 后重新归一化：

必须说明：

绝对合法概率质量 \(M_t\) 不会影响合法端点之间的排序。

因此本轮主要验证：

合法端点条件分布是否得到改善。

不能将固定质量混合称为已经改善了整个语言模型的生成分布。

## G4. 评价指标

- Node Identity Top-1。
- Node Identity Top-3。
- Endpoint Token Top-1。
- Endpoint Token Top-3。
- Endpoint Token Top-5。
- MRR。
- Node Identity NLL。
- Endpoint Conditional NLL。
- Brier Score。
- ECE。
- Pointer Entropy。
- Pointer Coverage。
- M_t。

如果没有完整 Fusion Gate：

不得声称复现了原始 PRA Fusion。

输出：

`reports/P100_probability_ranking_analysis.md`

---

# 十、P100-H：机制分层评价

所有主要结果必须按照以下维度分层。

## H1. 引用距离

- 0—32 Token。
- 33—64 Token。
- 65—96 Token。
- 97—128 Token。
- 128 Token 以上。

## H2. 候选节点数量

按照实际节点数量分组。

检查：

- Pointer Entropy。
- Top-1。
- Top-k。
- NLL。
- 错误率。

## H3. 元素类型

特别关注：

同一晶体中多个节点具有相同元素类型的情况。

检查：

- 节点身份准确率。
- Token 准确率。
- 同元素节点混淆率。

## H4. U/V 角色

分别报告：

- U Endpoint。
- V Endpoint。

检查不同角色是否需要不同 Query。

## H5. 节点声明位置

比较：

- 早期声明节点。
- 中期声明节点。
- 后期声明节点。

检查历史节点表示是否随着序列距离增加而退化。

输出：

`reports/P100_stratified_mechanism_analysis.md`

---

# 十一、P100-I：通过标准

本轮不使用固定3个百分点门槛。

机制训练的准入主要依据：

1. 三个 Seed 是否方向一致。
2. 独立测试集是否改善。
3. Node Identity NLL 是否下降。
4. Node Identity Top-1/Top-3 是否改善。
5. Endpoint Token 排序是否同步改善。
6. Parameter-Matched Control 是否没有同等收益。
7. 额外参数量是否合理。
8. 计算成本是否可接受。

特别注意：

如果 Node Identity Accuracy 提高，但 Endpoint Token Accuracy 不提高：

说明节点身份预测收益没有传递到实际 Token 输出。

如果 Endpoint Token Accuracy 提高，但 Node Identity Accuracy 不提高：

需要检查收益是否只是词表 Token 排序变化。

如果 Pointer NLL 下降，但自由生成尚未验证：

只能认为机制有正向信号，不能宣布材料生成性能提升。

## 最终准入

### GO

三个 Seed 的独立测试均出现一致改善，且身份预测与端点 Token 预测至少一项具有稳定正向收益，Parameter-Matched Control 无法解释该收益。

进入 P101 自由生成验证。

### CONDITIONAL GO

只在部分引用距离或结构类型上有收益。

进入针对性小规模改进。

### STOP

所有改进均无法超过 Original PRA 或 Parameter-Matched Control。

停止当前 Node Identity/Query 路线。

### BLOCKED

缺少独立数据、原始概率或必要训练标签。

保留已完成的审计，不伪造结果。

---

# 十二、P100-J：自由生成暂不放行

本轮不开展：

- 全模型训练。
- 新的完整 MatterGPT 训练。
- 新的 SLICES 自由生成。
- 新 CIF 批量重构。
- ALIGNN/P0 评价。
- DFT。

只有 P100 机制测试通过后，才考虑 P101：

使用完整冻结 Backbone 和改进 Pointer 模块开展自由生成。

P101 必须与：

- K2。
- PRA-MLE。
- PRA-K2。
- 改进 PRA。

进行统一 C2、统一 P96 后端的比较。

不能将 P100 Teacher-Forced Top-k 提升直接当作 P101 生成收益。

---

# 十三、P100-K：资源与服务器

服务器：

`compute-2`

物理 GPU：

0、6。

共享模式。

不得独占。

不得终止其他任务。

不得修改其他任务配置。

GPU 总预算上限：

**2.5 GPU·h。**

建议预算：

| 阶段 | GPU预算 |
|---|---:|
| 冻结模型定向 Forward | 0.8 |
| 概率数据分析 | 0 |
| Pointer 子模块训练 | 1.2 |
| 独立测试 Forward | 0.3 |
| 预留 | 0.2 |
| 合计 | 2.5 |

CPU 负责：

- 数据解析。
- Node ID 映射。
- 概率统计。
- Bootstrap。
- 结果汇总。
- 论文和源码分析。

启动前检查：

```bash
hostname
nvidia-smi
nvidia-smi -L
nvidia-smi pmon -c 1
lscpu
free -h
df -h
```

执行纪律：

- 不独占 GPU。
- 不终止其他任务。
- 支持断点续传。
- 不自动申请额外 GPU 预算。
- 每个模型、Seed、实验臂独立日志。
- 所有 Checkpoint 保存 SHA256。
- 不超过2.5 GPU·h。

如果资源不足：

优先完成定向 Forward 和原始概率数据采集。

如果不能完成全部机制训练：

在正式训练前统一缩小所有实验臂的更新预算。

不得只训练一个看起来有希望的候选。

---

# 十四、P100-L：交付目录

新建：

`experiments/P100_node_identity_reference_query/`

P14—P99 全部历史文件只读。

核心报告：

1. `reports/P100_c2_probability_flow_audit.md`
2. `reports/P100_raw_probability_capture.md`
3. `reports/P100_node_identity_mechanism.md`
4. `reports/P100_role_conditioned_query.md`
5. `reports/P100_frozen_backbone_training.md`
6. `reports/P100_probability_ranking_analysis.md`
7. `reports/P100_stratified_mechanism_analysis.md`
8. `reports/P100_compute_cost.md`
9. `reports/P100_algorithmic_novelty_assessment.md`
10. `reports/P100_next_stage_recommendation.md`
11. `reports/P100_final_decision.md`

CSV：

- `reports/P100_probability_manifest.csv`
- `reports/P100_node_identity_results.csv`
- `reports/P100_reference_query_results.csv`
- `reports/P100_distance_stratification.csv`
- `reports/P100_candidate_count_results.csv`
- `reports/P100_seed_level_results.csv`
- `reports/P100_alpha_sensitivity.csv`
- `reports/P100_compute_summary.csv`

保存：

- 原始 Checkpoint SHA256。
- Tokenizer SHA256。
- 训练配置。
- 原始 Logits 采集脚本。
- Pointer Scores。
- Node ID Manifest。
- Request Manifest。
- 独立数据划分。
- 分析代码。
- GPU/CPU资源账本。
- SHA256SUMS。

---

# 十五、最终必须提供的结果表

## 表一：原始概率数据

| 模型 | Seed | 合法质量M_t | Vocabulary Conditional NLL | Pointer Conditional NLL |
|---|---|---:|---:|---:|
| PRA-MLE | 9301 | | | |
| PRA-MLE | 9302 | | | |
| PRA-MLE | 9303 | | | |
| PRA-K2 | 9301 | | | |
| PRA-K2 | 9302 | | | |
| PRA-K2 | 9303 | | | |

## 表二：Node Identity 机制

| 方法 | Node Top-1 | Node Top-3 | Node MRR | Node NLL | 同元素节点区分率 |
|---|---:|---:|---:|---:|---:|
| Original PRA | | | | | |
| Node Identity Memory | | | | | |
| Role Query | | | | | |
| Identity + Role | | | | | |
| Parameter Control | | | | | |

## 表三：Endpoint Token 机制

| 方法 | Endpoint Top-1 | Top-3 | Top-5 | Conditional NLL | Brier |
|---|---:|---:|---:|---:|---:|
| Vocabulary | | | | | |
| Original PRA | | | | | |
| Node Identity | | | | | |
| Role Query | | | | | |
| Identity + Role | | | | | |

## 表四：引用距离

| 方法 | 0—32 | 33—64 | 65—96 | 97—128 | >128 |
|---|---:|---:|---:|---:|---:|
| Original PRA | | | | | |
| Node Identity | | | | | |
| Role Query | | | | | |
| Combined | | | | | |

## 表五：计算成本

| 方法 | 新增参数 | 更新参数量 | Forward耗时 | 训练GPU·h | 峰值显存 |
|---|---:|---:|---:|---:|---:|
| Original PRA | | | | | |
| Node Identity | | | | | |
| Role Query | | | | | |
| Combined | | | | | |
| Parameter Control | | | | | |

---

# 十六、最终必须回答的20个问题

1. C2 是否在端点位置完全抵消合法端点原始概率质量？
2. P93 是否存在可用的独立测试结构？
3. 是否成功恢复了原始 Vocabulary Logits？
4. Pointer 和 Vocabulary 是否处于完全相同的候选空间？
5. Node ID 是否真正对应独立的节点身份？
6. 同元素的不同节点能否被明确区分？
7. 当前 PRA 的节点 Hidden State 是否具有足够身份信息？
8. Node Identity Memory 是否改善身份预测？
9. Role-Conditioned Query 是否改善端点引用？
10. U/V 两种角色是否存在不同查询需求？
11. Identity + Role 是否存在正向交互？
12. Parameter-Matched Control 是否能够解释收益？
13. Pointer 是否在长距离引用中存在明显退化？
14. 候选节点数量增加是否导致检索困难？
15. Vocabulary 与 Pointer 的错误是否具有互补性？
16. 固定质量融合是否改善合法端点排序？
17. 改善是否能跨三个训练 Seed 复现？
18. 是否值得进入自由生成验证？
19. PRA 是否能够从 L2 任务适配发展成更独立的算法贡献？
20. 下一步应该进入 P101，还是停止当前路线？

---

# 十七、研究纪律

- 不修改P92/P93/P96/P97/P98/P99历史文件。
- 不修改历史Checkpoint。
- 不修改PRA原始实现。
- 不修改K2。
- 不修改C2。
- 不修改Tokenizer。
- 不修改D20000。
- 不修改训练数据划分。
- 不使用未来Token。
- 不使用未来节点。
- 不使用完整未来结构图。
- 不将元素类型等同于Node ID。
- 不将Node Accuracy等同于Token Accuracy。
- 不将Pointer Top-1等同于最终生成能力。
- 不将Teacher-Forced指标等同于自由生成结果。
- 不将合法质量变化等同于端点排序改善。
- 不将固定质量混合等同于原始PRA Fusion。
- 不在独立测试集选择α。
- 不将请求级Bootstrap当作Seed级统计。
- 不进行完整Backbone训练。
- 不进行自由生成。
- 不运行ALIGNN/P0。
- 不进行DFT。
- 不超过2.5 GPU·h。
- 不独占GPU。
- 不终止其他任务。
- 保留全部阴性结果和缺失数据。
- 所有结论必须对应原始数据、源码和Checkpoint。

---

# 十八、开始执行

现在正式启动P100。

使用：

`compute-2`

物理GPU：

`0、6`

共享模式。

### 第一阶段：C2概率路径审计

1. 读取实际C2源码。
2. 确定Mask与Fusion顺序。
3. 判断合法质量是否被重新归一化抵消。
4. 输出概率流图。

### 第二阶段：定向Forward数据采集

1. 恢复P93三个Seed的Checkpoint。
2. 恢复独立测试结构。
3. 建立Teacher-Forced Prefix。
4. 计算原始Vocabulary候选Logits。
5. 精确计算全词表LogSumExp。
6. 保存Pointer Scores。
7. 保存Fusion Gate。
8. 保存Node ID和声明位置。
9. 保存必要Hidden States。
10. 核验数据完整性。

### 第三阶段：离线机制分析

1. Vocabulary Conditional Distribution。
2. Pointer Node Distribution。
3. Node ID到Endpoint Token映射。
4. 合法端点概率质量。
5. Node Identity准确率。
6. 引用距离分层。
7. 候选数量分层。
8. U/V分层。
9. 概率互补性。

### 第四阶段：冻结Backbone的机制Pilot

只有在第二、三阶段确认数据完整，且确实存在可改进的身份或查询机制时，才启动：

1. Original PRA Pointer Recalibration。
2. Node Identity Memory。
3. Role-Conditioned Query。
4. Identity + Role。
5. Parameter-Matched Control。

使用三个P93训练Seed。

冻结完整MatterGPT Backbone。

只训练Pointer相关小模块。

### 第五阶段：独立测试

1. 冻结各实验臂。
2. 在独立结构上测试。
3. 统计Node Identity。
4. 统计Endpoint Token。
5. 统计引用距离。
6. 统计计算成本。
7. 完成Seed级比较。
8. 给出最终裁决。

如果缺少独立测试结构，标记BLOCKED。

如果Pointer不具有互补信息，停止概率融合路线。

如果Identity Memory和Role Query都没有稳定改善，不再继续堆叠模块。

本轮不启动自由生成。

只有P100机制验证通过后，才允许进入P101。

**最终研究目标：让Transformer不仅理解一个Token代表什么元素，还能理解它在当前晶体中代表哪个具体节点，以及当前结构事件应该引用哪个已经声明的节点。**

这才是针对SLICES序列特点值得深入研究的节点身份建模问题。