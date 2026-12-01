# P108：B2 推理系统固化与 Grouped Prefix Drift Constraint 算法研究

# Production Continuous Batching and Grouped Prefix Drift Constraint for MatterGPT

## 一、研究背景与目标

项目：

`@PROJECT_ROOT@`

硕士论文：

《基于深度学习的材料逆向生成》

当前研究定位：

| 方法 | 当前定位 | 决策 |
|---|---|---|
| C2 | 动态端点引用与闭合预算约束 | 第一创新点候选 |
| K2 | Parallel Multi-Token Prediction | 强训练基线 |
| PRA | Pointer Reference Attention | L2 结构化生成适配 |
| B2 | 普通 Continuous Batching | 工程 GO |
| B3 | C2-Aware Scheduling | STOP |
| NIAM | 节点身份表示 | STOP |
| REVA | 等价序列增强 | STOP |
| ECML | 等价类边际似然 | STOP |
| 几何可识别性 Transformer | P102 STOP | 不再研究 |

本轮需要完成两个相互独立的任务。

### 任务 A：B2 生产推理优化固化

P107 已证明普通 Continuous Batching 可以改善当前 MatterGPT 推理效率。

必须将其作为后续实验的统一推理基础设施，并保留原始静态批处理作为回退方案。

### 任务 B：Grouped Prefix Drift Constraint 算法研究

P106 将分组前缀漂移约束列为值得进一步研究的候选。

这条路线的目标不是优化 GPU 调度，而是研究：

**在自回归训练过程中，如何约束具有相同结构语义或相同可比较状态的前缀之间的预测分布发生不合理漂移，同时保留不同结构状态之间本来就应该存在的概率差异？**

本轮需要先确认这个研究问题是否真实存在，是否具有可靠监督，以及能否转化为有效的 Transformer 训练目标。

不允许直接假设所有相似前缀都应该产生相似的下一 Token 分布。

不允许简单增加 KL Loss 就宣称获得算法创新。

本轮最终目标：

1. 固化 B2。
2. 恢复 P106 对 Grouped Prefix Drift Constraint 的原始定义。
3. 建立严格数学定义。
4. 找到可比较的前缀分组依据。
5. 检查历史数据是否支持。
6. 设计最小化训练目标。
7. 判断其与 C2、K2 的独立性。
8. 判断是否值得进入 P109 小规模训练。

---

# 二、任务 A：B2 Continuous Batching 工程固化

## A1. 恢复 P107

读取：

`experiments/P107_c2_aware_active_row_scheduling/`

重点：

- `reports/P107_final_decision.md`
- `reports/P107_throughput_analysis.md`
- `reports/P107_latency_analysis.md`
- `reports/P107_scheduler_correctness.md`
- `reports/P107_c2_semantic_equivalence.md`
- `reports/P107_compute_efficiency.md`

恢复 B0、B1、B2、B3 的原始代码和配置。

不得根据汇总报告重新实现一个不同的 B2。

必须找到正式实验实际使用的 B2 实现。

## A2. P107 已有性能结果

| 方法 | 240 请求用时 | 延迟 P95 | 合理唯一 CIF/min |
|---|---:|---:|---:|
| B0 静态批 | 25.71 s | 24.35 s | 89.85 |
| B1 活跃行压缩 | 23.96 s | 22.73 s | 91.04 |
| B2 普通连续批 | **20.74 s** | **19.05 s** | **93.32** |
| B3 C2 感知调度 | 21.94 s | 20.42 s | 92.45 |

B2 相对 B0：

- 生成墙钟时间缩短 19.3%。
- 计入共同重构与去重后的端到端合理唯一 CIF 吞吐提高 3.9%。
- 四臂生成结果均为 200/240 合理唯一 CIF。
- 其中190个在共同参考库外。

其他结果：

- 90个历史批次。
- 371,176/747,000 无效 Decode 行步。
- 无效行步比例49.69%。
- CPU 正确性测试22/22通过。
- GPU 冒烟300/300一致。
- 正式端点3,600/3,600一致。
- 实际 GPU 消耗0.16615 GPU·h。

注意：

B2 是本地 Orca 式实现，尚未验证 vLLM 分页内核。

不能将19.3%直接称为完整材料生成系统的提速。

## A3. 固化要求

在当前推理系统中建立可配置调度接口。

要求：

1. 保留原始 B0 静态批实现。
2. 将 B2 作为默认推荐实现。
3. 支持通过配置切换 B0/B2。
4. 保留请求级 Request ID。
5. 保留请求级 RNG。
6. 保留每个请求独立 KV Cache。
7. 保留每个请求独立 C2 State。
8. 保留 EOS 生命周期管理。
9. 保留请求取消和异常退出。
10. 支持断点续传。
11. 记录调度指标。
12. 不修改模型权重。
13. 不修改 C2。
14. 不修改 K2。
15. 不修改采样配置。

必须保证：

\[
RequestID_i
\leftrightarrow
KVCache_i
\leftrightarrow
C2State_i
\leftrightarrow
RNGState_i
\]

始终正确对应。

## A4. 后续统一接口

建立：

`inference/scheduler_interface.py`

具体路径应先根据现有项目结构决定，不要强行新建重复入口。

调度接口至少支持：

- submit_request
- schedule_iteration
- compact_active_rows
- update_request_state
- finish_request
- cancel_request
- release_kv_cache
- collect_metrics

不得改变请求的模型预测概率。

不得因为调度优化提前终止请求。

## A5. 正确性验收

至少重新运行：

- EOS 提前终止。
- 多请求不同步结束。
- 动态请求补入。
- KV Cache 重排。
- C2 状态隔离。
- RNG 隔离。
- 请求取消。
- 异常退出。
- 长短序列混合。
- Batch 为空。
- 只剩一个请求。

如果已有 P107 自动化测试，可以直接复用，不要无意义地重复实现。

## A6. vLLM 调研

单独调查：

- vLLM Continuous Batching。
- PagedAttention。
- KV Cache Block Management。
- Request Scheduling。
- Chunked Prefill。
- Iteration-Level Scheduling。

本轮只做源码和接口兼容性研究。

不要求立即迁移到 vLLM。

如果现有 B2 已经足够满足生产需求，不要为了使用新推理框架而重构全部代码。

## A7. 工程交付

输出：

- `reports/P108_B2_production_integration.md`
- `reports/P108_B2_correctness_validation.md`
- `reports/P108_B2_performance_baseline.md`
- `reports/P108_vllm_compatibility.md`
- `reports/P108_B2_final_decision.md`

交付：

- 原始 B2 配置。
- 集成后的调度代码。
- B0/B2 切换配置。
- 自动化测试。
- 性能日志。
- Checkpoint SHA256。
- 代码版本。
- SHA256SUMS。

本任务不允许未经授权开展大规模 GPU 基准。

---

# 三、任务 B：Grouped Prefix Drift Constraint 历史定义恢复

这是本轮最重要的算法研究。

首先恢复 P106 中关于该候选的原始设计。

读取：

`experiments/P106_second_innovation_large_scale_search/reports/P106_top3_experiment_designs.md`

以及：

- `reports/P106_candidate_ranking.md`
- `reports/P106_algorithm_candidate_catalog.md`
- `reports/P106_mattergpt_bottleneck_analysis.md`
- `reports/P106_candidate_feasibility.md`
- `reports/P106_final_decision.md`

必须找到：

1. 原始 Grouped Prefix Drift Constraint 定义。
2. 具体分组依据。
3. 约束对象。
4. 训练目标。
5. 评价指标。
6. 与 C2 的区别。
7. P106 为什么认为它值得研究。
8. P106 当时没有解决的问题。

**如果 P106 没有给出完整数学定义，必须明确承认这是一个尚未定义完整的研究候选。不能假装已有成熟算法。**

在恢复原始设计后，再提出正式数学定义。

---

# 四、P108-C：分析 MatterGPT 的前缀预测分布漂移

首先研究当前模型是否真的存在值得解决的前缀漂移问题。

不能先写 Loss，再反过来寻找证据。

## C1. 前缀定义

设自回归模型：

\[
p_\theta(x_t\mid x_{<t},c)
\]

其中：

- \(x_{<t}\)：当前历史前缀。
- \(c\)：属性条件。
- \(x_t\)：下一个 Token。

定义前缀：

\[
p_i=x_{<t}^{(i)}
\]

当前任务需要研究：

不同前缀在结构语义上具有何种关系，以及它们的下一 Token 条件分布是否出现不合理漂移。

## C2. 前缀分组不能仅凭字符串相似度

至少研究以下分组依据：

### 类型一：相同属性条件

属性条件完全一致。

但结构前缀可能不同。

不能仅因为属性条件相同就要求所有下一 Token 分布相同。

### 类型二：相同周期图部分状态

解析前缀后，当前已生成的周期图状态具有相同或等价的部分结构。

需要保留：

- 节点元素。
- 已声明节点。
- 边集合。
- 周期位移。
- 节点身份映射。
- 当前端点角色。

### 类型三：相同结构事件状态

两个不同 SLICES 前缀，虽然 Token 顺序不同，但已经完成的结构事件相同。

这是值得重点研究的候选。

但必须使用经过验证的事件映射，不能仅凭相同 Token 数量分组。

### 类型四：相同条件、不同结构阶段

属性目标相同，但前缀长度和结构完成程度不同。

这种分组可能存在合理的预测分布差异。

不能直接强行对齐。

### 类型五：相同局部语义、不同历史上下文

当前端点角色和局部边事件相同，但历史节点或周期结构状态不同。

这种分组可以用于研究历史上下文对下一 Token 预测的影响。

必须避免将真正不同的结构状态混成一个 Group。

## C3. 数据准入

优先使用：

- D20000。
- P104 的严格等价视图。
- P103 的结构对齐记录。
- P93/P97 已保存的条件预测记录。
- P101 自由生成轨迹。

本轮禁止新 GPU Forward。

如果历史 Logits 不存在：

标记 NOT AVAILABLE。

不能虚构前缀概率分布。

不能因为 P103 已经发现边顺序敏感，就直接断言这就是前缀漂移。

必须独立验证。

## C4. 前缀漂移指标

研究以下指标。

### Jensen-Shannon Divergence

对于两个可比较前缀：

\[
D_{\mathrm{JS}}(p_i,p_j)
=
\frac12D_{\mathrm{KL}}(p_i\|m)
+
\frac12D_{\mathrm{KL}}(p_j\|m)
\]

其中：

\[
m=\frac12(p_i+p_j)
\]

但只有在两个分布具有相同可比较输出空间时才能计算。

### Total Variation Distance

\[
D_{\mathrm{TV}}(p_i,p_j)
=
\frac12\sum_v|p_i(v)-p_j(v)|
\]

### Rank Correlation

比较两个前缀下的合法下一 Token 排序。

### Conditional NLL Difference

比较同一个语义事件在不同合法前缀下的预测概率。

### Group Dispersion

对一个 Group：

\[
D_g=
\frac{1}{|G|}
\sum_{i\in G}
D(p_i,\bar p_g)
\]

其中：

\[
\bar p_g
\]

为经过正确语义对齐后的组内参考分布。

不能将不同合法候选集合中的非法 Token 直接填零后计算 JS。

必须定义统一支持集或语义对齐后的事件空间。

## C5. 漂移的类型区分

必须区分：

1. 合理结构差异导致的分布变化。
2. 序列化顺序造成的变化。
3. 属性条件造成的变化。
4. 历史节点状态造成的变化。
5. 模型训练不稳定造成的变化。
6. 自回归错误传播造成的变化。

本轮不能把所有预测分布变化都当作坏的 Drift。

输出：

`reports/P108_prefix_drift_diagnosis.md`

---

# 五、P108-D：Grouped Prefix Drift Constraint 数学定义

这是本轮核心理论工作。

先定义合理的 Group，再研究是否需要约束。

## D1. 统一预测空间

对于每个前缀：

\[
p_\theta(v\mid p_i,c)
\]

其输出分布可能受到 C2 合法 Token Mask 影响。

必须明确研究的是：

- 原始 Vocabulary 分布。
- C2 Mask 后分布。
- 端点条件分布。
- 完整 Token 分布。

优先研究与实际训练目标一致的预测分布。

不能把不同阶段的概率混合在一起。

如果不同前缀的合法 Token 集合不同：

需要构造共同语义支持集，或者将 Token 映射到结构事件空间。

不得简单对非法 Token 概率进行人为归一化后宣称可比。

## D2. Group 定义

定义：

\[
G_k=\{p_1,p_2,\ldots,p_n\}
\]

每个 Group 必须有可审计的语义依据。

每个前缀记录：

- Structure ID。
- Material ID。
- Attribute Condition。
- Prefix Length。
- Graph State。
- Node State。
- Edge State。
- Endpoint Role。
- Legal Token Set。
- Next Event Label。
- Token Distribution。
- 语义对齐映射。

## D3. 候选漂移约束

仅作为研究候选：

\[
L_{\mathrm{drift}}
=
\sum_k
\frac{1}{|G_k|}
\sum_{p_i\in G_k}
D\left(
p_\theta(\cdot\mid p_i,c),
\bar p_k
\right)
\]

其中：

\[
\bar p_k
=
\frac{1}{|G_k|}
\sum_{p_i\in G_k}
p_\theta(\cdot\mid p_i,c)
\]

但必须先判断：

该目标是否会把本来不同的结构状态错误地拉近。

## D4. 关键风险

如果同一 Group 中的前缀实际上具有不同合法下一事件：

强制降低分布差异可能造成：

- 模型丢失结构信息。
- 合法 Token 概率被压低。
- 节点身份混淆。
- 结构多样性下降。
- 属性条件响应退化。
- 自回归生成质量下降。

因此必须研究：

**哪些分布差异是需要消除的，哪些是必须保留的？**

## D5. 候选目标比较

至少比较：

1. Group Mean KL。
2. Pairwise JS。
3. Conditional Group Dispersion。
4. Contrastive Prefix Consistency。
5. Grouped Conditional Distribution Calibration。

其中前三个只是候选数学形式，不得默认属于原创算法。

## D6. 条件化约束

研究是否应该只对共享某些结构语义的前缀施加一致性。

例如：

\[
L=
L_{\mathrm{MLE}}
+
\lambda
L_{\mathrm{grouped\ drift}}
\]

但不能让同一属性目标下所有结构前缀都被拉近。

必须加入结构状态条件。

如果发现最合理的 Group 已经可以通过普通的等价序列增强解决：

不得将 Grouped Prefix Drift Constraint 包装成独立算法。

输出：

`reports/P108_grouped_prefix_drift_formulation.md`

---

# 六、P108-E：与现有算法的去重审计

必须研究至少30篇相关论文。

重点覆盖：

### E1. Distribution Consistency

- Consistency Regularization。
- Prediction Consistency。
- Distribution Alignment。
- Jensen-Shannon Regularization。
- KL Regularization。
- Teacher-Student Consistency。

### E2. Group Distribution Optimization

- Group DRO。
- Distributionally Robust Optimization。
- Group Invariance。
- Conditional Distribution Matching。
- Group-Level Calibration。

### E3. Sequence Modeling

- Professor Forcing。
- Scheduled Sampling。
- Prefix Consistency。
- Sequence-Level Training。
- On-Policy Distillation。
- Autoregressive Distribution Matching。

### E4. Graph and Structured Prediction

- Graph Contrastive Learning。
- Equivariant Learning。
- Graph State Consistency。
- Structured Prediction Consistency。
- Permutation-Invariant Prediction。

### E5. 生成模型训练

- DPO。
- IPO。
- Sequence-Level Risk。
- Distribution Matching。
- Diffusion Consistency。
- Flow Matching 相关分布约束。

重点判断：

Grouped Prefix Drift Constraint 是否只是已有 Distribution Consistency 或 Group DRO 的直接迁移。

必须指出真正的数学差异。

如果只是对一组前缀增加 KL Loss：

创新性不足。

必须研究是否存在 SLICES 特有的结构事件对齐、动态合法集合和属性条件共同作用所形成的独立算法问题。

文献记录：

- 完整标题。
- 作者。
- 年份。
- 会议/期刊。
- DOI/arXiv。
- 原始数学目标。
- 核心算法。
- 官方代码。
- 与 P108 的相同点。
- 与 P108 的差异。
- 是否存在直接重复。

输出：

- `reports/P108_related_work.md`
- `reports/P108_literature_catalog.csv`
- `reports/P108_novelty_audit.md`

---

# 七、P108-F：历史数据可行性与监督信号审计

这是是否允许进入 P109 的关键。

必须回答：

1. 是否存在足够多的可比较前缀 Group？
2. 每个 Group 有多少有效成员？
3. 是否存在同一结构的不同序列化视图？
4. 是否存在不同结构但相同局部结构状态？
5. 是否能够准确对齐语义事件？
6. 是否能够区分合法分布差异和不合理漂移？
7. 是否需要新的模型 Forward？
8. 是否需要人工标签？
9. 是否需要真实 CIF？
10. 是否能够完全从现有 D20000 和历史数据获得监督？

## F1. Group 规模

统计：

- Group 数量。
- 每个 Group 的前缀数量。
- 组内结构数量。
- 组内视图数量。
- 前缀长度。
- 节点数量。
- 边数量。
- 属性条件。
- 合法 Token 支持大小。

## F2. Group 质量

检查：

- 同一 Group 是否存在不同正确下一事件。
- 是否存在不同周期图状态。
- 是否存在节点映射错误。
- 是否存在数据泄漏。
- 是否存在同一结构的等价视图跨划分。

## F3. 数据量门槛

不预设固定样本数量。

根据组内方差和结构级独立样本数量评估统计功效。

不能把同一晶体的100个 Token 位置当成100个独立晶体。

## F4. 训练标签

优先使用：

- 真实 SLICES 序列。
- Parser 恢复的结构事件。
- 已验证的周期图状态。
- 属性条件。

不能使用：

- 代理模型不可靠的伪标签。
- 后端失败作为负标签。
- 参数化结构族作为非法结构标签。
- 未经验证的随机序列作为等价前缀。

输出：

`reports/P108_prefix_group_data_audit.md`

---

# 八、P108-G：最小算法候选设计

最多保留三个候选。

## G1. Structure-State Conditioned Drift Constraint

暂定：

**SSDC：Structure-State Conditioned Drift Constraint**

对具有相同可验证结构状态的前缀，研究其预测分布的合理一致性。

重点：

- 结构事件对齐。
- 当前合法候选集合。
- 属性条件。
- 节点身份映射。
- 前缀阶段。

## G2. Conditional Group Distribution Regularization

暂定：

**CGDR：Conditional Group Distribution Regularization**

对相同结构条件组内的预测分布进行校准。

但需要防止把不同结构的合法分布拉近。

## G3. Prefix Drift Trust Region

暂定：

**PDTR：Prefix Drift Trust Region**

研究限制相同结构语义在不同前缀表示下的分布变化幅度。

需要明确：

- Trust Region 的参考分布。
- 漂移距离。
- 约束阈值。
- 自适应权重。
- 与标准 KL Regularization 的差异。

这些名称只是候选，不代表已经形成原创算法。

## G4. 必须设置的基线

每个候选至少比较：

1. 原始 MLE。
2. K2。
3. 只增加普通 KL Consistency 的对照。
4. Grouped Prefix Drift。
5. Parameter-Matched Control（如果新增参数）。

如果没有足够数据支持分组约束：

不进入训练。

输出：

`reports/P108_algorithm_candidates.md`

---

# 九、P108-H：防止训练目标破坏结构生成

本轮必须研究漂移约束可能造成的负面影响。

重点检查：

### H1. 结构多样性

不同结构状态的分布是否被错误拉近？

### H2. 属性条件响应

不同形成能条件下，分布是否被过度统一？

### H3. 合法 Token 概率

是否降低当前合法 Token 的概率质量？

### H4. 节点引用

是否损害历史节点引用能力？

### H5. EOS 和闭合

是否破坏 C2 的闭合预算学习？

### H6. 训练稳定性

是否导致：

- Loss 波动。
- 梯度冲突。
- 过度正则化。
- 模型输出分布集中。

### H7. 与 K2 的交互

K2 已经具有多步预测辅助目标。

需要研究 Grouped Prefix Drift 是否与 K2 产生重复监督，或存在负向梯度冲突。

不能默认两者可以直接组合。

输出：

`reports/P108_regularization_risk_analysis.md`

---

# 十、P108-I：训练准入与最小验证方案

本轮不直接训练。

只有以下条件全部通过，才允许进入 P109。

### GO 条件

1. Group 有明确的结构语义定义。
2. 不同 Group 之间不存在明显错误混合。
3. 组内前缀具有合理的可比较输出空间。
4. 现有数据能够提供可靠监督。
5. 漂移指标可以复算。
6. 算法目标与已有 Consistency Regularization 存在明确差异。
7. 有合理自由生成收益假设。
8. 与 C2 不重复。
9. 与 K2 不只是重复辅助监督。
10. 能设计公平的等预算实验。

### CONDITIONAL GO

数学目标合理，但缺少一项可补充的数据或工程信息。

只允许先解决缺失问题。

### STOP

如果：

- Group 无法可靠定义。
- 漂移主要来自合法结构差异。
- 普通 KL 已经能达到相同效果。
- 新损失无法提高结构级预测。
- 与 C2 或 K2 重复。
- 无法提出可信自由生成收益假设。

则停止该路线。

### BLOCKED

如果历史数据没有必要的 Logits、前缀或结构映射：

标记 BLOCKED。

不通过 GPU Forward 偷偷补齐。

---

# 十一、P108-J：P109 最小实验设计

如果 P108 通过准入，设计 P109。

推荐最小对照：

| 实验臂 | 方法 |
|---|---|
| A0 | MLE |
| A1 | K2 |
| A2 | MLE + 普通 KL Consistency |
| A3 | MLE + Grouped Prefix Drift |
| A4 | K2 + Grouped Prefix Drift（仅在独立性成立时） |

不要求全部启动。

如果 A3 机制没有独立收益：

禁止启动 A4。

## J1. 训练合同

- 相同初始化。
- 相同数据划分。
- 相同训练 Token。
- 相同结构曝光。
- 相同更新数。
- 相同优化器。
- 相同学习率。
- 相同 C2。
- 相同 K2 配置。
- 相同模型参数量（除非明确研究架构变化）。

至少三个独立训练 Seed。

正式测试集不得参与损失权重选择。

## J2. 机制指标

必须直接报告：

- Group 内预测分布漂移。
- Group 间预测分布区分度。
- 合法 Token NLL。
- 结构事件准确率。
- 属性条件响应。
- 组内方差。
- 组间方差。
- 梯度冲突。

## J3. 自由生成指标

主要：

- 合理唯一结构产出率。
- 共同库外合理唯一率。
- CIF 成功率。
- E2/E3 覆盖。

辅助：

- ALIGNN 联合产出。
- P0 联合产出。
- 多目标响应。

所有失败计入分母。

使用 P96 后端。

所有方法使用相同请求合同。

## J4. 等预算

同时报告：

- 等更新数。
- 等主任务 Token。
- 等 CUDA 更新时间。

如果只有等步数有收益、等时没有收益：

不能宣称计算效率优势。

## J5. STOP 条件

- 仅降低 Group 内 JS，但自由生成不改善：STOP。
- Group 内漂移降低，但 Group 间区分能力下降：STOP。
- 仅提高 Teacher-Forced NLL：STOP。
- 属性条件响应退化：STOP。
- 三 Seed 方向不一致且无充分证据：CONDITIONAL 或 STOP。
- 普通 KL 与新算法效果相同：不支持独立创新。

输出：

`reports/P108_P109_preregistered_design.md`

---

# 十二、P108-K：资源与服务器

服务器：

`compute-2`

本轮严格 CPU Only。

GPU 预算：

**0 GPU·h。**

允许：

- B2 源码集成。
- CPU 单元测试。
- Mock 调度测试。
- 历史数据读取。
- 前缀解析。
- Group 构建。
- JS/KL 计算。
- 数学推导。
- 文献研究。
- 复杂度估算。

禁止：

- GPU Forward。
- GPU 训练。
- 新模型生成。
- 新 CIF 批量重构。
- ALIGNN/P0 新推理。
- DFT。
- 修改历史 Checkpoint。
- 修改 C2。
- 修改 K2。
- 修改 P96。
- 重新启动 B3。

如果 B2 集成必须进行 GPU 验证：

只完成代码和 CPU 测试，GPU 验收另行申请。

不独占 CPU。

不终止其他任务。

不修改其他任务配置。

---

# 十三、P108-L：交付目录

新建：

`experiments/P108_b2_grouped_prefix_drift/`

历史 P14—P107 全部只读。

建议目录：

```text
P108_b2_grouped_prefix_drift/
├── manifests/
│   ├── P108_historical_manifest.csv
│   ├── P108_prefix_group_manifest.csv
│   └── P108_data_split_manifest.csv
├── src/
│   ├── prefix_group_builder.py
│   ├── semantic_prefix_aligner.py
│   ├── prefix_drift_metrics.py
│   ├── grouped_drift_objective.py
│   └── b2_scheduler_adapter.py
├── reports/
│   ├── P108_B2_production_integration.md
│   ├── P108_B2_correctness_validation.md
│   ├── P108_B2_performance_baseline.md
│   ├── P108_vllm_compatibility.md
│   ├── P108_prefix_drift_diagnosis.md
│   ├── P108_grouped_prefix_drift_formulation.md
│   ├── P108_prefix_group_data_audit.md
│   ├── P108_related_work.md
│   ├── P108_novelty_audit.md
│   ├── P108_algorithm_candidates.md
│   ├── P108_regularization_risk_analysis.md
│   ├── P108_P109_preregistered_design.md
│   ├── P108_final_decision.md
│   └── P108_next_stage_recommendation.md
├── data/
├── logs/
├── figures/
└── SHA256SUMS
```

核心 CSV：

- `P108_prefix_group_manifest.csv`
- `P108_prefix_drift_results.csv`
- `P108_group_dispersion.csv`
- `P108_group_support_statistics.csv`
- `P108_algorithm_candidate_comparison.csv`
- `P108_literature_catalog.csv`
- `P108_B2_integration_results.csv`
- `P108_compute_estimates.csv`

保存：

- P107 B2 源码 SHA256。
- C2 源码 SHA256。
- K2 Checkpoint SHA256。
- Tokenizer SHA256。
- 数据划分。
- 前缀映射。
- Group 构建配置。
- CPU 资源账本。
- SHA256SUMS。

---

# 十四、最终必须提供的结果表

## 表一：B2 工程固化

| 检查项 | 结果 |
|---|---|
| 原始 B2 源码恢复 | |
| 默认调度配置 | |
| B0 回退能力 | |
| Request ID 隔离 | |
| KV Cache 正确性 | |
| C2 State 正确性 | |
| RNG 正确性 | |
| CPU 测试 | |
| 是否需要 GPU 验收 | |

## 表二：前缀分组统计

| 分组类型 | Group 数量 | 前缀数 | 结构数 | 平均组大小 | 有效性 |
|---|---:|---:|---:|---:|---|
| 同结构等价前缀 | | | | | |
| 相同部分周期图 | | | | | |
| 相同结构事件状态 | | | | | |
| 相同属性条件 | | | | | |
| 相同局部语义 | | | | | |

## 表三：前缀漂移

| Group 类型 | 平均 JS | 中位 JS | P95 JS | Group 内准确率差 | 组间区分度 |
|---|---:|---:|---:|---:|---:|
| 同结构等价前缀 | | | | | |
| 相同部分图状态 | | | | | |
| 相同属性条件 | | | | | |
| 相同局部语义 | | | | | |

## 表四：候选算法

| 候选 | 分组定义 | 数学目标 | 数据支持 | 与已有方法差异 | 自由生成假设 | 决策 |
|---|---|---|---|---|---|---|
| SSDC | | | | | | |
| CGDR | | | | | | |
| PDTR | | | | | | |
| 普通 KL 对照 | | | | | | |

## 表五：P109 准入

| 准入项 | 是否通过 | 证据 |
|---|---|---|
| 前缀分组可靠 | | |
| 漂移真实存在 | | |
| 合法分布差异可保留 | | |
| 训练标签可靠 | | |
| 数学机制独立 | | |
| 与 C2 不重复 | | |
| 与 K2 不重复 | | |
| 自由生成收益可验证 | | |
| 计算成本合理 | | |

---

# 十五、最终必须回答的20个问题

1. P107 的 B2 实际实现是什么？
2. B2 是否可以安全集成到 MatterGPT 生产推理入口？
3. B2 是否保留完全一致的 C2 输出合同？
4. B2 是否需要修改 KV Cache 管理？
5. 当前推理框架与 vLLM 的差异是什么？
6. P106 原始 Grouped Prefix Drift Constraint 定义是什么？
7. 当前 MatterGPT 是否存在可测量的前缀分布漂移？
8. 哪些漂移属于合理结构差异？
9. 哪些漂移可能来自不必要的序列化偏差？
10. 如何建立可靠的前缀分组？
11. 同一部分周期图状态是否足以定义可比较前缀？
12. 不同合法 Token 集合如何进行分布对齐？
13. Group 内分布一致性是否会损害 Group 间区分能力？
14. 普通 KL Consistency 是否已经能够解决问题？
15. Grouped Prefix Drift 是否有独立于普通一致性正则的数学机制？
16. 是否有足够历史数据支持训练？
17. 该目标是否与 C2 重复？
18. 该目标是否与 K2 的多步监督重复？
19. 是否值得进入 P109 三 Seed 小规模训练？
20. 如果不能进入 P109，下一步应该转向什么方向？

---

# 十六、研究纪律

- 不修改 P107 最终裁决。
- 不重新启动 B3。
- 不修改 C2。
- 不修改 K2。
- 不修改 PRA。
- 不修改 NIAM。
- 不修改 REVA。
- 不修改 ECML。
- 不修改 P96。
- 不修改历史 Checkpoint。
- 不修改 Tokenizer。
- 不修改 D20000。
- 不修改训练数据划分。
- 不修改属性目标。
- 不修改共同参考库。
- 不使用未来 Token。
- 不使用未来节点。
- 不将相似 Token 前缀直接视为语义等价。
- 不将相同属性条件直接视为相同结构状态。
- 不将所有预测分布差异视为坏的漂移。
- 不对不同合法支持集直接计算未经定义的 JS/KL。
- 不将 Group 内 NLL 降低当作自由生成改善。
- 不将普通 KL Loss 重新命名为原创算法。
- 不将工程优化包装为 Transformer 架构创新。
- 不虚构历史 Logits。
- 不启动 GPU。
- 不训练。
- 不生成。
- 不运行新的代理模型。
- 不进行 DFT。
- 保留全部阴性结果。
- 所有数学和实验结论必须能够追溯到原始数据。

---

# 十七、开始执行

现在正式启动 P108。

服务器：

`compute-2`

模式：

CPU Only。

GPU 预算：

**0 GPU·h。**

### 第一阶段：固化 B2

1. 恢复 P107 B2 原始代码。
2. 检查生产推理入口。
3. 集成 B2 可配置调度。
4. 保留 B0 回退。
5. 完成 CPU/Mock 测试。
6. 验证 Request ID。
7. 验证 KV Cache。
8. 验证 C2 State。
9. 验证 RNG。
10. 输出工程固化报告。

### 第二阶段：恢复 Grouped Prefix Drift 原始设计

1. 读取 P106 Top3 实验方案。
2. 恢复原始候选定义。
3. 对照历史算法。
4. 明确当前设计缺失的信息。
5. 建立数学定义草案。

### 第三阶段：前缀漂移诊断

1. 恢复可用历史前缀。
2. 建立严格结构语义分组。
3. 对齐合法输出空间。
4. 计算 JS/KL/TV。
5. 计算组内和组间分布差异。
6. 区分合理变化和不合理漂移。
7. 检查不同 Seed 和属性条件。

### 第四阶段：算法设计

1. 研究 SSDC。
2. 研究 CGDR。
3. 研究 PDTR。
4. 与普通 KL Consistency 对照。
5. 核查至少30篇相关论文。
6. 判断数学机制是否独立。
7. 判断是否有可靠监督。

### 第五阶段：P109 准入

1. 冻结 Group 定义。
2. 冻结漂移指标。
3. 冻结训练目标。
4. 冻结公平对照。
5. 估算 GPU 预算。
6. 设计三 Seed 小规模 Pilot。
7. 给出 GO、CONDITIONAL GO、STOP 或 BLOCKED。

如果前缀分组无法可靠建立：

停止算法研究。

如果漂移只是合法结构差异：

停止相关正则化。

如果普通 KL 已经取得相同效果：

不能宣称独立算法创新。

如果新目标只改善 Teacher-Forced NLL：

不进入自由生成验证。

只有证明它能在不损害结构多样性和属性条件响应的前提下，改善自由生成质量，才允许进入 P109。

**本轮最终目标：固化已经验证有效的 B2 工程基础设施，同时判断 Grouped Prefix Drift Constraint 是否能够成为一个真正独立、可学习、可验证自由生成收益的第二算法创新点。不要为了继续实验而强行让它 GO。**