# P58：自适应推理计算分配
# Adaptive Compute Allocation for Anytime Structured Generation

## 一、研究目标

项目：

`@PROJECT_ROOT@`

毕业论文：

《基于深度学习的材料逆向生成》

当前第一核心算法候选：

**SLICES 动态端点引用与闭合预算约束解码（C2）。**

已有有效训练方法：

**标准 K=2 Parallel MTP。**

GA-SRM P57-B 已判定 STOP，不启动 P58 三 Seed 训练。

本阶段转向推理算法研究：

**Adaptive Compute Allocation for Structured Generation（ACASG）**

中文：面向结构化生成的自适应计算分配。

核心问题：

在给定固定计算预算的情况下，如何动态决定：

1. 哪些 Prefix 应继续生成？
2. 哪些 Prefix 应增加采样次数？
3. 哪些 Prefix 应提前停止？
4. 哪些候选值得进行昂贵的 CIF 重构？
5. 哪些候选值得进行 StructureMatcher？
6. 如何避免计算资源浪费在重复结构和低成功率分支上？
7. 如何提高每 GPU 小时、每分钟得到的合理唯一结构数量？

本阶段不是简单增加采样数量，不是 DPP，不是 Beam Search，也不是按照模型概率排序候选。

希望研究一种真正的闭环决策机制：

**根据当前 Prefix、已观察到的生成结果、重构结果和结构重复情况，动态估计下一单位计算预算的边际收益，并将计算资源分配给更有价值的生成分支。**

本阶段首先使用历史数据进行 CPU 离线验证。

不训练 MatterGPT。

不生成新的 SLICES。

不运行 DFT。

只有通过预注册离线回放门槛，才允许提出 P59 GPU Pilot。

---

# 二、历史研究结果与机制去重

首先读取 P14—P57 的相关历史实验。

重点目录：

- P28 FUDGE/MBR。
- P30 C2 约束解码与吞吐。
- P31 DPP/DPO。
- P32 MRT/Graph-aware DBS。
- P33 精确投机解码。
- P34 MAP-Elites/GRPO。
- P38/P39 EOS 边界分支。
- P46 K=2 MTP。
- P56 双预算调度。
- P57 GA-SRM。

重点读取：

`experiments/P56_innovation_discovery/`

`experiments/P57_grammar_addressed_ssm_memory/`

## 2.1 必须重点复核 P56 双预算调度

P56 已经完成：

3,000 条历史请求的回放。

在半数重构预算下：

| 方法 | 相对结果 |
|---|---:|
| 复杂排序 | 比 FIFO 多288个合理唯一结构 |
| 复杂排序 | 比简单成本排序多1个 |
| 复杂排序 vs 简单成本排序 | 95% CI [-14, +18] |

结论：

复杂排序没有证明超越简单成本排序。

这条结果不能忽略。

本轮必须读取：

- P56 双预算调度的真实源码。
- 预算定义。
- 排序指标。
- 候选集合。
- 请求清单。
- 结构评价结果。
- CPU/GPU 时间统计。
- 失败记录。

必须确认 P56 具体分配的是：

1. GPU 生成预算。
2. CPU CIF 重构预算。
3. StructureMatcher 预算。
4. 多种预算联合分配。

不能将本轮研究与 P56 已完成的方法重复。

如果 P56 已经实现了真正的 Prefix 级动态生成预算分配，应明确说明重叠部分，不再重复实现。

## 2.2 历史算法去重

建立对照：

| 历史方法 | 已解决的问题 | P58 必须不同的地方 |
|---|---|---|
| P30 C2 | 限制合法生成 | 不修改合法集合 |
| P31 DPP | 固定候选池多样化 | 不只是重新选择候选 |
| P32 DBS | 多束搜索 | 不重复 Beam Search |
| P33 Speculative | 减少模型前向 | 不只是提高 Token/s |
| P34 MAP-Elites | 结构空间覆盖 | 不重新设计结构网格 |
| P38/P39 EOS 分支 | 特定位置分支探索 | 不只是 EOS 一停一续 |
| P56 双预算 | 静态排序和预算分配 | 重点研究 Prefix 级闭环资源分配 |
| P57 GA-SRM | 历史节点寻址 | 不再修改 Backbone |

输出：

`reports/P58_historical_mechanism_audit.md`

`reports/P58_P56_budget_reaudit.md`

`reports/P58_mechanism_novelty_matrix.md`

---

# 三、P58-A：建立统一的计算预算模型

这是本阶段的基础。

不能只统计请求数量。

必须把完整生成流水线拆解。

## A1. 计算阶段

每个生成请求至少包含：

1. Prefix Prefill。
2. Token Decode。
3. C2 Parser。
4. C2 Mask。
5. Prefix State Update。
6. CIF Reconstruction。
7. Structure Validation。
8. StructureMatcher。
9. 几何指纹计算。
10. 代理属性评价。

其中：

GPU 计算和 CPU 计算必须分别统计。

## A2. GPU 预算

定义：

\[
B_{\mathrm{GPU}}
=
\sum_i T_i^{\mathrm{prefill}}
+
\sum_i T_i^{\mathrm{decode}}
\]

同时记录：

- GPU Active Time。
- Token 数量。
- Forward 次数。
- Prefix 长度。
- Decode 长度。
- Batch Size。
- Cache 命中。
- C2 分支次数。

## A3. CPU 预算

定义：

\[
B_{\mathrm{CPU}}
=
\sum_i
\left(
T_i^{\mathrm{reconstruct}}
+
T_i^{\mathrm{validate}}
+
T_i^{\mathrm{match}}
\right)
\]

不能把 CPU 重构时间计入 GPU Hours。

## A4. 联合预算

完整流水线：

\[
B_{\mathrm{total}}
=
B_{\mathrm{GPU}}
+
\gamma B_{\mathrm{CPU}}
\]

其中 \(\gamma\) 必须根据实际资源成本确定。

不要随意将 GPU 秒与 CPU 秒直接相加。

建议同时保留三种预算口径：

- 固定 GPU Active Time。
- 固定 CPU Processing Time。
- 固定端到端墙钟。

## A5. 单位计算收益

定义：

\[
Y(B)=
\text{Budget }B\text{ 下的合理唯一结构数}
\]

核心评价：

\[
\eta(B)=\frac{Y(B)}{B}
\]

分别计算：

- 合理结构/GPU 小时。
- 合理唯一结构/GPU 小时。
- 合理唯一结构/CPU 小时。
- 合理唯一结构/端到端分钟。

输出：

`reports/P58_compute_budget_model.md`

`reports/P58_pipeline_cost_attribution.md`

---

# 四、P58-B：恢复历史 Prefix 级生成轨迹

这是本阶段最重要的数据准备。

必须从历史实验恢复真实 Prefix 级别的生成轨迹。

重点读取：

- P30 C2 生成记录。
- P31 固定候选池。
- P32 候选生成记录。
- P33 投机解码记录。
- P34 MAP-Elites 候选。
- P38/P39 历史分支记录。
- P46 三 Seed C0/C2 生成记录。
- P56 历史预算调度记录。

## B1. Prefix 记录

每个 Prefix 至少保存：

- Request ID。
- Crystal Group ID。
- Training Seed。
- Prefix Token IDs。
- Prefix Length。
- C0/C2。
- Parser State。
- 已声明节点数。
- 已提交边数。
- 剩余闭合预算。
- 当前合法集合大小。
- 原始模型熵。
- C2 移除概率质量（如果有记录）。
- 历史分支数量。
- 已完成生成次数。
- 已重构候选数量。
- 已获得合理结构数量。
- 已获得唯一结构数量。

所有特征必须来自当前 Prefix 和已经完成的历史结果。

不得使用未来 Token 或最终 CIF 构造当前决策特征。

## B2. Prefix 级成本

记录：

- Prefill 时间。
- Decode 时间。
- Decode Token 数。
- Parser 时间。
- Cache Snapshot 时间。
- Cache Restore 时间。
- CPU 重构时间。
- StructureMatcher 时间。

如果某项历史数据没有保存：

明确标记缺失。

不能用估计值冒充实测成本。

## B3. 生成分支

一个 Request 可以存在多个 Prefix 分支。

必须区分：

- 原始完整请求。
- Prefix 分支。
- 单次生成结果。
- 重构结果。
- 最终结构簇。

不能将同一结构的不同 SLICES 序列化视图计为多个合理唯一结构。

## B4. 数据覆盖率

统计：

- 可恢复 Prefix 数量。
- 有完整成本记录的 Prefix 数量。
- 有多个候选结果的 Prefix 数量。
- 有完整重构记录的 Prefix 数量。
- 有结构唯一性结果的 Prefix 数量。
- 有历史重复率信息的 Prefix 数量。

如果缺乏 Prefix 级成本或连续采样记录，必须明确指出哪些算法无法进行可信回放。

输出：

`reports/P58_prefix_trace_audit.md`

`reports/P58_prefix_cost_coverage.md`

`reports/P58_generation_trace_manifest.md`

---

# 五、P58-C：建立自适应计算分配候选

本阶段重点研究三个不同的计算分配机制。

不能将三个机制混成一个复杂算法。

## C1. 方法一：固定预算分配

Fixed Allocation Baseline。

每个 Prefix 分配相同的预算：

\[
b_i=\frac{B}{N}
\]

其中：

- \(B\)：总预算。
- \(N\)：Prefix 数量。
- \(b_i\)：单个 Prefix 预算。

作为基本对照。

## C2. 方法二：成本感知分配

Cost-aware Allocation。

根据 Prefix 的预计计算成本分配预算。

例如：

\[
S_i^{cost}
=
\frac{\widehat{Y}_i}{\widehat{C}_i}
\]

其中：

- \(\widehat{Y}_i\)：预计合理结构产出。
- \(\widehat{C}_i\)：预计计算成本。

必须核查 P56 的简单成本排序是否已经实现类似机制。

如果完全重复，不再重新开发。

## C3. 方法三：边际收益自适应分配

Marginal Utility Allocation。

这是本轮核心候选。

定义 Prefix \(i\) 在获得额外计算预算 \(\Delta b\) 后的边际收益：

\[
M_i(\Delta b)
=
\frac{
\mathbb E[\Delta U_i|\Delta b]
}{
\Delta b
}
\]

其中：

\[
U_i
\]

表示该 Prefix 所产生的有效结构效用。

建议效用由以下指标构成：

- 新增合理结构。
- 新增合理唯一结构。
- 新增训练集外合理唯一结构。
- 几何多样性贡献。

但是不能随意将这些指标加权。

必须分别报告原始指标，并在 CPU 阶段冻结一个主要效用定义。

## C4. 动态分配

初始时给每个 Prefix 一个小额预算。

观察结果后：

- 如果继续生成产生了新的合理唯一结构，提高该 Prefix 的预期边际收益。
- 如果连续产生重复结构，降低其预算优先级。
- 如果连续重构失败，降低其预算优先级。
- 如果候选仍具有较高新颖性潜力，保留继续计算的机会。
- 如果预算已经无法带来足够的预期增益，提前停止。

核心：

**每完成一次计算，就重新评估所有活跃 Prefix 的边际收益。**

不能只在任务开始前排序一次。

## C5. 冷启动机制

新 Prefix 尚无历史结果时，不能直接认为其收益为零。

研究：

- 均匀探索。
- 基于 Prefix 特征的初始预测。
- 不确定性奖励。
- 最小探索预算。

不能让调度器永远偏向已经成功过的 Prefix。

## C6. 候选算法形式

研究：

1. Greedy Marginal Utility Allocation。
2. UCB-based Prefix Allocation。
3. Contextual Bandit Allocation。
4. Cost-aware Anytime Allocation。

不要求全部实现。

优先从最简单、可解释、可复现的方法开始。

不得直接把 UCB 或 Contextual Bandit 作为原创算法。

真正的潜在贡献应来自：

**面向 C2 结构化生成的 Prefix 级边际收益建模、计算成本估计和闭环预算分配机制。**

输出：

`reports/P58_adaptive_allocation_candidates.md`

`reports/P58_marginal_utility_definition.md`

---

# 六、P58-D：建立 Anytime Structured Generation

这是第二个重点。

研究固定预算下的生成质量曲线。

## D1. 核心问题

普通生成通常提前固定请求数量：

例如：

- 每个目标生成100条。
- 每个目标生成300条。
- 每个目标生成500条。

但不同目标和 Prefix 的生成难度可能不同。

Anytime Structured Generation 希望：

**随着计算预算逐步增加，生成结果能够持续改善，而且任何时刻都可以返回当前已有的合理唯一结构集合。**

## D2. 预算曲线

建立：

\[
Y(B)
\]

其中：

- \(B\)：累计计算预算。
- \(Y(B)\)：当前已经得到的合理唯一结构数量。

比较：

- 10% 预算。
- 25% 预算。
- 50% 预算。
- 75% 预算。
- 100% 预算。

预算比例必须在实验开始前冻结。

## D3. 边际收益

计算：

\[
\Delta Y(B)
=
Y(B+\Delta B)-Y(B)
\]

重点研究：

- 初始阶段的收益。
- 中间阶段的收益。
- 后期收益饱和。
- 重复结构比例。
- 重构失败比例。

如果后期新增合理唯一结构明显减少，可以研究提前停止。

但不能仅根据某个固定请求数后收益下降就宣称具有普遍规律。

## D4. 停止决策

候选停止条件：

1. 连续若干预算单位没有新增合理唯一结构。
2. 边际收益低于冻结阈值。
3. 预计继续生成的成本超过预期价值。
4. 当前结构集合已经达到预定目标。

阈值必须通过训练/验证历史请求确定。

不能在测试请求上选择最有利的停止点。

## D5. Anytime 评价

必须报告：

- 固定预算下合理唯一结构数。
- 固定预算下训练集外合理唯一结构数。
- 几何多样性。
- 形成能代理误差。
- 预算利用率。
- 提前停止比例。
- 被停止 Prefix 中实际潜在收益的上界分析。

最后一项如果无法通过历史完整轨迹验证，标记无法核实。

输出：

`reports/P58_anytime_generation_analysis.md`

`reports/P58_budget_quality_curves.md`

---

# 七、P58-E：研究结构风险与边际收益预测

自适应预算分配的核心在于预测：

**再给这个 Prefix 一点计算，它是否值得？**

不能只用模型置信度判断。

## E1. 候选特征

只使用推理时可观察信息：

### Prefix 特征

- Prefix Length。
- 当前语法阶段。
- 已声明节点数量。
- 已提交边数量。
- 剩余闭合预算。
- 当前合法 Token 数量。
- 原始 Token 熵。
- Top-1 概率。
- Top-p 候选变化。
- C2 被移除的概率质量（如果可以实时获取）。

### 历史结果特征

- 当前 Prefix 已产生的候选数。
- 已完成重构次数。
- 已产生合理结构数。
- 已产生唯一结构数。
- 已观察到的重复率。
- 已观察到的重构失败率。
- 已获得结构与当前结构库的距离。

### 计算成本特征

- 已用 GPU 时间。
- 已用 CPU 时间。
- 平均生成 Token 数。
- 平均重构时间。
- StructureMatcher 时间。

## E2. 风险分类

研究是否能够预测：

- 重构失败风险。
- 结构重复风险。
- 不合理结构风险。
- 低边际收益风险。

注意：

高风险不等于没有价值。

某些困难 Prefix 可能虽然失败率高，但一旦成功就能产生重要的新结构。

因此需要预测：

\[
\text{Expected Marginal Utility}
\]

而不只是：

\[
P(\text{Failure})
\]

## E3. CPU 预测器

允许：

- Logistic Regression。
- Gradient Boosting。
- Random Forest。
- LightGBM（环境允许时）。
- 简单 Survival Model。

训练和验证必须按照 Crystal Group 隔离。

同一个晶体的不同 Prefix 不得分散到训练和验证集。

## E4. 重要限制

P55 已证明 C2 约束活跃程度不是 K=2 MTP 收益的独立解释。

因此本阶段可以将 C2 约束压力作为一个调度特征，但不能预设它是决定生成价值的核心指标。

必须检查它相对其他特征是否具有独立预测增量。

输出：

`reports/P58_prefix_utility_prediction.md`

`reports/P58_risk_prediction_analysis.md`

---

# 八、P58-F：历史轨迹离线回放

这是本阶段最重要的实验。

不能只训练一个 CPU 预测器，然后报告 AUC。

必须通过历史生成轨迹，模拟固定计算预算下的资源分配。

## F1. 预算分配对照

至少比较：

B0：FIFO。

B1：Round Robin。

B2：Uniform Allocation。

B3：简单成本排序。

B4：P56 原始复杂排序。

B5：Greedy Marginal Utility。

B6：UCB Allocation。

B7：Contextual Bandit Allocation（只有数据支持时）。

B8：Oracle Upper Bound。

B8 使用完整历史结果计算，只作为不可部署的理论上限。

不能将 Oracle 结果称为算法收益。

## F2. 公平预算

统一比较：

- 25% 总预算。
- 50% 总预算。
- 75% 总预算。
- 100% 总预算。

每种方法必须使用相同的：

- 历史 Prefix 集合。
- 候选结果支持范围。
- GPU 成本口径。
- CPU 成本口径。
- StructureMatcher。
- 合理性标准。
- 唯一性判定。

## F3. 历史轨迹限制

必须区分：

1. 已经观察到的候选。
2. 通过生成但尚未重构的候选。
3. 已经重构的候选。
4. 已经完成结构匹配的候选。
5. 没有被实际生成的候选。

不能假设未生成的候选已经存在。

如果历史数据只记录了最终候选池，没有记录生成顺序和计算成本，就不能可信地回放 Prefix 级生成调度。

必须标记数据支持不足。

## F4. 反事实回放

调度策略只能使用当前时刻以前已经观察到的信息。

禁止：

- 提前查看后续候选质量。
- 使用未来结构指纹。
- 使用未来重构结果。
- 使用最终合理唯一数量。
- 根据完整候选池提前知道哪些结构是新颖的。

Oracle 单独报告。

## F5. 两阶段预算

分别研究：

### GPU 生成预算分配

决定哪个 Prefix 继续采样。

### CPU 重构预算分配

决定哪些候选优先重构和匹配。

两种预算分开统计。

不能用 CPU 重构调度的收益冒充 GPU 生成效率提升。

如果两个预算都能够有效分配，可以再研究联合预算。

## F6. 回放指标

主要指标：

- 合理唯一结构数量。
- 训练集外合理唯一结构数量。
- 每单位 GPU 时间合理唯一结构。
- 每单位端到端时间合理唯一结构。
- 几何多样性。
- 结构重复率。
- 重构成功率。
- 属性代理误差。

重点比较：

B5/B6 相对 B3 简单成本排序是否具有独立收益。

如果无法超过简单成本排序，不再继续开发复杂策略。

输出：

`reports/P58_historical_replay.md`

`reports/P58_budget_policy_comparison.md`

`reports/P58_budget_replay_statistics.csv`

---

# 九、P58-G：双预算联合分配

只有 GPU 预算和 CPU 预算分别出现有效信号时才研究。

候选：

\[
B_{\mathrm{total}}
=
B_{\mathrm{GPU}}+
\gamma B_{\mathrm{CPU}}
\]

调度器需要同时考虑：

- 当前 Prefix 的生成价值。
- 候选重构成本。
- 已观察到的重复率。
- 已观察到的失败率。
- 当前 GPU 负载。
- 当前 CPU Worker 负载。

但不能只用静态排序决定整个队列。

研究：

**生成和重构两个阶段之间的闭环反馈。**

例如：

1. Prefix A 生成一个候选。
2. CPU 重构发现结构合理且新颖。
3. A 的后续边际收益得到更新。
4. 调度器重新分配后续 GPU 预算。
5. Prefix B 如果连续重复或失败，则降低优先级。
6. 但仍保留最小探索预算，避免过早放弃潜在新颖结构。

必须研究：

- GPU 空闲时是否值得提前生成。
- CPU 积压时是否应该减缓生成。
- 已有候选是否应该优先重构。
- 如何避免 CPU 队列堵塞 GPU。
- 如何避免 GPU 生成速度远快于 CPU 评价速度。

这属于资源调度问题，不是改变模型本身。

输出：

`reports/P58_joint_budget_allocation.md`

---

# 十、P58-H：与历史方法的新颖性审计

必须检索并比较：

- Anytime Algorithms。
- Budgeted Search。
- Adaptive Computation Time。
- Contextual Bandits for Search。
- Best-arm Identification。
- Active Sampling。
- Cost-sensitive Scheduling。
- Speculative Search。
- Adaptive Inference。
- Test-time Compute Allocation。
- Budgeted Bayesian Optimization。
- Sequential Decision Making for Generation。

必须重点检索2024—2026年相关研究。

每篇记录：

- 正式论文链接。
- 作者。
- 年份。
- 会议或期刊。
- GitHub。
- 是否有训练代码。
- 核心数学机制。
- 决策变量。
- 计算预算定义。
- 是否有真实部署。
- 与 P56 的区别。
- 与 P58 的区别。

不能将普通 UCB、Contextual Bandit 或 Anytime 算法直接宣称为原创。

需要明确：

**P58 的候选创新是否在于面向 SLICES 结构化生成的 Prefix 级边际收益建模和生成—重构闭环预算控制。**

如果已有工作完全覆盖，准确定位为领域算法适配。

输出：

`reports/P58_literature_audit.md`

`reports/P58_novelty_audit.md`

---

# 十一、P58-I：严格控制 C0/C2

本阶段所有回放必须分别分析 C0 和 C2。

C2 是主要目标。

C0 用于检查策略是否依赖 C2 的结构约束。

不得修改：

- C0。
- C2。
- Parser。
- 合法集合。
- 动态端点引用。
- 闭合预算。
- 首 EOS 读取。
- StructureMatcher。

统一使用历史冻结版本。

重点比较：

1. C0 固定预算收益。
2. C2 固定预算收益。
3. C0/C2 几何多样性。
4. C0/C2 训练集外结构。
5. C0/C2 代理属性误差。

不能只报告 C2。

---

# 十二、P58-J：统计与预注册

在查看主要测试结果前生成：

`reports/P58_preregistered_analysis.md`

## J1. 数据划分

以 Crystal Group 为单位。

同一晶体不同 Prefix 和不同 SLICES 序列化不能跨训练、验证和测试集。

如果存在多个历史训练 Seed，分别报告。

不能把同一个模型的多个请求当成独立训练 Seed。

## J2. 主要终点

主要终点：

**固定 GPU 生成预算下的合理唯一结构数量。**

次要终点：

- 训练集外合理唯一结构数量。
- 每 GPU 小时合理唯一结构。
- 几何多样性。
- 完整流水线吞吐。

## J3. 置信区间

使用 Crystal Group Bootstrap。

每次 Bootstrap 重新计算：

- 结构合理性。
- 结构去重。
- 合理唯一结构数量。
- 几何多样性。

不能只对最终汇总数字进行普通 Bootstrap。

## J4. 多重比较

不同策略、不同预算、不同解码模式需要进行多重比较控制。

主要比较预先冻结：

B5 vs B3。

B6 vs B3。

B5 vs B4。

不能事后选择表现最好的基线。

---

# 十三、P58-K：GO / CONDITIONAL GO / STOP

## GO：允许进入 P59 单 Seed GPU Pilot

必须同时满足：

1. 历史轨迹支持真正的 Prefix 级动态调度。
2. 有可靠的逐候选成本。
3. 策略没有使用未来结果。
4. 固定预算下比简单成本排序获得更多合理唯一结构。
5. 训练集外结构不退化。
6. 几何多样性通过护栏。
7. 形成能代理误差没有明显恶化。
8. C0/C2 均有合理解释。
9. 完整流水线成本能够实测。
10. 与 P56 双预算机制有明确差异。

建议实际收益门：

相对简单成本排序，合理唯一结构至少提高3%，并且95% CI 下界大于零。

如果数据规模不足以检验3%差异，明确标记 INCONCLUSIVE，不放行。

## CONDITIONAL GO

如果：

- 动态调度机制有理论和历史证据。
- 回放结果为正。
- 但样本覆盖不足或置信区间较宽。

允许继续补充 CPU 机制验证。

不允许启动 GPU Pilot。

## STOP

如果：

- 复杂调度不优于简单成本排序。
- 结果依赖未来信息。
- 历史轨迹无法支持 Prefix 级回放。
- 预算优势来自 CPU Worker 数量变化。
- 只提高重构效率，没有提高生成侧效率。
- 几何多样性明显退化。
- 形成能代理误差明显恶化。

停止当前候选。

不能通过增加请求数、修改预算阈值或事后调整效用函数强行 GO。

---

# 十四、P58-L：P59 最小可行实验预案

只有 P58 通过后才准备 P59。

P59 单 Seed Pilot 对照：

- S0：普通固定预算 C2。
- S1：简单成本排序。
- S2：P56 复杂排序。
- S3：P58 自适应边际收益调度。

所有方法使用：

- 相同基础 Checkpoint。
- 相同请求。
- 相同总 GPU 预算。
- 相同 CPU 重构预算。
- 相同 C2。
- 相同 StructureMatcher。

评价：

- 合理唯一结构。
- 训练集外合理唯一结构。
- 几何多样性。
- 属性代理误差。
- GPU 利用率。
- CPU 利用率。
- 每分钟合理唯一结构。

不得将模拟回放结果当成真实 GPU 实验。

不提前启动 P59。

输出：

`reports/P58_P59_execution_plan.md`

---

# 十五、P58-M：compute-2 资源纪律

服务器：

`compute-2`

本阶段严格 CPU Only。

GPU 使用：

0 GPU·h。

不得：

- CUDA。
- GPU Forward。
- GPU Backward。
- GPU Inference。
- 新结构生成。
- MatterGPT 训练。
- DFT。

允许：

- Python。
- PyTorch CPU。
- NumPy。
- SciPy。
- Pandas。
- NetworkX。
- pymatgen。
- StructureMatcher。
- CPU 轻量预测器。

开始前：

```bash
nvidia-smi
lscpu
free -h
df -h
```

不得影响其他任务。

P14—P57 历史文件全部只读。

新建：

`experiments/P58_adaptive_compute_allocation/`

---

# 十六、P58-N：交付物

生成：

1. `reports/P58_historical_mechanism_audit.md`
2. `reports/P58_P56_budget_reaudit.md`
3. `reports/P58_mechanism_novelty_matrix.md`
4. `reports/P58_compute_budget_model.md`
5. `reports/P58_pipeline_cost_attribution.md`
6. `reports/P58_prefix_trace_audit.md`
7. `reports/P58_prefix_cost_coverage.md`
8. `reports/P58_generation_trace_manifest.md`
9. `reports/P58_adaptive_allocation_candidates.md`
10. `reports/P58_marginal_utility_definition.md`
11. `reports/P58_anytime_generation_analysis.md`
12. `reports/P58_budget_quality_curves.md`
13. `reports/P58_prefix_utility_prediction.md`
14. `reports/P58_risk_prediction_analysis.md`
15. `reports/P58_historical_replay.md`
16. `reports/P58_budget_policy_comparison.md`
17. `reports/P58_budget_replay_statistics.csv`
18. `reports/P58_joint_budget_allocation.md`
19. `reports/P58_literature_audit.md`
20. `reports/P58_novelty_audit.md`
21. `reports/P58_preregistered_analysis.md`
22. `reports/P58_P59_execution_plan.md`
23. `reports/P58_decision.md`
24. `reports/P58_experiment_summary.csv`

保存：

- P56 历史预算调度源码。
- 历史 Prefix Manifest。
- 历史生成轨迹。
- 逐候选成本。
- CIF 重构耗时。
- StructureMatcher 耗时。
- 合理性结果。
- 结构指纹。
- 结构重复结果。
- 训练集外唯一性结果。
- CPU 预测器。
- 离线回放代码。
- 预算曲线。
- 统计脚本。
- 文献记录。
- 输入 SHA256。
- 输出 SHA256。

---

# 十七、最终必须回答的问题

1. P56 的双预算调度具体解决了什么问题？
2. P56 是否已经包含 Prefix 级动态生成分配？
3. 当前历史数据是否足够支持闭环预算回放？
4. 不同 Prefix 的边际生成收益是否存在明显差异？
5. 边际收益能否从当前 Prefix 预测？
6. 连续重复和失败是否能够预测收益饱和？
7. 简单成本排序是否已经足够好？
8. 复杂排序能否真正超过简单成本排序？
9. 是否能动态分配 GPU 生成预算？
10. 是否能动态分配 CPU 重构预算？
11. 两种预算是否需要联合控制？
12. Anytime 曲线是否具有稳定收益？
13. 是否能够在固定预算下提高合理唯一结构？
14. 是否能够保持训练集外结构？
15. 是否能够保持几何多样性？
16. 是否能够保持属性控制？
17. C0 和 C2 是否具有不同的最优调度策略？
18. 是否与 DPP、DBS、MAP-Elites 和 P56 重复？
19. 是否具有独立的计算机算法创新潜力？
20. 是否值得进入 P59 GPU Pilot？

---

# 十八、严格执行纪律

1. P14—P57 历史文件只读。
2. 不覆盖历史 Checkpoint。
3. 不修改 C0。
4. 不修改 C2。
5. 不修改 Parser。
6. 不修改 Tokenizer。
7. 不启动 GPU。
8. 不训练 MatterGPT。
9. 不生成新 SLICES。
10. 不开展 DFT。
11. 不扩大材料数据库。
12. 不使用未经认证的旧 Alex 数据。
13. 不重复 P31 DPP。
14. 不重复 P32 DBS。
15. 不重复 P34 MAP-Elites。
16. 不重复 P56 静态复杂排序。
17. 不使用未来候选结果决定当前调度。
18. 不将 Oracle 上限当作可部署收益。
19. 不将 CPU 模拟加速称为 GPU 实测加速。
20. 不把 CPU 重构优化称为 GPU 生成优化。
21. 不改变历史 StructureMatcher 参数。
22. 不删除失败请求。
23. 不使用测试集调整策略。
24. 不将代理属性评价称为 DFT。
25. 不把请求级统计当成训练 Seed 统计。
26. 不因为复杂算法名称而宣称原创。
27. 不为了获得 GO 而修改预注册门槛。
28. 所有历史和新增文件必须通过 SHA256 核验。

---

# 十九、最终研究定位

第一核心算法候选：

**SLICES 动态端点引用与闭合预算约束解码。**

已有训练方法：

**标准 K=2 Parallel MTP。**

GA-SRM：

P57-B STOP，不启动 P58 三 Seed 训练。

第二核心算法：

尚未确定。

P58 的目标是研究：

**面向结构化晶体生成的 Prefix 级自适应计算预算分配，在固定计算资源下最大化合理唯一结构的产出。**

本轮必须先证明：

- 历史轨迹足够完整。
- Prefix 边际收益确实不同。
- 收益能够在不使用未来信息的情况下预测。
- 动态调度能够超过简单成本排序。
- 计算收益不是来自改变 CPU/GPU 资源口径。
- 与已有 DPP、DBS、MAP-Elites 和 P56 有明确机制区别。

如果这些条件通过，才进入 P59 单 Seed GPU Pilot。

如果失败，明确 STOP，不再围绕相同的静态排序算法反复修改。

**现在开始执行 P58。首先审计 P56 双预算调度的真实实现，再恢复历史 Prefix 级生成和重构轨迹，完成 CPU 离线回放。不要只输出计划，必须实际执行。**