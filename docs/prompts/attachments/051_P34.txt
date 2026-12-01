# P34：基于 MAP-Elites 的质量多样性搜索与基于可验证奖励的 GRPO 生成优化

## 一、研究目标

项目目录：

`@PROJECT_ROOT@`

毕业论文：

《基于深度学习的材料逆向生成》

本阶段研究两个独立的计算机算法方向。

### 方向 A：MAP-Elites Quality-Diversity Search

参考：

Quality-Diversity through AI Feedback

ICLR 2024。

论文：
https://arxiv.org/abs/2310.13032

项目：
https://qdaif.github.io/

辅助实现：
https://github.com/icaros-usc/pyribs

研究目标：

利用 MAP-Elites 维护高质量、多样化的 SLICES 候选档案，通过 MatterGPT 的 Prefix Completion 和 C2 约束解码不断产生新候选，探索 C2 当前生成分布未充分覆盖的几何结构区域。

核心问题：

1. C2 的几何多样性为什么下降？
2. MAP-Elites 能否持续探索新的三维结构区域？
3. 基于已有 Elite 的 Prefix Completion 能否产生新的合理晶体？
4. MAP-Elites 是否优于随机采样、Greedy Diversity 和 k-Medoids？
5. 固定候选生成预算下，能否提高几何覆盖率和合理唯一结构数量？

### 方向 B：GRPO（Group Relative Policy Optimization）

参考：

DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models

论文：
https://arxiv.org/abs/2402.03300

训练工具：
https://github.com/huggingface/trl

研究目标：

利用 MatterGPT 对相同属性条件生成的多个候选，通过 C2、SLICES Parser 和三维结构重构得到可验证奖励，再使用 GRPO 优化生成策略。

核心问题：

1. 结构重构结果能否形成足够稳定的组内奖励差异？
2. GRPO 是否能够提高合理结构生成概率？
3. GRPO 是否优于普通 MLE 和 Positive-only RFT？
4. GRPO 是否能够保持几何多样性？
5. 在不依赖不可靠属性代理奖励的情况下，能否改善完整序列生成？

### 两条路线的关系

MAP-Elites：

- 作用于候选生成和搜索阶段。
- 不要求修改生成模型参数。
- 重点改善生成空间覆盖和多样性。

GRPO：

- 作用于模型训练阶段。
- 更新 MatterGPT 参数。
- 重点改善生成策略本身。

两条路线必须独立验证。

不得一开始组合。

新实验目录：

`experiments/P34_mapelites_grpo/`

P14—P33 的历史数据、Checkpoint 和报告全部只读。

---

# 二、P34-A：MAP-Elites 质量多样性搜索

## A1. 历史结果审计

首先读取：

- `experiments/P30_constrained_curriculum/reports/P30_constrained_decoding_comparison.md`
- `experiments/P30_constrained_curriculum/reports/P30_diversity_analysis.md`
- `experiments/P30_constrained_curriculum/reports/P30_parallel_throughput.md`
- `experiments/P31_dpp_dpo/reports/P31_dpp_selection_results.md`
- `experiments/P31_dpp_dpo/reports/P31_diversity_analysis.md`
- `experiments/P32_mrt_graph_dbs/reports/P32_decision.md`
- `experiments/P33_exact_speculative_decoding/reports/P33_decision.md`

当前关键结果：

| 指标 | C0 | C2 |
|---|---:|---:|
| 合理结构/300 | 83 | 247 |
| 合理且唯一结构/300 | 83 | 246 |
| 每分钟合理唯一结构 | 77.2 | 173.9 |
| 几何平均指纹距离 | 0.451 | 0.351 |

C2 的结构产出显著提高，但平均几何指纹距离只有 C0 的 77.7%。

P31 已验证：

- DPP 优于 Best-of-N 的部分指标。
- 但不如 Greedy Diversity。
- 不如 k-Medoids。
- 未证明整体质量—多样性优势。

因此：

**本阶段不再继续 DPP，也不重新优化 DPP Kernel。**

重点研究持续生成式的 Quality-Diversity Search。

## A2. 原始 MAP-Elites 算法审计

实际检查：

1. Quality-Diversity through AI Feedback 论文。
2. QDAIF 项目。
3. pyribs 官方实现。
4. MAP-Elites 原始算法。
5. CVT-MAP-Elites。
6. Archive 更新机制。
7. Behavior Descriptor。
8. Quality Score。
9. Mutation Operator。
10. Archive Coverage。
11. QD-Score。
12. Novelty。

必须区分：

- 原始 MAP-Elites。
- QDAIF 的语言模型变异机制。
- pyribs 提供的通用搜索框架。
- 我们针对 SLICES 的候选生成与变异机制。

不能把普通候选去重称为 MAP-Elites。

不能只建立一个候选排序表，就声称完成了质量多样性搜索。

输出：

`reports/P34_mapelites_source_audit.md`

## A3. 建立 SLICES Behavior Descriptor

这是 MAP-Elites 的关键。

必须使用经过验证的三维结构特征，而不是简单的字符串长度或元素计数。

优先复用：

- P30 的结构指纹。
- P30 的几何距离。
- StructureMatcher。
- 已验证的晶体结构特征提取代码。

### 第一版建议

先使用低维行为描述符。

可以从以下候选中筛选：

1. 结构指纹的 PCA 坐标。
2. 几何近邻距离统计。
3. 配位数分布。
4. 几何指纹的低维嵌入。
5. 周期性结构特征。

建议第一版使用：

**经过训练集数据拟合的几何指纹 PCA + 两维行为描述符。**

具体流程：

```text
训练集高可信晶体
        │
        ▼
结构指纹提取
        │
        ▼
PCA 降维
        │
        ▼
二维 Behavior Descriptor
        │
        ▼
MAP-Elites Archive
```

注意：

- PCA 只能使用训练集拟合。
- Validation 和 Test 不得参与 PCA 拟合。
- 不能用测试集调整网格范围。
- 不要只使用元素组成。
- 不要将序列长度作为主要几何描述符。
- 不允许把同一晶体的不同 SLICES 视图当作不同晶体占据不同 Archive Cell。

### 描述符质量审计

检查：

- 同一结构不同等价 SLICES 是否落入同一 Cell 或相近区域。
- 不同结构是否能够形成可区分的区域。
- 结构距离与 Descriptor Distance 的相关性。
- PCA 前后几何距离保留程度。
- 网格分辨率变化的影响。

如果 PCA 表征不能保留几何差异，尝试 P30 已验证的其他低维几何描述符。

不要为了提高 Archive Coverage 随意调整描述符。

输出：

`reports/P34_behavior_descriptor_audit.md`

## A4. 定义候选质量函数

第一版只使用可靠、可直接核验的结构质量。

定义：

\[
Q(S)=
\begin{cases}
1,&S\text{ 通过全部合理结构检查}\\
0,&S\text{ 未通过}
\end{cases}
\]

合理结构必须经过：

1. 首 EOS 截断。
2. SLICES Parsing。
3. C2 检查。
4. 周期图验证。
5. CIF Reconstruction。
6. StructureMatcher。
7. 既定合理结构评价。

第一版不使用形成能代理模型作为主要 Archive Quality。

原因：

P28 只有一个通过有限验证的形成能代理评价器，第二个评价器未通过门槛。

因此，当前不适合让 MAP-Elites 直接优化形成能代理分数。

### Elite 更新规则

同一个 Archive Cell 内：

- 优先保留合理且唯一结构。
- 如果多个候选均合理，使用预先确定的质量排序规则。
- 第一版可以全部合理结构等权。
- 后续可单独比较模型 Log Probability，但不得将其解释为真实材料质量。

不能因为某个结构模型概率高，就自动认定它更优。

## A5. 设计 SLICES 专用 Mutation Operator

这是本方向最重要的算法设计。

不能直接使用自然语言文本编辑操作随机打乱 SLICES Token。

所有变异必须保留合法 Prefix，并使用 MatterGPT 完成后续生成。

### M0：Fresh C2 Sampling

直接使用 MatterGPT + C2 生成新候选。

作为 MAP-Elites 的初始候选来源和主要对照。

### M1：Elite Prefix Completion

从 Archive 中随机选择一个 Elite：

\[
S_{\mathrm{elite}}
\]

选择一个经过 Parser 检查的合法前缀：

\[
P=S_{\mathrm{elite}}[:t]
\]

将该 Prefix 输入 MatterGPT：

\[
S_{\mathrm{new}}
\sim P_\theta(S|P,c)
\]

使用 C2 完成后续生成。

### M2：Variable-prefix Mutation

从同一个 Elite 选择不同位置的 Prefix：

- 25%。
- 50%。
- 75%。

重新生成剩余后缀。

所有 Prefix 必须是 Parser 可以正确恢复状态的边界。

不能在未完成 Token 或无法恢复图状态的位置截断。

### M3：Archive-guided Restart

从 Elite 选择一个合法 Prefix，但在后续生成时重新采样不同的 Temperature 和 Sampling Random Seed。

不修改目标条件和 C2 规则。

### 变异公平性

所有方法使用相同：

- 目标条件。
- Checkpoint。
- C2 规则。
- Sampling 参数范围。
- 最大 Token 数。
- 候选生成预算。

如果某种变异需要更长序列，必须报告其额外 Token 成本。

不得把生成更多 Token 带来的搜索机会增加归因于算法本身。

## A6. MAP-Elites Archive 实现

使用：

\[
A[b_1,b_2]
\]

表示二维行为网格中的 Elite Archive。

每个 Cell 只保存一个代表结构。

候选生成后：

1. 执行首 EOS 截断。
2. 执行 SLICES 解析。
3. 执行三维结构重构。
4. 计算结构质量。
5. 计算 Behavior Descriptor。
6. 映射到 Archive Cell。
7. 判断是否更新 Elite。

伪代码：

```python
archive = initialize_archive()

while budget_remaining:
    elite = select_elite(archive)

    prefix = sample_valid_prefix(elite)

    candidate = mattergpt.complete(
        prefix=prefix,
        condition=target_condition,
        decoder="C2"
    )

    structure = reconstruct(candidate)

    if not is_reasonable(structure):
        continue

    descriptor = describe(structure)
    cell = map_to_cell(descriptor)

    if is_better(candidate, archive[cell]):
        archive[cell] = candidate
```

这是接口示意，实际实现必须检查：

- C2 Parser 状态恢复。
- Prefix Graph State。
- EOS。
- KV Cache。
- 生成结束条件。
- Archive Cell 更新。
- 重复结构处理。

### 重要要求

MAP-Elites 不是只维护唯一字符串。

必须按照晶体结构身份去重。

同一晶体的不同 SLICES 表示不能占据多个 Archive Cell。

## A7. 建立对照实验

设置：

| 编号 | 方法 | 作用 |
|---|---|---|
| Q0 | C2 Random Sampling | 基线 |
| Q1 | C2 + Greedy Diversity | P31 强基线 |
| Q2 | C2 + k-Medoids | P31 强基线 |
| Q3 | MAP-Elites + Fresh Sampling | 验证 Archive 本身 |
| Q4 | MAP-Elites + Elite Prefix Completion | 验证前缀变异 |
| Q5 | MAP-Elites + Variable-prefix Mutation | 验证变异跨度 |

主要比较：

Q4、Q5 与 Q0、Q1、Q2。

不能只证明 MAP-Elites 优于随机采样。

### 固定预算

每种方法分别限制：

- 生成请求数。
- Target Model Forward 数量。
- 总生成 Token 数。
- CPU 重构数量。
- GPU Hours。
- 总墙钟时间。

至少报告：

1. Equal Candidate Budget。
2. Equal Token Budget。
3. Equal Wall-clock Budget。

如果无法同时完全匹配，分开报告。

## A8. MAP-Elites 评价指标

### 质量

- 合理结构数量。
- 合理结构比例。
- CIF Reconstruction Success。
- 唯一晶体数量。

### 多样性

- Archive Coverage。
- QD-Score。
- 几何平均指纹距离。
- 几何最近邻距离。
- 几何结构簇数量。
- 结构新颖性。
- 训练集外合理结构数量。

### 搜索效率

- 每生成 100 个候选新增多少 Elite。
- Archive Coverage 随预算变化。
- 新增结构区域的发现速度。
- 每分钟新增合理唯一结构。
- 每分钟新增 Archive Cell。

### 防止虚假多样性

必须分别统计：

- 字符串唯一性。
- SLICES 规范化唯一性。
- 三维结构唯一性。
- 几何指纹差异。

不能把同一晶体的不同序列表示当作新的结构。

### 对照公平性

所有方法必须在相同生成预算下比较。

MAP-Elites 如果产生更多候选，不得直接用候选总数量与其他方法比较。

## A9. P34-A 放行条件

GO：

1. MAP-Elites 能持续发现新的合理结构。
2. Archive Coverage 随搜索预算稳定增长。
3. 优于 C2 Random Sampling。
4. 优于 Greedy Diversity 或 k-Medoids 中至少一个强基线。
5. 合理结构比例没有明显下降。
6. 几何多样性改善。
7. 不是简单增加生成 Token 或候选数量导致的收益。
8. 端到端搜索效率合理。

CONDITIONAL GO：

Archive Coverage 有改善，但端到端成本偏高，允许优化搜索调度。

STOP：

- Archive 长时间不再增长。
- 只增加字符串数量。
- 不增加真正的独立晶体。
- 不优于 Greedy Diversity。
- 合理结构比例下降明显。
- 搜索成本过高。

---

# 三、P34-B：GRPO 可验证奖励强化学习

## B1. 原始 GRPO 算法审计

实际检查：

DeepSeekMath：

https://arxiv.org/abs/2402.03300

Hugging Face TRL：

https://github.com/huggingface/trl

重点审计：

1. Group Sampling。
2. Reward Normalization。
3. Group Relative Advantage。
4. Clipped Policy Objective。
5. KL Regularization。
6. Reference Policy。
7. Token-level Importance Ratio。
8. EOS 与 Padding Mask。
9. Policy Update。
10. 训练稳定性。

必须区分：

- 原始 GRPO。
- PPO。
- RFT。
- 普通序列级风险训练。
- 我们针对 MatterGPT 的奖励适配。

不能只对多个候选的 Loss 做归一化，就声称实现了 GRPO。

### MatterGPT 兼容性

先检查：

- MatterGPT 是否能通过 Hugging Face Transformers 加载。
- 当前模型是否兼容 TRL 的 GRPOTrainer。
- C2 自定义 Logits Mask 能否集成。
- 是否能够记录生成时的完整 Token Log Probability。
- 是否能够正确计算 Reference Log Probability。
- 是否支持变长序列和 EOS。
- 是否能够保持 C2 约束状态。

如果不兼容，不要强行套用 TRL。

可以参考 TRL 的数学目标，在现有 PyTorch 训练代码中实现。

必须记录与原始 GRPO 的差异。

## B2. 首先审计奖励分布

这是 GRPO 的第一道门。

当前可直接使用的奖励：

C2 和 SLICES 三维重构后端提供的确定性结构评价。

不使用形成能代理模型作为主要 GRPO 奖励。

不使用未经核实的 DFT 结果。

### 主要奖励

第一版使用：

\[
R(S)=
\begin{cases}
1,&S\text{ 是合理且可重构的结构}\\
0,&\text{其他情况}
\end{cases}
\]

必须沿用 P30 的冻结结构合理性标准。

不能为了提高奖励方差修改合理结构判定口径。

### 辅助奖励分析

统计各阶段的结果：

- Syntax Validity。
- Parse Success。
- Periodic Graph Validity。
- Reconstruction Success。
- Reasonable Structure。

这些指标可以用于分析，但第一版不要随意拼接多个奖励权重。

如果希望测试分阶段奖励，必须作为独立消融。

## B3. Group Reward Variance Audit

对同一个条件生成 G 个候选。

建议先检查：

\[
G\in\{4,8,16\}
\]

对每组计算：

\[
\mu_R=\frac1G\sum_iR_i
\]

\[
\sigma_R^2=
\frac1G\sum_i(R_i-\mu_R)^2
\]

组内优势：

\[
A_i=
\frac{R_i-\mu_R}
{\sigma_R+\epsilon}
\]

统计：

1. 全成功组比例。
2. 全失败组比例。
3. 有效奖励方差组比例。
4. 不同条件下的奖励分布。
5. 不同晶系下的奖励分布。
6. C0 与 C2 的奖励方差。
7. 不同 Checkpoint 的奖励方差。

特别注意：

C2 已经消除了部分语法错误和节点覆盖错误。

因此 C2 采样组可能缺少足够奖励差异。

必须同时检查：

- C0 采样的奖励分布。
- C2 采样的奖励分布。

不能预设 C2 一定更适合 GRPO。

### GO 条件

如果大多数 Group 都是全成功或全失败，没有有效相对奖励信号，则当前 GRPO 任务标记 BLOCKED。

不得人为增加不可靠奖励制造方差。

输出：

`reports/P34_grpo_reward_variance.md`

## B4. 数据和条件设计

使用 P26 可信形成能工程训练数据。

优先从训练集采样形成能目标条件。

每个 Group 内所有候选必须使用完全相同的：

- 形成能目标。
- 晶系条件。
- 其他原始模型条件。
- Checkpoint。
- Sampling 配置。

不同 Group 可以对应不同训练条件。

验证集和测试集不得用于训练奖励。

生成候选必须进行结构级去重。

与冻结验证集、测试集重合的结构不得作为新训练样本。

### 奖励边界

第一版只优化结构合理性。

形成能代理预测只作为辅助评价。

不能把代理 MAE 加入主要 GRPO 奖励。

原因：

当前形成能评价器只有有限验证证据，不能作为唯一强化学习奖励。

## B5. GRPO 目标函数

严格复现原始 GRPO 的组内相对优势和策略更新机制。

参考表达：

\[
\rho_{i,t}(\theta)=
\frac{
\pi_\theta(s_{i,t}|s_{i,<t},c)
}{
\pi_{\mathrm{old}}(s_{i,t}|s_{i,<t},c)
}
\]

\[
A_i=
\frac{R_i-\operatorname{mean}(R)}
{\operatorname{std}(R)+\epsilon}
\]

使用带 Clip 的策略目标：

\[
L_{\mathrm{GRPO}}
=
-\mathbb E
\left[
\min
\left(
\rho_{i,t}A_i,
\operatorname{clip}(\rho_{i,t},1-\epsilon_c,1+\epsilon_c)A_i
\right)
\right]
+
\beta D_{\mathrm{KL}}
\]

具体 Token 求和、归一化、KL 估计和 Mask 必须以原始论文及官方实现为准。

不能只使用上面的简化公式替代完整 GRPO。

### C2 与概率分布一致性

如果使用 C2 生成 Rollout：

必须在 GRPO 训练时对同一 Prefix 应用相同 C2 Mask。

生成概率、Old Policy Log Probability、Current Policy Log Probability 必须来自同一个约束后的概率分布。

不能用 C2 采样，却用未经 C2 Mask 的全词表概率计算策略比率。

如果使用 C0 生成 Rollout，则整套训练必须按照 C0 的无约束目标分布计算。

第一版分别进行奖励方差审计，再选择主要训练协议。

不得将两种分布混在一个未定义的 GRPO 目标中。

## B6. GRPO 防止模式坍缩

必须监控：

- Policy KL。
- Entropy。
- Token Distribution。
- 平均序列长度。
- EOS 位置。
- 结构唯一性。
- 几何多样性。
- 不同元素组成比例。
- 不同晶系比例。

GRPO 可能使模型过度偏好少数容易成功的结构。

如果合理结构率提高但几何多样性明显下降，不能直接判定成功。

第一版使用保守 KL 约束。

不允许在实验中途随意调整 KL 权重以追求有利结果。

## B7. 建立训练对照

设置：

| 编号 | 方法 | 目的 |
|---|---|---|
| R0 | 原始 M1 | 冻结基线 |
| R1 | MLE 继续训练 | 排除继续训练收益 |
| R2 | Positive-only RFT | 排除成功样本监督收益 |
| R3 | GRPO | 验证组内相对奖励优化 |

R1、R2、R3 必须使用相同初始化。

特别比较：

\[
R3\quad \text{vs}\quad R2
\]

只有 GRPO 优于 RFT，才能证明强化学习的相对奖励机制具有独立价值。

如果 GRPO 只优于原始模型，却不优于 RFT，不通过独立创新门槛。

### 训练预算

首先进行单 Seed Pilot。

建议使用保守预算。

所有实验记录：

- Optimizer Updates。
- Rollout 数量。
- 每个 Group 的候选数量。
- 有效监督 Token。
- GPU Hours。
- Reward Mean。
- Reward Std。
- Policy KL。
- Entropy。

GRPO 的 Rollout 成本必须计入总算力。

不能只计算反向训练时间。

## B8. GRPO 生成评价

训练后统一使用：

- C0。
- C2。

每个模型使用相同目标条件和 Sampling Seed。

评价：

1. Reasonable Structure Rate。
2. Unique Valid Structures。
3. Training-set-excluded Valid Structures。
4. Reconstruction Success。
5. Geometric Diversity。
6. Novelty。
7. Formation Energy Proxy MAE。
8. Target Hit Rate。
9. 合理结构中的属性命中率。
10. 每分钟合理且唯一结构产出。

属性评价必须注明是代理预测。

不得将代理结果表述为 DFT 结论。

## B9. GRPO 放行条件

GO：

1. 有效奖励方差组比例足够。
2. GRPO 训练稳定。
3. 优于同预算 MLE。
4. 优于 Positive-only RFT。
5. 合理且唯一结构产出改善。
6. 三个 Seed 方向一致。
7. 几何多样性没有明显恶化。
8. C0/C2 至少一个产生可靠收益，另一个没有严重退化。
9. Rollout 成本合理。

CONDITIONAL GO：

如果 GRPO 改善结构有效率，但多样性或属性控制证据不足，可以进行有限补充验证。

STOP：

- 奖励方差不足。
- 训练不稳定。
- 不优于 RFT。
- 只提高训练奖励。
- 结构多样性明显下降。
- 形成能控制明显退化。
- Rollout 成本超过收益。

---

# 四、P34-C：两条路线的独立执行顺序

严格执行：

### 第一阶段：MAP-Elites CPU 首检

完成：

- 原始算法审计。
- Behavior Descriptor。
- Archive 构建。
- Prefix Completion。
- 变异算子。
- 固定预算对照。

不需要 GPU 正式训练。

### 第二阶段：GRPO 奖励分布审计

使用现有 Checkpoint 和训练条件。

分别采样 C0、C2 候选。

检查奖励方差和有效 Group 比例。

不训练模型。

### 第三阶段：MAP-Elites 小规模搜索

如果 CPU 首检通过：

使用一张空闲 GPU 进行小规模 C2 Prefix Completion。

比较：

- C2 Random。
- Greedy Diversity。
- MAP-Elites。

### 第四阶段：GRPO 单 Seed Pilot

只有奖励方差通过：

才启动 GPU 训练。

先比较：

- MLE。
- RFT。
- GRPO。

### 第五阶段：独立 GO / STOP

分别给出：

- MAP-Elites：GO / CONDITIONAL GO / STOP。
- GRPO：GO / CONDITIONAL GO / STOP。

不得因为一条路线成功而自动放行另一条。

### 第六阶段：三个 Seed 正式实验

只有单 Seed Pilot 通过，才启动三个训练 Seed。

### 第七阶段：联合实验

只有两种算法独立通过，才研究：

MAP-Elites + GRPO。

联合模型必须有独立对照，证明联合收益超过单独算法。

---

# 五、P34-D：统一公平评价协议

所有实验使用：

- P28 修复后的首 EOS 读出。
- P30 冻结的 C2 规则。
- 相同 SLICES Parser。
- 相同 CIF Reconstruction Backend。
- 相同 StructureMatcher。
- 相同几何指纹。
- 相同合理结构判定标准。

不得修改 C2 规则。

不得使用未经认证的旧 Alex 数据。

### 结构评价

- Syntax Validity。
- Parse Success。
- Reconstruction Success。
- Reasonable Structure Rate。
- Unique Valid Structures。
- Geometric Diversity。
- Novelty。

### 多样性评价

- 平均几何指纹距离。
- 平均最近邻距离。
- 几何簇数量。
- Archive Coverage。
- QD-Score。
- 训练集外合理结构数量。

### 条件评价

- Formation Energy Proxy MAE。
- Target Hit Rate。
- 合理结构中的属性命中率。

所有代理评价明确标记为代理结果。

### 效率评价

- GPU Hours。
- CPU Hours。
- Candidate Generation Time。
- Reconstruction Time。
- Search Time。
- Rollout Time。
- 每分钟合理且唯一结构数量。

### 统计规范

- 固定候选预算。
- 固定 Token 预算。
- 固定 Wall-clock 预算。
- Crystal Group Bootstrap。
- 95% CI。
- 多 Seed 结果。
- 独立候选池统计。

不能把同一个候选池中的多个结构视为完全独立的实验重复。

---

# 六、P34-E：资源安排

首先检查：

```bash
nvidia-smi
lscpu
free -h
df -h
```

不得终止其他训练任务。

### MAP-Elites

第一阶段使用 CPU。

只有 Prefix Completion 通过初检后，才使用一张 GPU 进行小规模生成。

### GRPO

第一阶段只做 CPU 奖励分布审计。

通过后使用一张空闲 GPU 做单 Seed Pilot。

不允许同时启动大量 GRPO Rollout。

### 资源纪律

- 不覆盖 P14—P33 Checkpoint。
- 不修改历史数据划分。
- 不使用测试集作为训练奖励。
- 不使用未经核验的代理模型奖励。
- 不通过扩大候选数量制造算法收益。

---

# 七、P34 交付物

建立：

`experiments/P34_mapelites_grpo/`

生成：

1. `reports/P34_mapelites_source_audit.md`
2. `reports/P34_behavior_descriptor_audit.md`
3. `reports/P34_archive_design.md`
4. `reports/P34_mutation_operator_analysis.md`
5. `reports/P34_mapelites_pilot.md`
6. `reports/P34_quality_diversity_results.md`
7. `reports/P34_grpo_source_audit.md`
8. `reports/P34_grpo_reward_variance.md`
9. `reports/P34_grpo_training_results.md`
10. `reports/P34_grpo_mle_rft_comparison.md`
11. `reports/P34_grpo_C0_C2_generation.md`
12. `reports/P34_diversity_analysis.md`
13. `reports/P34_throughput_analysis.md`
14. `reports/P34_decision.md`
15. `reports/P34_experiment_summary.csv`

所有实验保存：

- Config。
- Checkpoint。
- Archive Manifest。
- Candidate Manifest。
- Behavior Descriptor。
- Reward Labels。
- Rollout Logs。
- 逐样本生成结果。
- 逐样本结构重构结果。
- 统计分析脚本。
- SHA256 清单。

---

# 八、最终必须回答的问题

### MAP-Elites

1. Behavior Descriptor 是否能够反映真实几何差异？
2. MAP-Elites 是否能够持续发现新的合理结构？
3. Prefix Completion 是否比 Fresh Sampling 更有效？
4. 是否优于 Greedy Diversity？
5. 是否优于 k-Medoids？
6. 是否真正提高几何覆盖率？
7. 固定预算下是否提高有效唯一结构产出？
8. 是否具有独立算法贡献？

### GRPO

1. C0 和 C2 哪种采样方式能够提供足够奖励方差？
2. 有效 Group 比例是多少？
3. GRPO 是否能够稳定更新？
4. 是否优于 MLE？
5. 是否优于 Positive-only RFT？
6. 是否提高合理且唯一结构产出？
7. 是否损害几何多样性？
8. 是否值得成为毕业论文独立算法创新？

### 毕业论文

最终给出：

- MAP-Elites：GO / CONDITIONAL GO / STOP。
- GRPO：GO / CONDITIONAL GO / STOP。
- 是否已经有第二个经过验证的核心算法。
- 哪两个算法最值得进入正式多 Seed 实验。
- 如果两条路线均失败，下一步应该研究什么。

---

# 九、执行纪律

1. P14—P33 历史文件只读。
2. 不覆盖历史 Checkpoint。
3. 不修改 C2 规则。
4. 所有 C0 使用首 EOS 截断。
5. 不使用未经认证的旧 Alex 数据。
6. 不使用测试集构造 Archive 或训练奖励。
7. 不将同一晶体的不同 SLICES 视图视为不同晶体。
8. 不将形成能代理模型当作真实物理奖励。
9. 不将 DPP、Greedy Diversity 和 MAP-Elites 混为一谈。
10. 不将 RFT 称为 GRPO。
11. GRPO 必须与 MLE 和 RFT 比较。
12. MAP-Elites 必须与 Greedy Diversity 和 k-Medoids 比较。
13. 两条路线没有独立通过之前，不进行联合实验。
14. 不只报告最好 Seed。
15. 不通过增加候选数量制造收益。
16. 不以几何多样性改善为代价牺牲合理结构质量。
17. 不把代理评价称为 DFT 验证。

如果前置条件不满足，明确标记 BLOCKED 或 STOP。

不得为了获得 GO 结果无限调整奖励函数、行为描述符和 Archive 网格。

**本阶段最高优先级：先验证 MAP-Elites 能否在固定生成预算下持续探索新的合理几何结构，再验证 GRPO 能否利用确定性结构重构奖励改善 MatterGPT 的生成策略。**

现在开始执行 P34。