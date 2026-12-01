# P55：K=2 MTP 约束触发位置收益分解
# Constraint-triggered Multi-Token Prediction Benefit Attribution

## 一、研究目标

项目：

`@PROJECT_ROOT@`

毕业论文：

《基于深度学习的材料逆向生成》

研究方向：

- Transformer
- Multi-Token Prediction
- Constraint-aware Learning
- Auxiliary Task Learning
- Structured Autoregressive Generation
- Position-dependent Supervision

本阶段不再尝试 TOP、MuToR、LightMTP、Sequential MTP、CA-MTP、GP-MTP 或周期图关系预测。

重新研究已经取得三 Seed 正向生成收益的标准 K=2 Parallel MTP。

核心研究问题：

**标准 K=2 MTP 的第二步辅助预测，是否在 C2 约束实际介入的位置具有更大的学习价值？**

进一步判断：

1. MTP 是否主要改善了约束活跃位置的 Next Token 预测？
2. MTP 的第二预测头是否在这些位置提供了更有效的未来监督？
3. 这种收益是否独立于 Token 类型、序列长度、普通预测难度和晶体组成？
4. C2 的约束介入是否真正解释了 MTP 的部分生成收益？
5. 是否能够据此设计一种新的约束触发式多 Token 预测目标？

本阶段只做历史数据分析、冻结模型前向和反事实诊断。

不进行模型训练。

不生成新的 SLICES。

不开展 DFT。

只有发现跨三个训练 Seed 稳定、具有独立信息的收益模式，才允许提出 P56 新算法。

---

# 二、历史实验背景

必须读取：

`experiments/P46_mtp_k2_replication/`

`experiments/P48_mtp_auxiliary_task_optimization/`

`experiments/P49_sequential_mtp/`

`experiments/P50_mtp_future_supervision_research/`

`experiments/P51_mtp_forensic_audit/`

`experiments/P52_top_fp32_precision/`

`experiments/P53_periodic_graph_relation_prediction/`

`experiments/P54_incremental_periodic_relation/`

重点读取 P46：

- 三个训练 Seed 的 MLE Checkpoint。
- 三个训练 Seed 的 K=2 MTP Checkpoint。
- 原始训练配置。
- 逐 Token 预测日志。
- H1 Next Token logits。
- H2 Future Token logits。
- 训练数据 Manifest。
- 生成请求清单。
- C0/C2 原始生成 Token。
- C2 Parser State。
- 生成时合法 Token Mask。
- EOS 记录。
- 结构重构结果。
- P46 逐 Seed 结果。
- P46 统计脚本。

重点读取 P30：

`experiments/P30_constrained_curriculum/`

需要恢复：

- C2 完整合法集合实现。
- 增量 Parser。
- 节点覆盖预算。
- 最小闭合预算。
- EOS 合法性。
- 不同语法阶段的合法集合。

重点读取 P28：

`experiments/P28_fudge_mbr/`

恢复修复后的 C0 首 EOS 读出。

重点读取 P47/P48：

确认过去的动态权重、梯度冲突和阶段式调度失败原因，避免重复。

## 2.1 P46 核心结果

三个训练 Seed 已完成。

相对同曝光 MLE：

| 指标 | K=2 相对 MLE |
|---|---:|
| C0 合理唯一率 | -4.20 pp |
| C2 合理唯一率 | +9.67 pp |
| C2 95% CI | [+4.64, +14.69] pp |
| 下一 Token NLL | -0.303 nat/token |
| 长序列 NLL | -0.467 nat/token |
| 近似等 GPU 时间 C2 收益 | +8.80 pp |

这说明标准 K=2 MTP 在 C2 下已经获得跨 Seed 正向收益。

但目前不知道收益究竟来自：

- 普通序列建模改善。
- 端点引用位置改善。
- C2 约束介入位置改善。
- EOS 预测改善。
- 长距离结构依赖改善。

P55 需要对这些可能性进行分解。

## 2.2 重要边界

不能把以下三个概念混为一谈：

1. C2 规则在某位置排除了部分 Token。
2. 原始模型对被排除 Token 分配了概率质量。
3. 实际生成时 C2 改变了采样结果。

只有第二、第三项才反映实际约束对模型预测的有效影响。

不能因为合法 Token 集合小于完整词表，就认为模型在这个位置一定受到了强约束。

---

# 三、P55-A：历史数据与 Checkpoint 完整性审计

本阶段首先进行数据审计。

## A1. 检查三个训练 Seed

确认：

- Seed 42。
- Seed 43。
- Seed 44。

分别存在：

- MLE Checkpoint。
- K=2 MTP Checkpoint。

核查初始化 SHA256。

核查：

- 训练数据划分。
- 数据顺序。
- Optimizer。
- 学习率。
- Batch Size。
- 有效 Token 曝光。
- Checkpoint 选择规则。
- 模型配置。
- Tokenizer。
- 代码版本。

如果 MLE 与 MTP 的初始化不匹配，不能直接将两者差值解释为纯 MTP 收益。

必须明确记录匹配程度。

## A2. 逐位置数据完整性

检查历史数据是否保存：

- 当前 Prefix Token IDs。
- Next Token Target。
- Future Token Target。
- H1 logits。
- H2 logits。
- 当前语法阶段。
- 当前 C2 Legal Mask。
- 当前 Parser State。
- 生成 Request ID。
- Crystal Group ID。

将数据分为三类：

A：具有原始 logits 和完整 Prefix State。

B：具有原始 Prefix 和 Checkpoint，但没有 logits。

C：只有汇总结果，没有可恢复的逐位置信息。

分别统计覆盖率。

不能将汇总结果反推成逐 Token 数据。

## A3. 数据复用优先级

优先复用 A 类数据。

B 类数据允许通过冻结 Checkpoint 前向恢复 logits。

C 类数据仅用于背景参考。

如果历史逐位置数据不足：

在 P55 报告中明确标记 BLOCKED。

不能伪造完整的位置收益分解。

## A4. 输入数据隔离

P46—P54 历史文件全部只读。

新建：

`experiments/P55_constraint_triggered_mtp/`

所有新数据、缓存和报告写入 P55。

输出：

`reports/P55_historical_checkpoint_audit.md`

`reports/P55_position_data_coverage.md`

`reports/P55_input_integrity.md`

---

# 四、P55-B：建立 C2 实际约束介入位置标签

这是本阶段的核心。

不能仅根据 Token 类型将位置划分为约束活跃或非活跃。

必须从 P30 的真实 C2 Parser 和合法集合 Mask 计算。

## B1. 当前前缀

给定：

\[
S_{\leq t}=(s_1,\ldots,s_t)
\]

解析当前状态：

\[
q_t=\operatorname{Parser}(S_{\leq t})
\]

获取：

\[
A_t=\operatorname{LegalTokens}(q_t)
\]

其中：

- \(A_t\)：C2 允许的下一 Token 集合。
- \(V\)：完整 Token Vocabulary。

当前前缀只能使用已经生成的 Token。

不允许读取未来 Token 构造当前 Parser State。

## B2. 约束规则分类

将 C2 实际排除的候选按照真实源码分类：

1. Lexical Constraint：词法和语法约束。
2. Node Reference Constraint：节点引用约束。
3. Endpoint Constraint：边端点约束。
4. Periodic Label Constraint：周期标签约束。
5. Coverage Constraint：节点覆盖约束。
6. Closure Budget Constraint：闭合预算约束。
7. EOS Constraint：终止约束。

实际分类以 P30 源码为准。

如果多个规则同时触发：

允许记录多个标签。

不得强行只分配一个类别。

## B3. 三种约束介入定义

建立三个独立指标。

### B3.1 规则介入

\[
I_t^{rule}
=
\mathbb{1}[A_t\neq V]
\]

表示 C2 在当前位置至少排除了一个 Token。

注意：

该指标可能在大多数位置都为1，因此不能单独用作主要约束强度指标。

### B3.2 概率质量介入

对于模型：

\[
p_\theta(v|S_{\leq t})
\]

定义：

\[
r_t=
\sum_{v\notin A_t}
p_\theta(v|S_{\leq t})
\]

也可以写为：

\[
r_t=1-\sum_{v\in A_t}p_\theta(v|S_{\leq t})
\]

其中：

- \(r_t=0\)：模型没有向被屏蔽 Token 分配概率质量。
- \(r_t\) 越大：C2 移除的原始概率质量越多。

分别使用：

- MLE 原始概率分布。
- K=2 MTP 原始概率分布。

计算 \(r_t\)。

注意两个模型的概率分布不同，但同一 Prefix 的 C2 Legal Mask 应完全一致。

### B3.3 采样候选介入

按照 P30 原始 Sampling 配置：

- Temperature。
- Top-k。
- Top-p。

计算：

1. 原始 Top-1 是否被 C2 屏蔽。
2. 原始 Top-k 候选中有多少 Token 被屏蔽。
3. 原始 Top-p 候选中有多少 Token 被屏蔽。
4. C2 Mask 后候选集合变化比例。
5. Mask 前后归一化分布的差异。

必须按照实际 C2 解码顺序进行计算。

不能先做 Mask 再计算原始概率质量。

## B4. 约束活跃等级

不直接人为设置某个概率阈值。

首先报告连续变量：

\[
r_t
\]

然后基于训练集分布预先冻结：

- 低约束压力。
- 中约束压力。
- 高约束压力。

可以使用训练集经验分位数。

验证集和测试集不得重新拟合分位数。

另外单独报告：

- Top-1 被屏蔽。
- Top-k 被屏蔽。
- Top-p 候选变化。

这样能够区分：

一般规则触发与真正影响采样决策的约束介入。

输出：

`reports/P55_constraint_activation_definition.md`

`reports/P55_constraint_activation_statistics.md`

---

# 五、P55-C：K=2 MTP 逐位置收益分解

这是本阶段最重要的实验。

目标是回答：

**K=2 MTP 的主任务收益是否集中在 C2 约束活跃的位置？**

## C1. 主任务 Next Token NLL

对于每个真实前缀：

MLE：

\[
L_{t}^{MLE}
=
-\log p_{MLE}(s_{t+1}|S_{\leq t})
\]

MTP：

\[
L_{t}^{MTP}
=
-\log p_{MTP}(s_{t+1}|S_{\leq t})
\]

定义：

\[
\Delta_t
=
L_t^{MLE}-L_t^{MTP}
\]

解释：

- \(\Delta_t>0\)：MTP 改善主任务预测。
- \(\Delta_t<0\)：MTP 损害主任务预测。

分别统计：

- 全部位置。
- 规则介入位置。
- 概率质量介入位置。
- Top-1 被屏蔽位置。
- Top-k 被屏蔽位置。
- Top-p 候选变化位置。

重点比较：

\[
\mathbb E[\Delta_t|I_t^{active}=1]
\]

和：

\[
\mathbb E[\Delta_t|I_t^{active}=0]
\]

以及：

\[
\boxed{
\Delta_{\mathrm{interaction}}
=
\mathbb E[\Delta_t|active]
-
\mathbb E[\Delta_t|inactive]
}
\]

如果交互项显著为正，说明 MTP 在约束活跃位置的主任务收益更大。

但这仍然是观察性分层结果，不能直接认定 C2 约束造成了 MTP 收益。

## C2. 三 Seed 分别计算

Seed 42、43、44 必须分别报告：

- 全部位置的平均收益。
- 低约束位置的平均收益。
- 中约束位置的平均收益。
- 高约束位置的平均收益。
- Top-1 被屏蔽位置的平均收益。
- Top-p 候选变化位置的平均收益。
- 交互效应。

不能只报告合并结果。

必须检查三个 Seed 的方向是否一致。

## C3. 辅助预测头 H2

标准 K=2 MTP 的第二预测头：

\[
p_2(s_{t+2}|S_{\leq t})
\]

逐位置计算：

\[
L_{2,t}
=
-\log p_2(s_{t+2}|S_{\leq t})
\]

分别报告：

- 全部位置 H2 NLL。
- 低约束位置 H2 NLL。
- 高约束位置 H2 NLL。
- 节点声明位置 H2 NLL。
- U 位置 H2 NLL。
- V 位置 H2 NLL。
- 周期标签位置 H2 NLL。
- EOS 邻近位置 H2 NLL。

重要：

H2 的 NLL 是辅助头的预测表现，不等同于最终生成能力。

不能因为 H2 NLL 较低就认定生成收益成立。

## C4. 第二步监督的转移关系

研究：

H2 的改善是否伴随 H1 的改善。

对每个位置建立：

\[
\left(
L_{2,t},
L_{1,t},
r_t,
\Delta_t
\right)
\]

分析：

1. H2 表现较好的位置，H1 是否也有改善？
2. H2 改善是否集中于约束活跃位置？
3. H2 与 H1 的改善是否存在相关性？
4. 这种相关性是否受到 Token 类型影响？
5. 是否只有某一类结构事件具有正向迁移？

不能仅通过相关系数宣称因果关系。

## C5. H2 对照边界

MLE 没有标准 K=2 辅助头。

因此不能直接把 MLE 的某个普通预测结果伪装成 H2 对照。

可以单独报告：

- K=2 MTP H2 对真实 \(s_{t+2}\) 的 NLL。
- K=2 MTP H1 对真实 \(s_{t+1}\) 的 NLL。
- MLE 通过真实 \(s_{t+1}\) Teacher Forcing 后对 \(s_{t+2}\) 的普通自回归 NLL。

但第三项的条件信息比 Parallel MTP H2 更多。

必须明确这不是严格相同条件下的预测头比较，只能作为参考。

输出：

`reports/P55_positionwise_mtp_benefit.md`

`reports/P55_h2_auxiliary_analysis.md`

---

# 六、P55-D：排除 Token 类型与普通预测难度的混淆

这是防止研究结论出现错误归因的关键。

如果约束活跃位置主要是 U、V 和 EOS，那么即使观察到 MTP 收益更大，也可能只是因为不同 Token 类型的预测难度不同。

必须进行严格控制。

## D1. 基础控制变量

至少包含：

- Token 类型。
- 语法阶段。
- 序列长度。
- 当前位置。
- 当前节点数量。
- 已提交边数量。
- 元素种类数量。
- 晶系。
- 原始 MLE NLL。
- 原始 MTP NLL。
- 合法集合大小。
- 未来第二 Token 的预测难度。

这些变量必须来自当前真实前缀。

未来信息只能作为评价标签，不能作为输入特征。

## D2. 匹配对照

对每个高约束位置，寻找：

- 相同 Token 类型。
- 相似序列长度。
- 相似 MLE NLL。
- 相似节点规模。
- 相同或相近语法阶段。

但约束介入程度不同的位置作为对照。

如果没有共同支持：

标记为不可匹配。

不能为了增加样本量放宽所有匹配条件。

## D3. 回归分析

建立：

\[
\Delta_t
=
\beta_0+
\beta_1r_t+
\beta_2Type_t+
\beta_3Length_t+
\beta_4Difficulty_t+
\beta_5GraphState_t+
\epsilon_t
\]

其中：

\[
\beta_1
\]

是重点分析的约束压力相关系数。

进一步检查：

- Seed 固定效应。
- Crystal Group 随机效应或聚类稳健标准误。
- Token 类型交互项。
- 约束类别交互项。

不能把所有 Token 位置当作独立样本。

## D4. 非线性分析

检查约束压力与 MTP 收益是否存在：

- 线性关系。
- 阈值关系。
- U 型关系。
- 仅在极高压力位置出现收益。

探索性模型必须与预注册主分析分开。

不能在结果出来后选择表现最好的函数作为主要结论。

## D5. 匹配与回归的一致性

如果：

- 原始分层有明显收益。
- 匹配后收益消失。
- 回归控制后收益也消失。

则说明原始收益可能主要来自 Token 类型或预测难度差异。

不允许将其称为独立约束效应。

输出：

`reports/P55_confounding_analysis.md`

`reports/P55_matched_position_analysis.md`

`reports/P55_constraint_interaction_model.md`

---

# 七、P55-E：区分不同约束机制

不能把所有 C2 约束混为一谈。

重点检查哪些机制真正与 MTP 收益有关。

## E1. 词法与语法约束

检查：

- 当前允许的 Token 类型。
- 非法 Token 的原始概率质量。
- 词法 Mask 是否改变 Top-k/Top-p。
- MTP 是否改善当前语法阶段的预测。

## E2. 节点引用约束

检查：

- 已声明节点编号。
- 合法 U/V 候选。
- 被屏蔽的节点引用。
- 原始模型是否偏向未声明节点。
- MTP 是否降低非法节点引用概率。

## E3. 节点覆盖约束

检查：

- 当前未覆盖节点。
- 当前剩余覆盖预算。
- 允许继续生成的候选。
- C2 是否因覆盖要求屏蔽部分动作。

## E4. 闭合预算约束

检查：

- 剩余 Token 预算。
- 当前最小闭合预算。
- EOS 是否允许。
- 继续生成是否能够满足闭合要求。

不能自行发明新的闭合规则。

## E5. EOS 约束

重点检查：

- 过早 EOS。
- 合法 EOS。
- 不允许 EOS 的前缀。
- EOS 前后的 H1/H2 表现。

EOS 是 P38/P39 中曾经出现局部多样性效应的阶段。

需要确认 MTP 是否在 EOS 相关位置具有特殊的辅助监督收益。

## E6. 规则独立性

一个位置可能同时触发多个规则。

必须统计：

- 单一规则触发。
- 多规则同时触发。
- 不同规则组合。
- 各规则的独立概率质量影响。

不能把一个同时触发节点覆盖和闭合预算的位置，重复计入两个独立样本后再简单相加。

输出：

`reports/P55_constraint_type_attribution.md`

---

# 八、P55-F：使用历史 C0/C2 Rollout 做反事实验证

仅分析训练集真实前缀，可能不能代表模型实际生成时访问的状态。

因此需要复用 P46 历史生成轨迹。

## F1. 历史 Rollout

读取：

- C0 生成 Prefix。
- C2 生成 Prefix。
- 每一步原始 Token。
- C2 Mask。
- 采样概率。
- Request ID。
- Checkpoint Seed。
- 最终重构结果。

不重新生成。

## F2. C0 前缀的 C2 反事实重放

对历史 C0 轨迹中的每个 Prefix：

1. 固定 Prefix。
2. 运行 P30 C2 Parser。
3. 获取当前合法集合。
4. 获取 MLE/K2 原始 logits。
5. 计算 C2 删除的概率质量。
6. 检查原始采样候选是否被 C2 屏蔽。
7. 计算 C2 归一化后的反事实分布。

该过程不修改模型权重。

不产生新 Token。

不改变原始生成记录。

## F3. C2 实际 Rollout

对于原本由 C2 生成的轨迹：

检查：

- 哪些位置 Mask 实际改变了分布。
- 哪些位置原始 Top-1 被屏蔽。
- 哪些位置实际采样结果受到影响。
- 约束介入之后的下一个结构事件。
- 是否出现连续多个约束活跃位置。

重点分析：

约束活跃事件前后的模型概率变化。

## F4. 反事实边界

反事实 Mask 只能说明：

同一个 Prefix 下，应用 C2 后模型分布发生了什么变化。

不能由此直接推断：

如果没有 C2，最终生成一定会失败。

因为改变当前采样结果会改变后续 Prefix。

不能将单步反事实结果称为完整轨迹因果效果。

输出：

`reports/P55_rollout_constraint_analysis.md`

`reports/P55_counterfactual_mask_analysis.md`

---

# 九、P55-G：训练收益与生成收益的联系

本阶段必须把逐位置预测收益与最终 C0/C2 生成结果联系起来。

## G1. 结构事件分层

分别统计：

- 节点声明。
- U。
- V。
- 周期标签。
- 节点覆盖决策。
- EOS。
- 其他语法位置。

对每类位置报告：

- MLE NLL。
- MTP H1 NLL。
- MTP H2 NLL。
- MTP 主任务收益。
- 约束移除概率质量。
- 实际 Mask 介入率。

## G2. 序列级关联

以每条历史生成请求为单位，建立：

- 约束活跃位置数量。
- 约束移除概率质量总和。
- Top-1 被屏蔽次数。
- Top-p 候选变化次数。
- U/V 预测错误次数。
- EOS 错误次数。
- 结构重构是否成功。
- 是否得到合理结构。
- 是否得到唯一结构。

研究：

这些位置级指标是否能够解释最终生成结果。

必须控制：

- 目标条件。
- 晶系。
- 序列长度。
- 训练 Seed。
- 生成采样参数。

不能把生成请求中的相关性直接解释为因果关系。

## G3. C0/C2 分开分析

C0 没有实际 C2 Mask。

因此对于 C0：

只计算在同一 Prefix 上反事实应用 C2 后可能发生的约束介入。

C2：

使用真实历史 Mask 和采样记录。

两个数据集不能混成一个约束活跃统计量。

输出：

`reports/P55_sequence_level_analysis.md`

`reports/P55_generation_benefit_attribution.md`

---

# 十、P55-H：是否存在新的算法机制？

只有完成前面所有分析，才提出下一步 MTP 改进。

候选方向：

**Constraint-triggered Auxiliary Prediction（CTAP-MTP）**

中文：

约束触发式辅助预测。

但本阶段不训练 CTAP-MTP。

## H1. 研究假设

如果 P55 证明：

1. MTP 在约束活跃位置有更大主任务收益。
2. 这种收益独立于 Token 类型和普通预测难度。
3. H2 辅助预测在这些位置具有更强的迁移价值。
4. 收益在三个训练 Seed 上方向一致。

则可以研究：

**针对真正影响 C2 采样决策的位置，设计专门的未来预测目标。**

## H2. 候选目标一：Constraint-triggered Horizon

标准 K=2：

\[
L=L_1+\lambda L_2
\]

候选：

\[
L=
L_1+
\lambda L_2+
\beta I_t^{active}L_{2,t}^{constraint}
\]

其中：

- \(I_t^{active}\)：根据当前 Prefix 和冻结 C2 规则确定的约束活跃标记。
- \(L_{2,t}^{constraint}\)：约束活跃位置的未来 Token 预测目标。

但必须先定义：

这个目标是否与普通 H2 重复。

不能只是给相同的 H2 Loss 增加一个位置权重。

否则又会重复 P47 CA-MTP。

## H3. 候选目标二：Constraint-conditioned Future Target

研究是否需要改变未来 Token 的监督目标。

例如：

- 普通位置学习一般未来 Token。
- 约束活跃位置学习合法决策之后的结构事件。
- 对 EOS、U/V、闭合决策使用不同的未来依赖关系。

这些只是候选方向。

必须根据 P55 发现的实际收益位置设计。

## H4. 候选目标三：Constraint-aware Multi-step Consistency

研究：

原始模型的未来预测与 C2 合法分布之间是否存在稳定的不一致。

可以考虑：

\[
L_{\mathrm{consistency}}
=
D(
p_{\mathrm{future}},
p_{\mathrm{legal}}
)
\]

但不能直接将 C2 Mask 后的分布当成正确的未来结构分布。

必须防止模型只是学习服从 Mask，而没有提高真实序列建模能力。

## H5. 创新性边界

如果 P55 只发现：

高约束位置的 Token 更难预测。

这不构成算法创新。

如果发现：

MTP 在某些结构事件上具有更高的独立迁移价值。

这属于研究线索。

如果进一步设计了新的约束触发预测目标，并且通过强对照证明生成收益，才有机会成为独立算法贡献。

输出：

`reports/P55_algorithm_hypotheses.md`

---

# 十一、P55-I：统计分析与置信区间

必须提前冻结：

`reports/P55_preregistered_analysis.md`

## I1. 主要分析

主要终点：

约束活跃与非活跃位置的 MTP 主任务收益差：

\[
\Delta_{\mathrm{interaction}}
\]

三个 Seed 分别计算。

## I2. 关键次要终点

1. 高约束压力与 MTP 收益的关系。
2. H2 在约束活跃位置的预测表现。
3. 控制 Token 类型后的约束交互。
4. 控制预测难度后的约束交互。
5. 控制序列长度后的约束交互。
6. C2 实际 Mask 对 Top-p 分布的影响。
7. 结构事件级收益分布。

## I3. 统计单位

必须区分：

- Token 位置。
- SLICES 序列。
- Crystal Group。
- 训练 Seed。

不能把数百万 Token 当成数百万个独立实验。

主要 Bootstrap：

按 Crystal Group 分组。

Seed：

分别报告42、43、44。

训练 Seed 不足三个以外，不允许外推到任意训练随机性。

## I4. 多重比较

对于：

- 多个 Token 类型。
- 多种约束类型。
- 多个预测位置。
- 多个序列长度区间。

必须进行 Holm 或预先指定的多重比较校正。

探索性结果与主要分析分开报告。

## I5. 缺失数据

如果某些历史 Prefix 没有 logits：

- 可以通过冻结 Checkpoint 补充前向。
- 不能使用训练集未来标签修改模型。
- 不能重新训练。
- 不能删除没有预测日志的失败请求。

所有缺失位置报告覆盖率。

---

# 十二、P55-J：GO / CONDITIONAL GO / STOP

## GO

允许设计 P56 新算法，需要同时满足：

1. 三个训练 Seed 中约束活跃位置的 MTP 收益方向一致。
2. 约束交互效应达到预注册的实际意义门槛。
3. 控制 Token 类型、长度和预测难度后仍然存在增量。
4. 结果不是简单由 EOS 或 U/V 类别造成。
5. H2 的改善能够对应 H1 主任务收益。
6. C2 实际 Rollout 上也能观察到相关模式。
7. 机制能够设计为与 P47 CA-MTP 不同的预测目标。
8. 有合理的计算成本。

GO 仅允许提出 P56 单 Seed Pilot，不代表算法创新已经成立。

## CONDITIONAL GO

如果：

- 原始交互效应较明显。
- 控制变量后方向仍然为正。
- 但部分区间较宽。
- 或某些结构事件覆盖不足。

允许设计一次有限的针对性诊断。

不允许直接训练完整模型。

## STOP

如果：

- 约束交互效应接近零。
- 结果被 Token 类型解释。
- 结果被序列长度解释。
- 结果被普通预测难度解释。
- 只有一个 Seed 有效。
- H2 改善没有迁移到 H1。
- C2 Rollout 没有对应信号。

则结束约束触发式 MTP 方向。

保留 P46 标准 K=2 结果。

---

# 十三、P55-K：资源与执行纪律

服务器：

compute-2。

默认：

CPU Only。

优先使用 P46 历史 logits 和 Mask 记录。

如果需要恢复冻结模型前向：

允许使用 compute-2 物理 GPU 0、5。

允许与其他任务共享。

不得终止其他任务。

不得启动训练。

不得生成新结构。

不得申请 GPU 独占。

建议冻结前向预算上限：

1 GPU·h。

只有历史 logits 缺失、且确实影响主要分析时才允许使用。

启动前检查：

```bash
nvidia-smi
nvidia-smi -L
lscpu
free -h
df -h
```

记录实际使用的物理 GPU。

不得将进程内 cuda:0 错认为物理 GPU 0。

CPU 数据处理优先。

所有 GPU 前向使用 eval 模式。

关闭 Dropout。

不更新模型参数。

不保存覆盖历史 Checkpoint。

---

# 十四、P55-L：交付物

新建：

`experiments/P55_constraint_triggered_mtp/`

生成：

1. `reports/P55_historical_checkpoint_audit.md`
2. `reports/P55_position_data_coverage.md`
3. `reports/P55_input_integrity.md`
4. `reports/P55_constraint_activation_definition.md`
5. `reports/P55_constraint_activation_statistics.md`
6. `reports/P55_positionwise_mtp_benefit.md`
7. `reports/P55_h2_auxiliary_analysis.md`
8. `reports/P55_confounding_analysis.md`
9. `reports/P55_matched_position_analysis.md`
10. `reports/P55_constraint_interaction_model.md`
11. `reports/P55_constraint_type_attribution.md`
12. `reports/P55_rollout_constraint_analysis.md`
13. `reports/P55_counterfactual_mask_analysis.md`
14. `reports/P55_sequence_level_analysis.md`
15. `reports/P55_generation_benefit_attribution.md`
16. `reports/P55_algorithm_hypotheses.md`
17. `reports/P55_preregistered_analysis.md`
18. `reports/P55_decision.md`
19. `reports/P55_experiment_summary.csv`

保存：

- 三 Seed Checkpoint SHA256。
- Prefix Manifest。
- C2 Legal Mask Manifest。
- Constraint Activation Manifest。
- MLE H1 logits。
- MTP H1 logits。
- MTP H2 logits。
- 逐位置 NLL。
- Token Type。
- Crystal Group ID。
- C0/C2 历史 Rollout。
- 反事实 Mask 结果。
- 匹配样本清单。
- 分组 Bootstrap。
- 回归结果。
- GPU 使用日志。
- SHA256 清单。

---

# 十五、最终必须回答的问题

1. P46 三个 Seed 的 K=2 收益是否集中在约束活跃位置？
2. 这种收益是否在三个 Seed 方向一致？
3. 约束活跃位置的 H1 NLL 是否改善更多？
4. H2 辅助预测是否在约束活跃位置更有效？
5. H2 改善是否真正迁移到 H1？
6. 哪种约束机制最相关？
7. U、V、周期标签、EOS 中哪些位置具有较大收益？
8. C2 移除的概率质量是否与 MTP 收益相关？
9. Top-1 被屏蔽是否比一般 Mask 更有解释力？
10. Top-p 候选变化是否具有独立信息？
11. 控制 Token 类型后收益是否仍然存在？
12. 控制序列长度后收益是否仍然存在？
13. 控制原始预测难度后收益是否仍然存在？
14. 不同晶系和组成是否存在明显差异？
15. C0 反事实 Mask 是否能够解释部分 C2 生成优势？
16. C2 Rollout 中是否观察到相同规律？
17. 约束活跃位置的收益是否只是 EOS 或 U/V 的普通预测难度？
18. 是否存在超出 P47 CA-MTP 的新预测目标？
19. 是否值得设计 P56？
20. 是否具有成为论文第二个算法创新点的潜力？

---

# 十六、严格执行纪律

1. P14—P54 历史文件只读。
2. 不覆盖历史 Checkpoint。
3. 不修改 C0。
4. 不修改 C2。
5. 不修改 Tokenizer。
6. 不修改 P30 Parser。
7. 不修改 P46 模型权重。
8. 不重新训练 MTP。
9. 不训练新的辅助 Head。
10. 不重新生成 SLICES。
11. 不开展 DFT。
12. 不修改数据划分。
13. 不使用未来 Token 构造当前 Parser State。
14. 不使用未来周期图关系构造当前输入。
15. 不将所有 Mask 触发等同于有效采样介入。
16. 不将概率质量移除等同于生成失败。
17. 不将 H2 NLL 改善等同于生成收益。
18. 不将逐位置相关性解释为因果关系。
19. 不将 Token 数量当成独立晶体数量。
20. 不将请求级置信区间当成训练 Seed 置信区间。
21. 不只报告合并 Seed 结果。
22. 不删除失败请求。
23. 不使用测试集调整阈值。
24. 不根据结果事后修改主要终点。
25. 不重复 P47 的动态约束权重机制。
26. 不重新研究已经 STOP 的 TOP、MuToR、LightMTP。
27. 不因为希望找到第二创新点而强行 GO。
28. 所有输入、脚本和结果 SHA256 可复核。

---

# 十七、最终研究目标

当前第一核心算法候选：

**SLICES 动态端点引用与闭合预算约束解码。**

标准 K=2 MTP：

保留为已有三 Seed 局部生成收益的训练方法。

第二核心算法尚未确定。

P55 的目标不是再次发明一个 Loss，而是解释：

**为什么标准 K=2 MTP 能够在 C2 下稳定产生收益，以及这种收益是否集中于 C2 真正改变模型采样决策的位置。**

如果存在稳定的约束交互效应，下一步研究针对性的未来预测目标。

如果不存在，就结束当前约束触发式 MTP 研究，不再围绕同一问题无限修改辅助权重。

现在开始执行 P55。

第一步先审计 P46 的三 Seed 逐位置数据覆盖率，再冻结约束活跃定义和主要统计分析，最后进行逐位置收益分解。