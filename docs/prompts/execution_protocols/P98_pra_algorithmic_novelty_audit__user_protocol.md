# P98：PRA 独立算法创新性审计与结构生成收益确认
# Pointer Reference Attention: Algorithmic Novelty and Structural Generation Validation

## 一、研究目标

项目：

`@PROJECT_ROOT@`

硕士论文：

《基于深度学习的材料逆向生成》

当前第一创新点候选：

C2：Dynamic Endpoint Reference and Closure-Budget Constrained Decoding。

当前训练强基线：

K2：Parallel Multi-Token Prediction。

第二创新点候选：

PRA：Pointer Reference Attention。

PRA-K2：PRA 与 K2 的组合。

本轮核心目标：

**判断 PRA 是否具备独立的算法创新价值，以及是否具有足够可靠的结构生成收益，可以作为硕士论文第二核心创新点。**

本轮不重新训练模型。

不生成新样本。

不运行新的 GPU Forward。

不修改历史 Checkpoint。

不修改 C2。

不开展 DFT。

只使用 P92—P97 已经封存的代码、Checkpoint、逐请求记录和统计结果，完成算法机制审计、论文对比、统计复核和贡献定位。

必须回答：

1. PRA 与经典 Pointer Network 有什么本质区别？
2. PRA 与 Pointer-Generator、Copy Mechanism 有什么区别？
3. PRA 是否具有针对 SLICES 的独立结构机制？
4. PRA 的收益是否在 P96 修复后端后仍然存在？
5. PRA 是否真正提高合理唯一晶体和库外晶体产出？
6. PRA 的收益主要来自节点引用建模，还是减少后端不支持的结构类型？
7. PRA 是否具有足够的计算效率？
8. PRA 能否独立于 K2 成立？
9. PRA-K2 是否有必要作为论文最终模型？
10. 第二创新点应该选择 PRA、PRA-K2，还是继续进行针对性算法改进？

本轮最终裁决：

- GO：PRA 具备明确算法差异和足够的独立实验依据。
- CONDITIONAL GO：有实际收益，但创新性或机制证据仍有缺口。
- STOP：本质上属于已有 Pointer 方法的直接迁移，缺少独立创新。
- INCONCLUSIVE：现有证据不足以完成判断。

不预设 PRA 必须成为第二创新点。

---

# 二、历史实验恢复

首先恢复以下实验目录。

## 2.1 P92：PRA 原始架构

目录：

`experiments/P92_structured_transformer_architecture/`

读取：

- PRA 原始源码。
- PRA 模型配置。
- Pointer Query。
- Pointer Key/Value。
- Pointer Candidate Mask。
- Pointer Distribution。
- Vocabulary Head。
- Fusion Gate。
- Pointer Memory。
- Node Declaration Position。
- Pointer 训练日志。
- Checkpoint。
- `reports/P92_final_decision.md`
- `reports/P92_generation_results.md`
- `reports/P92_training_results.md`

P92 结果：

| 方法 | 合理唯一率 | 库外合理唯一率 | ALIGNN 联合产出 |
|---|---:|---:|---:|
| MLE | 90.00% | 83.67% | 53.67% |
| K2 | 91.00% | 85.67% | 60.67% |
| PRA | 96.00% | 89.67% | 52.33% |

该轮只有一个训练 Seed，属于探索性结果。

## 2.2 P93：PRA × K2 三 Seed 实验

目录：

`experiments/P93_pra_k2_synergy_validation/`

恢复：

- MLE。
- K2。
- PRA-MLE。
- PRA-K2。

三个训练 Seed：

- 9301。
- 9302。
- 9303。

重点读取：

- `reports/P93_final_decision.md`
- `reports/P93_generation_results.md`
- `reports/P93_factorial_interaction_analysis.md`
- `reports/P93_long_range_reference_analysis.md`
- `reports/P93_structure_property_tradeoff.md`
- `reports/P93_training_results.md`

P93 结果：

| 方法 | 合理唯一率 | 库外合理唯一率 | ALIGNN 联合产出 | P0 联合产出 |
|---|---:|---:|---:|---:|
| MLE | 89.40% | 83.13% | 53.20% | 30.13% |
| K2 | 91.33% | 87.27% | 57.00% | 32.73% |
| PRA-MLE | 92.87% | 87.13% | 55.00% | 32.00% |
| PRA-K2 | 94.53% | 90.87% | 58.93% | 34.87% |

PRA-K2 相对 K2：

- 合理唯一率 +3.20 pp。
- 库外合理唯一率 +3.60 pp。
- ALIGNN 联合产出 +1.93 pp。
- P0 联合产出 +2.14 pp。

PRA×K2 交互效应：

+0.13 pp，95% CI [-4.89,+5.16]。

不能宣称已经证明正向协同。

## 2.3 P94：PRA 结构收益归因

目录：

`experiments/P94_pra_structure_property_attribution/`

重点读取：

- `reports/P94_final_decision.md`
- `reports/P94_generation_funnel_analysis.md`
- `reports/P94_structural_diversity_attribution.md`
- `reports/P94_pointer_mechanism_analysis.md`
- `reports/P94_property_control_attribution.md`
- `reports/P94_factorial_effects_reanalysis.md`

重点核查：

- PRA-MLE 比 MLE 多54个 CIF。
- PRA-K2 比 K2 多45个 CIF。
- >96 Token 的裸 Pointer Top-1 从9.13%提高到13.70%。
- 融合头表现没有同步提高。
- PRA 的属性命中率没有同步提高。

## 2.4 P95：后端影响归因

目录：

`experiments/P95_reconstruction_property_bottleneck_attribution/`

重点读取：

- `reports/P95_final_decision.md`
- `reports/P95_reconstruction_failure_attribution.md`
- `reports/P95_model_vs_backend_attribution.md`
- `reports/P95_reconstruction_backend_recommendation.md`

历史发现：

- P93 的194次矩阵异常与 P74 已知问题一致。
- 199个通过原生检查的断连周期图没有产生 CIF。
- PRA-MLE 与 MLE 的54个 CIF 净增中，49个与减少断连输入有关。
- PRA-K2 与 K2 的45个 CIF 净增中，22个与减少断连输入有关。

必须保留这个历史机制解释。

## 2.5 P96：修复后端重新评价

目录：

`experiments/P96_component_aware_backend_repair/`

重点读取：

- `reports/P96_final_decision.md`
- `reports/P96_historical_model_re_evaluation.md`
- `reports/P96_component_aware_reconstruction.md`
- `reports/P96_backend_regression.md`

P96 已完成：

- 194/194 矩阵异常修复。
- 199/199 断连图正确识别为参数化结构族。
- 24条历史成功 CIF SHA256 一致。
- 24条历史失败获得明确分类。
- 8100条历史请求统一复评。

修复后：

| 比较 | CIF 写出净增 | 几何合格 CIF 净增 | 合理唯一净增 | 库外合理唯一净增 |
|---|---:|---:|---:|---:|
| PRA-MLE − MLE | +54 | +54 | +52 | +60 |
| PRA-K2 − K2 | +45 | +44 | +48 | +54 |

PRA 的结构生成优势在统一修复后端下仍然保留。

但是必须区分：

- 生成序列分布改善。
- 后端兼容性改善。
- 数学上可唯一重构的结构数量。
- 真实材料物理合理性。

不能将这些概念混为一谈。

## 2.6 P97：四目标属性条件评价

目录：

`experiments/P97_multitarget_pra_k2_validation/`

重点读取：

- `reports/P97_final_decision.md`
- `reports/P97_three_seed_analysis.md`
- `reports/P97_multitarget_control_analysis.md`
- `reports/P97_structure_property_tradeoff.md`
- `reports/P97_condition_swap_results.md`

结果：

| 方法 | ALIGNN 联合宏平均 | P0 联合宏平均 | 合理唯一率 | 库外合理唯一率 |
|---|---:|---:|---:|---:|
| MLE | 48.62% | 30.04% | 89.79% | 82.33% |
| K2 | 51.67% | 30.00% | 92.71% | 87.29% |
| PRA-MLE | 51.58% | 31.12% | 93.83% | 86.29% |
| PRA-K2 | 52.08% | 30.67% | 94.00% | 88.50% |

PRA-K2 相对 K2：

- ALIGNN 联合宏平均 +0.42 pp。
- P0 联合宏平均 +0.67 pp。
- 合理唯一率 +1.29 pp。
- 库外合理唯一率 +1.21 pp。

ALIGNN 主终点三 Seed 95% CI：

[-4.34,+5.17]。

PRA-K2 能响应四个形成能目标，但没有证明比 K2 具有更好的多目标控制能力。

本轮不要继续将 PRA-K2 作为主要属性创新方向。

---

# 三、P98-A：PRA 原始算法源码审计

这是本轮最重要的任务。

不能只根据实验报告理解 PRA。

必须逐行检查实际模型实现。

建立完整算法流程。

## A1. 节点声明识别

检查：

1. 如何判断一个 Token 是节点声明？
2. 节点 ID 如何分配？
3. 节点 ID 与词表 Token ID 如何映射？
4. 同一个元素或节点 Token 多次出现时如何区分？
5. Node Declaration Position 如何保存？
6. Pointer Memory 如何更新？
7. 是否支持多个节点具有相同元素类型？

重点检查：

不能将元素类型直接等同于节点身份。

不同节点可能具有相同元素，但其引用身份不同。

## A2. Pointer Query

恢复真实公式：

\[
q_t=W_qh_t
\]

核查：

- Query 输入。
- 投影维度。
- 是否包含属性条件。
- 是否使用多头。
- 是否有归一化。
- 是否有额外 Temperature。
- 是否存在 Query Gate。

## A3. Pointer Key/Value

恢复：

\[
k_j=W_kh_j
\]

\[
v_j=W_vh_j
\]

检查：

- Key 来自哪个 Transformer Layer。
- Value 来自哪个 Transformer Layer。
- 是否直接读取节点声明位置的 Hidden State。
- 是否进行位置编码。
- 是否进行节点身份编码。
- 是否在生成过程中更新。
- 是否存在历史状态压缩。

## A4. Pointer Candidate Mask

恢复实际候选集合。

必须明确：

\[
\mathcal N_t=
\{j\mid j\text{ 已在位置 }<t\text{ 声明}\}
\]

检查：

- 是否严格限制已声明节点。
- 是否排除未来节点。
- 是否处理 EOS。
- 是否处理同一节点的多次引用。
- 是否处理不同节点具有相同元素类型。
- 是否与 C2 合法集合保持一致。

## A5. Pointer Distribution

恢复真实计算：

\[
s_{t,j}=
\frac{q_t^\top k_j}{\sqrt d}
\]

\[
p_{\mathrm{ptr}}(j)
=
\operatorname{Softmax}_{j\in\mathcal N_t}(s_{t,j})
\]

检查：

- Softmax 维度。
- Mask 处理。
- 数值稳定性。
- 空候选集合。
- 候选数量变化。
- Pointer Entropy。

## A6. Vocabulary/Pointer Fusion

检查真实融合公式。

如果实现为：

\[
p_{\mathrm{final}}
=
g_tp_{\mathrm{vocab}}
+
(1-g_t)p_{\mathrm{ptr}}
\]

必须核实：

1. Pointer ID 如何映射为输出 Token ID？
2. 两种分布是否具有一致的概率空间？
3. 同一个 Token 是否可能由多个 Pointer 位置指向？
4. 重复 Token 的概率如何聚合？
5. Gate 是全局、逐位置还是逐 Token？
6. Gate 是否使用当前 Hidden State？
7. 是否使用属性条件？
8. 是否在 C2 之前还是之后完成融合？
9. 是否存在概率质量丢失？
10. 是否进行了正确归一化？

特别检查：

Pointer Distribution 和 Vocabulary Distribution 可能具有不同的候选空间。

必须证明融合后的输出确实是合法概率分布。

## A7. 训练与推理一致性

检查：

- 训练时 Pointer Candidate。
- 推理时 Pointer Candidate。
- Teacher Forcing。
- Autoregressive Decoding。
- KV Cache。
- 新节点声明后的 Memory 更新。
- EOS。
- K2 辅助 Head。

不能因为训练时已经知道完整目标序列，就把未来节点加入 Pointer Memory。

## A8. 源码交付

输出：

`reports/P98_pra_algorithm_source_audit.md`

`reports/P98_pra_algorithm_equations.md`

`reports/P98_pra_dataflow.md`

必须提供：

- 实际源码文件。
- 关键函数名称。
- 关键代码位置。
- 数学公式。
- 张量维度。
- 前向计算流程。
- 反向传播流程。
- 推理状态更新流程。

公式必须来自真实代码。

不能凭论文名称或研究设想编造 PRA 的算法定义。

---

# 四、P98-B：Pointer 领域相关工作与创新性对比

这是第二项核心任务。

必须检索和核查与 PRA 最接近的研究，而不是继续搜索泛泛的 Transformer 论文。

要求至少核查20篇相关论文。

重点覆盖：

## B1. Pointer Networks

代表论文：

Pointer Networks，Vinyals et al.

研究：

- 输入位置作为输出类别。
- Pointer Distribution。
- 动态输出空间。
- 序列到序列的指针预测。

必须明确 PRA 与标准 Pointer Network 的差异。

## B2. Pointer-Generator Networks

代表论文：

Get To The Point: Summarization with Pointer-Generator Networks。

研究：

- Vocabulary Distribution。
- Copy Distribution。
- Generation Probability。
- Pointer/Vocabulary Fusion。

必须重点对比 PRA 的融合机制。

如果 PRA 的核心只是将历史节点位置作为 Pointer 候选，再与词表概率混合，那么它与 Pointer-Generator 的差异可能主要在候选空间和任务定义。

不能直接将经典融合机制称为原创。

## B3. Copy Mechanism

检索：

- CopyNet。
- Pointer Softmax。
- Neural Copy Mechanisms。
- Copy-Augmented Language Models。

研究：

- 历史输入复制。
- 动态候选空间。
- 重复 Token 聚合。
- 复制与生成融合。

## B4. Graph Pointer / Node Selection

检索：

- Graph Pointer Networks。
- Node Selection Networks。
- Entity Linking Attention。
- Dynamic Entity Memory。
- Graph-to-Sequence Pointer Models。

重点检查：

已有工作是否也使用历史节点 Hidden States 作为动态引用候选。

## B5. Structured Sequence Generation

检索：

- 分子图生成。
- 化学结构序列生成。
- SMILES 结构生成。
- 晶体结构生成。
- 图结构序列生成。
- 程序和结构化语言生成。

特别关注：

已有方法如何处理：

- 节点声明。
- 节点引用。
- 动态候选集合。
- 长距离依赖。
- 结构合法性。
- 输出概率融合。

## B6. 相关工作表

至少20篇。

| 论文 | 年份 | 发表情况 | 核心机制 | Pointer形式 | 动态候选 | 生成融合 | 与PRA差异 |
|---|---:|---|---|---|---|---|---|
| Pointer Networks | | | | | | | |
| Pointer-Generator | | | | | | | |
| CopyNet | | | | | | | |
| Graph Pointer | | | | | | | |
| 其他 | | | | | | | |

每篇必须核查：

- 完整标题。
- 作者。
- 发表会议或期刊。
- DOI/arXiv。
- 官方代码。
- 原始数学公式。
- 模型结构。
- 实验结果。
- 与 PRA 的相同点。
- 与 PRA 的不同点。

必须阅读方法章节和相关消融。

不允许仅根据摘要判断。

不允许编造论文和代码。

预印本必须标记 Preprint。

输出：

`reports/P98_pointer_related_work.md`

---

# 五、P98-C：PRA 与已有方法的机制逐项对比

不能只写：

PRA 用于 SLICES，而 Pointer Network 用于其他任务。

任务不同本身不足以证明算法创新。

必须逐项比较以下机制。

## C1. 候选集合

比较：

- Pointer Network 的输入位置集合。
- Pointer-Generator 的复制位置集合。
- CopyNet 的复制集合。
- PRA 的历史节点声明集合。

分析：

PRA 是否具有独特的候选集合定义？

是否需要节点身份和节点声明映射？

## C2. Pointer Memory

比较：

- 普通历史 Token Memory。
- Encoder Hidden States。
- Graph Node Memory。
- PRA Node Declaration Memory。

分析：

PRA 是否真的构建了独立节点身份记忆？

还是仅仅读取历史 Token Hidden States？

## C3. 输出空间

比较：

- 普通 Vocabulary Softmax。
- Pointer Distribution。
- Vocabulary/Pointer Fusion。
- C2 动态合法集合。

分析：

PRA 是否改变了输出概率空间？

是否具有针对 SLICES 端点 Token 的特殊映射？

## C4. 因果约束

比较：

- 标准因果 Mask。
- Pointer 历史节点 Mask。
- C2 合法端点集合。

分析：

PRA 是否具有独立于 C2 的节点引用约束？

还是只是将 C2 的候选集合重新实现了一遍？

## C5. 多次引用与身份映射

这是需要重点研究的地方。

同一个节点可能被多条边引用。

不同节点也可能具有相同元素类型。

必须比较：

- Token ID。
- Node ID。
- Declaration Position。
- Endpoint Reference。
- Pointer Position。

分析 PRA 是否真正建立了节点身份层面的概率建模。

## C6. 复杂度

比较：

普通 Attention：

\[
O(T^2d)
\]

Pointer 查询：

\[
O(TNd)
\]

其中：

- T 为序列长度。
- N 为历史节点候选数量。
- d 为隐藏维度。

具体复杂度必须根据实际实现计算。

不能简单认为 Pointer 一定比普通 Attention 快。

需要考虑：

- Pointer Memory。
- Key/Value 缓存。
- 动态候选 Mask。
- 每步 Softmax。
- 融合开销。

输出：

`reports/P98_mechanism_novelty_comparison.md`

---

# 六、P98-D：三 Seed 结构生成收益重新确认

PRA 最值得研究的不是属性联合产出，而是结构生成。

本轮重新分析 P93/P96 的三个训练 Seed。

不重新训练。

不重新生成。

不运行新的 GPU Forward。

## D1. 核心对照

比较：

- MLE。
- K2。
- PRA-MLE。
- PRA-K2。

主要研究：

PRA-MLE − MLE。

PRA-K2 − K2。

## D2. 主要结构指标

分别统计三个 Seed：

1. CIF 唯一重构成功率。
2. 几何合理 CIF 比例。
3. 合理唯一结构产出率。
4. 共同库外合理唯一结构产出率。
5. E2 周期图覆盖。
6. E3 三维几何覆盖。
7. 结构重复率。
8. 结构多样性。
9. 节点数量分布。
10. 组成多样性。

主要终点：

**合理唯一结构产出率。**

关键次要终点：

**共同库外合理唯一结构产出率。**

属性联合产出作为辅助结果。

## D3. Seed 级统计

必须分别报告：

- Seed 9301。
- Seed 9302。
- Seed 9303。

计算：

- Seed 级均值。
- Seed 级标准差。
- Seed 级配对差。
- Seed 级95%区间。
- 三个 Seed 的方向一致性。

请求级 Bootstrap 只能作为辅助统计。

不能将6000条请求当作6000个独立训练 Seed。

## D4. 不同实验轮次隔离

P92：

单 Seed 探索性结果。

P93：

三个训练 Seed、单目标正式结果。

P96：

对 P92/P93 历史样本的统一后端重新评价，不是新训练或新生成。

P97：

三个既有训练 Seed 的多目标推理结果，不是新的训练 Seed。

这些数据必须分别报告。

可以进行描述性跨实验比较，但不能简单合并成一个新的确认性统计。

## D5. 后端影响分解

特别分析：

PRA 的结构增益中：

- 多少来自减少断连周期图？
- 多少来自减少矩阵构造失败？
- 多少来自改善几何初始化？
- 多少来自提高优化成功率？
- 多少来自减少几何不合理？
- 多少来自减少重复？
- 多少来自真实 E2/E3 覆盖增加？

P96 修复后端是统一合同。

但不能因为使用了同一个后端，就自动认为所有差异都是模型本身的结构理解能力。

必须进行漏斗分解。

输出：

`reports/P98_three_seed_structural_benefit.md`

`reports/P98_seed_level_results.csv`

---

# 七、P98-E：PRA 是否真正改善节点引用？

这项研究必须区分：

1. Pointer Head 本身预测得是否正确。
2. 融合后的最终输出是否正确。
3. 实际生成序列是否更容易重构。

三者不是同一指标。

## E1. Pointer Head

统计：

- Top-1 Accuracy。
- Top-3 Accuracy。
- Top-5 Accuracy。
- Top-k Recall。
- Pointer Entropy。
- 候选数量。
- 无效引用率。

## E2. 融合头

统计：

- 最终 Endpoint Token Accuracy。
- 合法集合内准确率。
- 正确节点排名。
- Pointer/Vocabulary 概率贡献。
- Gate 分布。
- 不同引用距离表现。

## E3. 引用距离

分组：

- 0—32 Token。
- 33—64 Token。
- 65—96 Token。
- 97—128 Token。
- 128 Token 以上。

每组报告：

- 样本量。
- Pointer Top-1。
- Top-k。
- 融合头准确率。
- 无效引用率。

## E4. 候选节点数量

按当前前缀中已经声明的节点数量分层。

分析：

- Pointer Entropy。
- Top-1。
- Top-k。
- Gate。
- 融合头准确率。

判断：

候选节点数量增加是否使 Pointer 预测变得困难。

## E5. 身份建模

检查：

不同节点具有相同元素类型时，PRA 能否正确区分节点身份。

同一个节点被多条边引用时，PRA 是否能够稳定识别相同的历史节点表示。

必须使用实际 Node ID 和 Declaration Position。

不能将元素 Token 分类准确率当作节点身份预测准确率。

## E6. 机制因果边界

Pointer Top-1 提高，不代表最终生成质量必然提高。

Gate 增大，不代表模型真正学会了更好的节点引用。

所有相关性分析都必须避免直接解释为因果。

本轮没有历史 Logits/Hidden States 时：

标记 NOT AVAILABLE。

不得启动新的 GPU Forward。

输出：

`reports/P98_pointer_functional_analysis.md`

---

# 八、P98-F：PRA 计算成本和实际收益分析

PRA 增加了 Pointer Memory、Query、Key/Value、Softmax 和 Fusion 计算。

必须评估实际代价。

读取 P92/P93/P97 的已有日志。

分别比较：

- MLE。
- K2。
- PRA-MLE。
- PRA-K2。

记录：

1. 总参数量。
2. 新增参数量。
3. Pointer Memory 大小。
4. Pointer Query FLOPs。
5. Pointer Key/Value FLOPs。
6. Pointer Softmax FLOPs。
7. Gate 和 Fusion 开销。
8. 每请求生成时间。
9. P50 延迟。
10. P95 延迟。
11. 峰值显存。
12. 每分钟合理唯一结构产出。
13. 每小时合理唯一结构产出。

特别核查 P97：

PRA-K2 相对 K2 的摊还推理耗时增加17.47%。

分析额外开销究竟来自：

- Pointer 计算。
- Pointer Memory。
- Python 调度。
- KV Cache。
- 动态候选集合。
- 其他实现因素。

不能将理论 FLOPs 当作实测硬件耗时。

## F1. 质量效率联合评价

计算：

\[
R_{\mathrm{valid}}=
\frac{\text{合理唯一结构数量}}{\text{实际推理时间}}
\]

\[
R_{\mathrm{novel}}=
\frac{\text{库外合理唯一结构数量}}{\text{实际推理时间}}
\]

同时比较 K2 与 PRA-K2。

如果 PRA 增加结构质量，但降低单位时间产出：

应如实报告质量与效率权衡。

不能只报告成功率。

输出：

`reports/P98_compute_value_analysis.md`

---

# 九、P98-G：PRA 独立创新性判断

这是本轮最终核心。

必须从算法层面回答：

**PRA 是已有 Pointer 方法在 SLICES 上的应用，还是具有足够独立性的结构引用注意力机制？**

## G1. 原创机制候选

从真实代码中寻找可能的独立设计：

- 节点声明身份映射。
- 前缀可见的动态节点候选集合。
- 历史节点 Hidden State 检索。
- Pointer/Vocabulary 概率融合。
- 多次节点引用处理。
- C2 合法集合与 Pointer 的关系。
- K2 多步预测与 Pointer Memory 的关系。

不能把所有已有模块简单罗列成原创贡献。

必须说明哪些机制已经存在于前人工作。

## G2. 算法贡献等级

对每项机制分级：

| 等级 | 含义 |
|---|---|
| L0 | 直接复用已有方法 |
| L1 | 将已有方法迁移到 SLICES |
| L2 | 针对 SLICES 修改候选集合或概率映射 |
| L3 | 提出新的节点身份建模或引用注意力机制 |
| L4 | 建立具有独立理论和实验依据的新架构 |

PRA 的最终算法创新等级必须依据实际源码和文献对照决定。

不能为了达到 L3/L4 而虚构差异。

## G3. 与 C2 的边界

必须严格区分：

C2：

推理阶段的动态合法 Token 集合和闭合预算控制。

PRA：

模型内部的历史节点引用表示和概率预测。

回答：

1. PRA 是否独立于 C2 工作？
2. 没有 C2 时 PRA 是否仍然有结构收益？
3. C2 是否已经完成 PRA 的大部分功能？
4. 两者是否具有不同的数学机制？
5. PRA 是否真正改变了模型的条件概率分布？

## G4. 与 K2 的边界

K2：

已有多步预测训练机制。

PRA：

结构引用注意力机制。

回答：

1. PRA 能否独立于 K2 提高结构指标？
2. PRA-K2 的收益是否只是模块组合？
3. K2 是否是 PRA 的必要组成部分？
4. PRA 是否具有独立于 MTP 的算法贡献？

## G5. 学术贡献定位

最终分别给出：

- PRA 作为独立算法的创新性。
- PRA 作为 SLICES 任务适配的贡献。
- PRA-K2 作为联合架构的贡献。
- C2 与 PRA 的系统级互补性。

不能因为两个模块分别有效，就认定组合具有新的算法创新。

输出：

`reports/P98_algorithmic_novelty_assessment.md`

`reports/P98_claim_evidence_matrix.md`

---

# 十、P98-H：论文中能够提出哪些安全主张？

必须建立论文主张和证据对应表。

例如：

| 候选主张 | 当前证据 | 是否可以写入论文 |
|---|---|---|
| PRA 显式利用历史节点声明信息 | 源码核查 | 待核实具体机制 |
| PRA 改善合理唯一结构产出 | P93/P96 | 可以谨慎报告 |
| PRA 改善库外合理唯一结构产出 | P93/P96 | 可以谨慎报告 |
| PRA 提高长距离节点引用准确率 | 现有结果不稳定 | 暂不能泛化 |
| PRA 改善真实形成能控制 | 代理评价不足 | 不能主张 |
| PRA-K2 存在正向协同 | 交互效应不显著 | 不能主张 |
| PRA 降低计算成本 | 延迟增加 | 不能主张 |
| PRA 是全新的 Pointer 网络 | 尚未完成 prior art 比较 | 不能主张 |

最终给出三类主张：

1. 可以直接写入论文。
2. 需要加限定条件。
3. 当前证据不支持。

输出：

`reports/P98_thesis_contribution_claims.md`

---

# 十一、P98-I：如果 PRA 创新性不足，应该怎样处理？

不能因为已有实验投入较多，就强行把 PRA 确立为第二创新点。

如果 PRA 被判断为 L1：

即主要是已有 Pointer 方法迁移到 SLICES，那么仍然可以作为论文的重要工程与实验贡献，但应考虑继续开发一个真正针对 SLICES 的改进。

候选方向只允许根据 P98 发现的具体缺陷选择。

例如：

### I1. Node-Identity-Aware Pointer

如果发现当前 PRA 对相同元素类型的不同节点身份建模不足：

研究：

- 显式节点身份表示。
- 声明位置与节点身份解耦。
- 多次引用一致性。
- 动态候选节点概率。

### I2. Multi-Scale Reference Attention

如果发现长距离引用存在明确问题：

研究：

- 局部节点检索。
- 全局节点检索。
- 多尺度 Pointer Memory。
- 动态候选分组。
- 引用距离校准。

### I3. Reference-Conditioned Prediction

如果发现 Pointer 分布正确但融合头利用不足：

研究：

- Pointer/Vocabulary 概率校准。
- 节点引用置信度门控。
- 不同 Token 角色的概率融合。
- 结构引用与普通 Token 的条件预测。

### I4. Structure-Referenced MTP

只有在有明确证据时，才研究：

- Pointer Memory 与 MTP Head 的交互。
- 不同预测跨度的历史节点可见性。
- 未来端点预测中的节点身份信息。

PRA-K2 已经完成基本组合实验。

不得简单重复 P93。

必须提出新的、可证伪的机制假设。

### I5. 候选选择

最多保留两个方向进入 P99。

如果没有明确证据：

正式停止 PRA 改进路线。

不能无限添加 Gate、Head 和隐藏层。

---

# 十二、P98-J：CPU 资源约束

本轮：

**0 GPU·h。**

不训练。

不生成。

不进行 GPU Forward。

不重新运行 ALIGNN/P0。

不进行 DFT。

只允许：

- CPU 文件读取。
- 源码审计。
- 论文检索。
- 历史数据复算。
- Seed 级统计。
- Pointer 日志分析。
- 复杂度分析。
- 延迟账本分析。
- 数学公式整理。

如果需要历史 Logits 或 Hidden States，但没有封存记录：

标记 NOT AVAILABLE。

不得通过新 GPU 推理补齐。

启动前执行：

```bash
hostname
nvidia-smi
lscpu
free -h
df -h
```

不得终止其他任务。

不得独占服务器。

不得超过共享 CPU 和内存限制。

---

# 十三、P98-K：交付目录

新建：

`experiments/P98_pra_algorithmic_novelty_audit/`

P14—P97 全部历史文件只读。

核心报告：

1. `reports/P98_pra_algorithm_source_audit.md`
2. `reports/P98_pra_algorithm_equations.md`
3. `reports/P98_pra_dataflow.md`
4. `reports/P98_pointer_related_work.md`
5. `reports/P98_mechanism_novelty_comparison.md`
6. `reports/P98_three_seed_structural_benefit.md`
7. `reports/P98_pointer_functional_analysis.md`
8. `reports/P98_compute_value_analysis.md`
9. `reports/P98_algorithmic_novelty_assessment.md`
10. `reports/P98_claim_evidence_matrix.md`
11. `reports/P98_thesis_contribution_claims.md`
12. `reports/P98_next_algorithm_recommendation.md`
13. `reports/P98_final_decision.md`

数据：

- `reports/P98_seed_level_results.csv`
- `reports/P98_pointer_distance_results.csv`
- `reports/P98_pointer_candidate_analysis.csv`
- `reports/P98_reference_method_comparison.csv`
- `reports/P98_compute_efficiency.csv`

保存：

- 原始源码索引。
- Git Commit。
- 论文 DOI/arXiv。
- 官方代码链接。
- 输入 SHA256。
- 分析脚本。
- 统计配置。
- 输出 SHA256SUMS。

---

# 十四、最终必须提供的结果表

## 表一：PRA 算法机制

| 机制 | 实际实现 | 数学公式 | 与已有方法区别 | 证据 |
|---|---|---|---|---|
| Node Identity | | | | |
| Pointer Memory | | | | |
| Dynamic Candidate | | | | |
| Pointer Distribution | | | | |
| Vocabulary Fusion | | | | |
| Causal Mask | | | | |

## 表二：相关工作对照

| 方法 | Pointer候选 | 节点身份 | 历史记忆 | 词表融合 | 因果动态Mask | 与PRA区别 |
|---|---|---|---|---|---|---|
| Pointer Networks | | | | | | |
| Pointer-Generator | | | | | | |
| CopyNet | | | | | | |
| Graph Pointer | | | | | | |
| PRA | | | | | | |

## 表三：三 Seed 结构生成结果

| 方法 | Seed9301 | Seed9302 | Seed9303 | Mean±SD | 相对对照 |
|---|---:|---:|---:|---:|---:|
| MLE | | | | | |
| K2 | | | | | |
| PRA-MLE | | | | | |
| PRA-K2 | | | | | |

分别对合理唯一率、库外合理唯一率、CIF成功率、E2/E3覆盖填写结果。

## 表四：Pointer 功能

| 方法 | 引用距离 | 样本量 | Pointer Top-1 | Top-k | 融合头准确率 | 无效引用率 |
|---|---|---:|---:|---:|---:|---:|
| PRA-MLE | 0—32 | | | | | |
| PRA-MLE | 33—64 | | | | | |
| PRA-MLE | 65—96 | | | | | |
| PRA-MLE | 97—128 | | | | | |
| PRA-MLE | >128 | | | | | |
| PRA-K2 | 同样五档 | | | | | |

## 表五：计算效率

| 方法 | 新增参数 | Pointer FLOPs | 推理延迟 | 峰值显存 | 合理唯一结构/分钟 |
|---|---:|---:|---:|---:|---:|
| MLE | | | | | |
| K2 | | | | | |
| PRA-MLE | | | | | |
| PRA-K2 | | | | | |

## 表六：第二创新点判断

| 候选 | 算法原创性 | 实际结构收益 | Seed稳定性 | 计算成本 | 论文价值 | 决策 |
|---|---|---|---|---|---|---|
| PRA | | | | | | |
| PRA-K2 | | | | | | |
| 改进PRA候选1 | | | | | | |
| 改进PRA候选2 | | | | | | |

---

# 十五、最终必须回答的20个问题

1. PRA 的真实算法流程是什么？
2. PRA 与标准 Pointer Network 有什么不同？
3. PRA 与 Pointer-Generator 有什么不同？
4. PRA 与 CopyNet 有什么不同？
5. PRA 是否建立了真正的节点身份表示？
6. PRA 是否使用独立的历史节点 Memory？
7. Pointer Candidate 是否具有 SLICES 特有的动态定义？
8. PRA 的词表融合机制是否具有独立算法设计？
9. PRA 与 C2 是否存在机制重复？
10. PRA 的结构生成收益在 P96 修复后是否保留？
11. PRA 的收益主要发生在哪个生成阶段？
12. PRA 是否改善了真实的 E2/E3 覆盖？
13. PRA 是否改善长距离节点引用？
14. Pointer Head 与最终融合头之间是否存在性能损失？
15. PRA 是否独立于 K2 有收益？
16. PRA-K2 是否具有独立于 PRA 的额外收益？
17. PRA 的17.47%额外推理成本是否合理？
18. PRA 是否足以成为硕士论文第二创新点？
19. 如果不足，最值得进行哪一种针对性改进？
20. 是否应该进入 P99，还是停止 PRA 路线？

---

# 十六、研究纪律

- 不修改 P93/P96/P97 的原始结果。
- 不重新训练。
- 不重新生成。
- 不启动 GPU。
- 不运行新的 ALIGNN/P0。
- 不启动 DFT。
- 不修改 PRA 原始代码。
- 不修改 K2。
- 不修改 C2。
- 不修改 Tokenizer。
- 不修改 D20000。
- 不修改形成能窗口。
- 不修改共同参考库。
- 不将 Pointer Network 的已有公式称为原创。
- 不将任务适配直接称为全新算法。
- 不将实验收益直接等同于算法原创性。
- 不将结构生成收益等同于真实物理合理性提升。
- 不将单 Seed 结果当作独立复验。
- 不将不同实验轮次的请求合并成新的确认性统计。
- 不将请求级 Bootstrap 当作 Seed 级置信区间。
- 不将代理评价称为真实 DFT。
- 不通过重新命名已有方法制造创新。
- 不隐瞒负面结果。
- 不隐瞒计算开销。
- 不超过0 GPU·h。
- 所有结论必须具有可追溯的源码和数据证据。

---

# 十七、开始执行

现在正式启动 P98。

使用 CPU。

GPU预算：

**0 GPU·h。**

第一阶段：

1. 恢复 P92/P93 PRA 原始源码。
2. 完整还原 PRA 的数学公式和数据流。
3. 检查 Pointer Memory。
4. 检查 Node Identity。
5. 检查动态候选集合。
6. 检查 Vocabulary/Pointer Fusion。
7. 检查训练与推理因果一致性。

第二阶段：

1. 检索至少20篇最相关的 Pointer 研究。
2. 核查 Pointer Networks。
3. 核查 Pointer-Generator。
4. 核查 CopyNet。
5. 核查 Graph Pointer。
6. 核查结构化序列生成中的节点引用方法。
7. 建立逐机制对比表。
8. 判断 PRA 的独立算法差异。

第三阶段：

1. 重新复核 P93/P96 三 Seed 结构收益。
2. 分析 CIF 成功率。
3. 分析合理唯一率。
4. 分析库外合理唯一率。
5. 分析 E2/E3。
6. 分析节点引用准确率。
7. 分析实际推理成本。
8. 检查 PRA 与 K2 的独立贡献。

第四阶段：

1. 确认 PRA 是否属于 L0—L4 哪个创新等级。
2. 建立论文贡献与实验依据矩阵。
3. 提出最多两个针对性算法改进方向。
4. 判断是否值得进入 P99。
5. 给出最终裁决。

不要求必须得到 GO。

如果 PRA 本质上只是 Pointer-Generator 的任务适配，应如实说明。

如果 PRA 的节点身份、动态候选集合和因果引用机制具有明确差异，并且结构生成收益可复现，则允许将其作为硕士论文第二创新点候选。

如果需要进一步改进，必须针对真实缺陷提出算法，而不是继续增加无依据的 Attention Head 或 Gate。

**本轮真正要完成的是：从已有实验结果出发，证明 PRA 到底是不是一个具有独立算法价值的 SLICES 结构引用 Transformer，而不是再寻找一个性能看起来更高的模型。**