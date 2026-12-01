# P38：C2 结构约束解码的几何多样性损失归因与逐 Token 因果分析

## 一、研究目标

项目：

`@PROJECT_ROOT@`

毕业论文：

《基于深度学习的材料逆向生成》

本阶段不进行完整模型训练，不修改 Transformer，不修改 C2 原始规则。

研究主题：

**Token-level Attribution and Counterfactual Analysis of Geometric Diversity Loss in Structure-Constrained Autoregressive Generation**

中文：

结构约束自回归生成中几何多样性损失的 Token 级归因与反事实分析。

### 研究背景

P30 已经获得以下结果：

| 指标 | C0 | C2 |
|---|---:|---:|
| 合理结构 | 83/300 | 247/300 |
| 合理且唯一结构 | 83/300 | 246/300 |
| 平均几何指纹距离 | 0.451 | 0.351 |
| 每分钟合理唯一结构 | 77.2 | 173.9 |

C2 在 9 个任务 Checkpoint 上均提高了合理结构产出。

但几何平均指纹距离只保留 C0 的 77.7%，未通过预设的 90% 多样性护栏。

目前存在一个重要问题：

我们知道 C2 提高了结构有效率，也知道几何多样性下降，但尚不清楚多样性究竟在哪些自回归决策位置开始丢失。

本阶段要回答：

**C2 的几何多样性下降，究竟来自合法 Token 集合缩小、概率分布集中、特定结构决策的过早确定，还是模型本身的生成分布？**

### 核心研究假设

H1：C2 在部分关键 Prefix 上移除了大量合法结构分支。

H2：即使合法 Token 数量没有明显减少，Mask 后的条件概率分布也可能更加集中。

H3：不同 Token 类型对最终三维几何多样性的影响不同，节点和边端点决策可能比普通 Token 更重要。

H4：少数关键决策位置可能解释较大比例的几何多样性损失。

H5：如果能识别这些关键位置，可能通过局部自适应采样改善几何多样性，而不必放松全部 C2 约束。

以上均为待验证假设，不得预先认定成立。

### 本阶段原则

1. 只分析已有 Checkpoint。
2. 不训练 MatterGPT。
3. 不修改 C0。
4. 不修改 C2。
5. 不修改 Tokenizer。
6. 不修改结构重构后端。
7. 不重新设计材料物理约束。
8. 优先使用历史生成 Token、Logits 和 Parser 状态。
9. 必要时允许使用 GPU 进行固定权重推理和反事实采样。
10. 所有新增生成均使用独立 Sample ID，不覆盖历史结果。

新目录：

`experiments/P38_token_level_diversity_attribution/`

P14—P37 全部历史文件只读。

---

# 二、P38-A：历史实验数据与 Checkpoint 审计

首先读取：

### P16

`experiments/P16_constraint_validation/`

重点：

- `reports/P16_independent_validation.md`
- `reports/P16_component_ablation.md`
- `reports/P16_diversity_analysis.md`
- `reports/P16_decision.md`

### P18

`experiments/P18_graph_attention_cpu/`

重点：

- 增量 Prefix Parser。
- Token Event Mapping。
- Causality Audit。

### P28

`experiments/P28_fudge_mbr/`

重点：

- `reports/P28_P27_C0_readout_reaudit.md`

### P30

`experiments/P30_constrained_curriculum/`

重点：

- `reports/P30_constrained_decoding_comparison.md`
- `reports/P30_parallel_throughput.md`
- `reports/P30_incremental_parser_performance.md`
- `reports/P30_diversity_analysis.md`
- `reports/P30_decoding_novelty_analysis.md`
- 原始逐样本 Token ID。
- Checkpoint 对应关系。
- 结构重构结果。
- 几何指纹。
- Sampling Seed。
- Prefix Graph State。

### P33

`experiments/P33_exact_speculative_decoding/`

重点：

- `reports/P33_distribution_equivalence.md`
- C2 精确概率分布实现。
- Prefix Parser 状态。
- KV Cache 对照。

### A1. Checkpoint 核对

使用 P30 的 9 个任务 Checkpoint。

逐个确认：

- Checkpoint SHA256。
- 模型初始化来源。
- 训练 Seed。
- 任务条件。
- 晶系条件。
- 词表。
- Tokenizer。
- Sampling 配置。
- C2 版本。
- EOS 读取版本。

不能把不同任务、不同条件和不同 Seed 的结果直接混为一组。

### A2. 请求级数据对账

对 C0、C2 分别核查：

- 总请求数。
- 成功解析数。
- 三维重构成功数。
- 合理结构数。
- 合理唯一结构数。
- 失败原因。
- 平均序列长度。
- 平均生成 Token 数。

必须注意：

C0 的 83/300 和 C2 的 247/300 是不同解码策略下的结果，不代表 C2 从 C0 的 300 条中直接过滤掉了 53 条。

不能将两个数量之差解释为被过滤请求数。

### A3. EOS 统一

所有历史生成序列统一使用 P28 修复后的读取方式：

1. 定位第一个 EOS。
2. 保留 EOS 前有效 Token。
3. 按官方 Parser 规则处理 EOS。
4. 删除 EOS 后续写。
5. 删除 Padding。
6. 重新检查 SLICES 解析。

历史结果不覆盖。

如果发现 P30 某些样本与 P28 读取口径不一致，单独报告。

输出：

`reports/P38_historical_data_audit.md`

---

# 三、P38-B：建立逐 Token 决策事件数据集

这是整个研究的基础。

不能仅仅分析完整字符串的 Token 频率。

必须将每一个生成位置映射到其对应的 SLICES 结构事件。

## B1. Token 事件分类

根据 P18 真实 Parser 和 SLICES 语法，构建事件分类。

候选类型：

| 事件类型 | 说明 |
|---|---|
| T0 | 普通元素或节点声明 |
| T1 | 节点编号 |
| T2 | 第一边端点 U |
| T3 | 第二边端点 V |
| T4 | 周期平移标签 |
| T5 | 边记录闭合 |
| T6 | EOS |
| T7 | 其他特殊 Token |

具体分类必须由真实 Tokenizer 和 Parser 确定。

如果某个字段跨多个 Token，需要记录完整事件起止位置。

不能假设所有边字段都对应单个 Token。

## B2. 每个决策位置记录的信息

对每个有效 Prefix \(s_{<t}\)，保存：

### 基础信息

- Checkpoint ID。
- Task ID。
- Training Seed。
- Request ID。
- Sampling Seed。
- Token Position。
- Token ID。
- Token Type。
- Prefix Length。
- Sequence Length。
- Crystal Group ID。

### Prefix Graph State

- 已声明节点数量。
- 已完成边数量。
- 当前节点覆盖数量。
- 当前节点覆盖比例。
- 当前连通分量数量。
- 已确定端点数量。
- 未完成边状态。
- 当前 EOS 合法状态。
- 节点引用状态。

只记录当前 Prefix 已经能够确定的信息。

不得读取未来 Token 补全当前状态。

### 模型分布

保存：

- 原始 Target Logits。
- C0 Sampling Distribution。
- C2 Legal Mask。
- C2 Sampling Distribution。
- 实际采样 Token。
- Top-1 Token。
- Top-2 Token。
- Top-1 / Top-2 Margin。
- Top-k 概率质量。

如果 P30 没有保存全部 Logits，先检查能否通过冻结 Checkpoint 对历史 Prefix 进行 Teacher-forced Replay。

Replay 必须复现历史采样配置和 C2 Mask。

不能用其他 Checkpoint 重新计算历史样本。

### 结构结果

每个决策位置最终关联：

- 最终结构是否合理。
- 是否成功重构。
- 最终结构 ID。
- 几何指纹。
- 几何簇 ID。
- 是否训练集外结构。
- 与其他结构的几何距离。

注意：最终结构信息只能作为离线分析标签，不能输入历史 Prefix 的模型计算。

## B3. 数据完整性

随机抽取至少 500 个决策位置：

- 对照原始 Token ID。
- 对照原始 Logits。
- 对照 C2 Mask。
- 对照 Prefix Graph State。
- 对照最终 Token。

要求增量 Parser 与官方 Parser 一致。

如果不一致，先修复数据映射，不继续分析。

输出：

`reports/P38_token_event_manifest.md`

---

# 四、P38-C：分析 C2 到底在哪些位置压缩概率空间

这是本阶段第一个核心分析。

对于同一个 Prefix，分别计算：

1. C0 原始概率分布。
2. C2 Mask 后的合法概率分布。
3. C2 最终采样分布。

必须严格按照 P30 和 P33 已验证的实际概率处理顺序。

不能自行调整 Mask、Temperature、Top-k、Top-p 的执行顺序。

## C1. 合法候选数量

定义：

\[
N_t=|\mathcal V_t^{C2}|
\]

统计每种 Token 事件下：

- 平均合法候选数。
- P50。
- P90。
- 最小值。
- 最大值。

分析不同 Prefix 长度和图状态下的变化。

## C2. C2 移除的概率质量

在 Mask 之前的 C0 分布：

\[
p_0(v|s_{<t})
\]

计算合法 Token 的原始概率质量：

\[
M_t=
\sum_{v\in\mathcal V_t^{C2}}p_0(v|s_{<t})
\]

非法概率质量：

\[
I_t=1-M_t
\]

这个指标能够区分：

- 模型本身倾向于预测非法 Token。
- C2 必须移除多少原始概率质量。

如果 \(M_t\) 很低，说明模型本身对当前结构状态的预测与 C2 规则存在明显冲突。

## C3. Mask 后合法分布熵

定义：

\[
H_t=
-\sum_{v\in\mathcal V_t^{C2}}
p_2(v)\log p_2(v)
\]

归一化熵：

\[
H_t^{norm}
=
\frac{H_t}{\log N_t}
\]

当 \(N_t=1\) 时单独处理。

同时计算：

\[
N_{\mathrm{eff}}=\exp(H_t)
\]

它表示概率分布的有效候选数量。

注意：

合法候选数量大，不代表模型真正使用了这些候选。

如果合法候选有 20 个，但有效候选数量只有 1.5，模型实际仍然高度集中。

## C4. 分布集中程度

计算：

- Top-1 Probability。
- Top-2 Probability。
- Top-1 / Top-2 Margin。
- Gini Coefficient。
- Entropy。
- Effective Support。
- Top-k Probability Mass。

分别对：

- C0。
- C2 Mask 后。
- C2 最终采样分布。

进行比较。

## C5. 位置级统计

重点按以下事件分析：

- 节点声明。
- 节点编号。
- 第一端点。
- 第二端点。
- 周期标签。
- 边闭合。
- EOS。

输出表：

| Token 类型 | 合法候选数 | 原始合法概率质量 | C2 归一化熵 | 有效候选数 |
|---|---:|---:|---:|---:|
| Node | | | | |
| Endpoint U | | | | |
| Endpoint V | | | | |
| Periodic | | | | |
| Edge Closure | | | | |
| EOS | | | | |

必须回答：

1. 哪种事件的合法候选数下降最大？
2. 哪种事件的合法概率质量最低？
3. 哪种事件的归一化熵最低？
4. 哪种事件最容易出现单一 Token 占据绝大部分概率？
5. C2 的集中究竟来自 Mask 还是模型本身的概率分布？

输出：

`reports/P38_probability_space_analysis.md`

---

# 五、P38-D：分析最终几何多样性在哪个生成阶段丢失

这是第二个核心分析。

## D1. 固定生成进度分组

对所有成功重构的结构，将生成过程划分：

- 0%—25%。
- 25%—50%。
- 50%—75%。
- 75%—100%。

对于每个区间，计算：

- Token 事件数量。
- 合法候选数量。
- 归一化熵。
- Top-1 Margin。
- C2 Mask 移除概率质量。
- 各事件类型占比。

## D2. 最终几何结构距离

继续使用 P30 冻结的结构指纹。

另使用独立的几何角度指纹作为辅助评价。

不能为了得到更高的相关性修改指纹参数。

对于每个候选结构，计算：

- 平均最近邻距离。
- 平均两两几何距离。
- 几何簇数量。
- 与训练集的最近结构距离。
- 结构新颖性。

## D3. 决策位置与几何差异的关系

研究：

不同生成位置的熵、概率集中程度和最终几何结构差异之间是否存在关系。

例如：

\[
\operatorname{Corr}
\left(
H_t,
D_{\mathrm{geometry}}
\right)
\]

但不能直接把单个 Token 的熵与完整结构距离做简单相关，然后宣称因果关系。

需要按同一候选池构建配对分析。

## D4. 控制混杂因素

至少控制：

- Checkpoint。
- Task。
- Training Seed。
- 目标形成能条件。
- 晶系条件。
- 序列长度。
- 节点数量。
- 元素组成。
- 已完成边数量。

使用：

- 分层相关分析。
- Partial Correlation。
- 混合效应模型。
- 按候选池分组 Bootstrap。

同一候选池中的结构对不是完全独立样本。

不能直接将所有两两结构距离作为独立观测计算过窄的置信区间。

## D5. 区分三个阶段

最终必须判断：

A：节点声明阶段已经导致结构分布集中。

B：边端点选择阶段导致几何结构集中。

C：周期平移和边闭合阶段导致结构分布集中。

如果这些阶段都没有明显独立信号，不能强行选出一个作为根因。

输出：

`reports/P38_generation_stage_attribution.md`

---

# 六、P38-E：C2 组件级归因

P30 已经比较过 C0、C1、N1、N2、C2、C3。

本阶段进一步分析：

每种约束到底在什么位置减少了哪些候选。

## E1. 约束组件

分别分析：

1. EOS 限制。
2. 最大节点数限制。
3. 节点引用限制。
4. 边闭合预算。
5. 全节点覆盖预算。
6. 完整词法约束。

## E2. 每个组件的局部影响

对于同一个 Prefix，计算：

- C0 原始合法候选。
- 加入单项约束后的候选。
- 加入全部约束后的候选。

记录：

- 候选数量变化。
- 原始概率质量变化。
- 归一化熵变化。
- Top-1 Token 是否变化。
- Top-1 / Top-2 Margin 变化。

不能只统计某个约束拒绝了多少 Token。

必须分析它对剩余概率分布的影响。

## E3. 约束交互

分析：

- EOS + 覆盖预算。
- 节点数量 + 端点引用。
- 端点引用 + 边闭合。
- 完整词法 + 覆盖预算。

重点识别：

哪些约束单独影响不大，但组合后导致明显的概率集中。

不能将组件间交互直接解释为独立因果收益。

输出：

`reports/P38_constraint_component_attribution.md`

---

# 七、P38-F：受控反事实干预

这是本阶段最重要的一项实验。

前面的统计分析只能发现相关性。

要判断某个 Token 决策是否真正影响最终几何结构，需要做反事实干预。

本阶段允许使用冻结 Checkpoint 进行额外推理，但不训练模型。

## F1. 选择关键 Prefix

根据 P38-C、P38-D 结果，选择：

- 高集中度 Prefix。
- 中等集中度 Prefix。
- 高熵 Prefix。
- 节点选择 Prefix。
- 第一端点 Prefix。
- 第二端点 Prefix。
- 周期标签 Prefix。
- EOS Prefix。

优先选择对最终结构有潜在影响的端点决策。

## F2. 建立反事实候选

对于同一个 Prefix：

1. 保存原始模型 Logits。
2. 保存 C2 合法 Token 集合。
3. 记录原始采样 Token。
4. 选择其他合法候选 Token。
5. 分别强制选择替代 Token。
6. 从修改后的 Prefix 状态继续使用原始 C2 生成。
7. 完成三维结构重构。
8. 计算最终几何距离。

所有干预都必须保证：

- 替代 Token 属于当前 C2 合法集合。
- 后续继续执行原始 C2。
- 不修改其他约束。
- 不使用未来结构信息。
- 不使用人为修补后的 CIF。

## F3. 对照方式

对于同一个 Prefix：

- F0：原始模型采样 Token。
- F1：替代合法 Token A。
- F2：替代合法 Token B。
- F3：替代合法 Token C。

如果合法 Token 数量较少，尽可能穷举。

如果数量较多，按照原始概率和分布差异选择有代表性的候选。

每个干预分支使用多个独立 Sampling Seed。

不能只运行一次就认定替代 Token 会导致某种几何结构。

## F4. 因果评价

计算：

\[
\Delta D_{\mathrm{geometry}}
=
D_{\mathrm{geometry}}(S_{\mathrm{alternative}},S_{\mathrm{reference}})
\]

同时记录：

- 替代 Token 的原始概率。
- 替代 Token 的 C2 概率。
- 后续生成长度。
- 结构重构成功率。
- 合理结构率。
- 最终几何距离。

重点回答：

1. 改变第一端点是否明显改变最终结构？
2. 改变第二端点是否明显改变最终结构？
3. 改变周期标签是否明显改变最终几何指纹？
4. 某些位置的 Token 变化是否只改变字符串，不改变三维结构？
5. 是否存在少数决定几何结构分支的关键位置？

## F5. 干预失败处理

如果强制替代 Token 后：

- C2 Parser 状态无法继续。
- 后续合法候选集合为空。
- 结构无法重构。

必须保留失败结果。

不能只统计最终成功的反事实分支。

否则会产生幸存者偏差。

## F6. 预算

先对每个任务和 Checkpoint 选择有限数量 Prefix。

建议初始：

- 每个 Checkpoint 选取 10—20 个 Prefix。
- 每个 Prefix 选择 2—4 个合法替代 Token。
- 每个分支使用 2—3 个 Sampling Seed。

根据实际 GPU 推理和 CPU 重构成本决定是否扩大。

本阶段不要求完整 500 条正式生成评价，因为它是机制诊断，不是最终性能比较。

输出：

`reports/P38_counterfactual_intervention.md`

---

# 八、P38-G：研究自适应采样的理论可行性

只有 P38-F 找到明确的关键决策位置，才研究自适应采样。

本阶段不训练模型，不修改 C2。

## G1. 候选机制一：Entropy-aware Sampling

对合法分布：

\[
p_t(v)
\]

计算：

\[
H_t=-\sum_vp_t(v)\log p_t(v)
\]

研究：

根据归一化熵动态选择 Temperature。

候选形式：

\[
T_t=f(H_t^{norm})
\]

但不能提前认定高熵就应该提高 Temperature。

需要通过反事实干预结果判断：

- 哪些位置需要更多探索。
- 哪些位置必须保持较高确定性。
- 哪些位置的随机变化会破坏结构合理性。

## G2. 候选机制二：Event-aware Sampling

根据 Token 事件类型使用不同采样策略。

例如：

- 节点声明。
- 第一端点。
- 第二端点。
- 周期标签。
- EOS。

但不允许直接给不同事件类型设置不同 Temperature 后就称为算法创新。

必须证明事件类型和最终几何多样性之间存在稳定关系。

## G3. 候选机制三：Structure-aware Branching

根据当前 Prefix 的结构状态决定是否增加候选探索。

例如：

- 当多个合法端点概率接近时，增加分支探索。
- 当一个合法 Token 明显占优时，保持原始采样。
- 当结构已经接近闭合时，优先保证终止合法性。

必须完全保留 C2 合法候选集合。

不得通过放宽结构约束换取多样性。

## G4. 方案选择

根据 P38 的结果，最多保留两个最有依据的自适应采样方案。

如果没有明确的关键位置和因果证据，直接 STOP 新采样算法设计。

不要为了得到一个新算法而强行构造熵控制公式。

输出：

`reports/P38_adaptive_sampling_proposal.md`

---

# 九、P38-H：统计规范

本阶段涉及多个 Checkpoint、任务、请求和 Token 位置。

必须避免伪重复。

### 1. Token 级分析

Token 决策位置属于同一条序列的重复观测。

统计时必须考虑：

- Request ID。
- Crystal Group ID。
- Checkpoint。
- Task。
- Training Seed。

不能把所有 Token 位置当作完全独立样本。

### 2. 结构级分析

几何距离按照独立结构和候选池分组。

使用 Crystal Group Bootstrap。

### 3. 反事实分析

以 Prefix 为主要配对单位。

同一个 Prefix 下的多个干预分支属于配对观测。

必须保留全部分支，包括失败分支。

### 4. 多重比较

本阶段会测试多个 Token 类型和生成位置。

需要：

- 预先指定主要分析。
- 次要分析使用 FDR 或其他合理多重比较校正。
- 报告效应量。
- 报告 95% CI。

不能只挑选显著的位置作为最终结论。

### 5. 相关性与因果性

必须在报告中明确区分：

- 相关性证据。
- 预测性证据。
- 反事实干预证据。

不能把 Partial Correlation 直接称为因果贡献。

---

# 十、P38-I：执行顺序和资源安排

首先检查：

```bash
nvidia-smi
lscpu
free -h
df -h
```

不得终止其他任务。

### 第一阶段：CPU 历史数据审计

完成：

- Checkpoint 对账。
- Token Event Mapping。
- Parser 状态重建。
- C0/C2 概率分布统计。
- 几何多样性分组统计。

不需要 GPU 训练。

### 第二阶段：GPU 固定权重 Replay

如果历史 Logits 不完整：

使用冻结 Checkpoint 对历史 Prefix 进行 Teacher-forced Replay。

不更新参数。

记录 GPU Hours。

### 第三阶段：CPU 归因分析

完成：

- 合法候选数。
- 原始合法概率质量。
- Mask 后熵。
- 事件类型统计。
- 位置级几何相关性。
- 约束组件分析。

### 第四阶段：反事实 GPU 推理

只有找到候选关键位置后才执行。

使用少量 Prefix。

不训练模型。

### 第五阶段：自适应采样方案决策

根据因果干预结果判断是否有必要启动 P39。

如果没有明确的关键位置，STOP，不进行新算法训练。

### GPU 纪律

本阶段允许 GPU 推理，不允许完整 Transformer 训练。

所有历史 Checkpoint 只读。

---

# 十一、P38 交付物

建立：

`experiments/P38_token_level_diversity_attribution/`

生成：

1. `reports/P38_historical_data_audit.md`
2. `reports/P38_token_event_manifest.md`
3. `reports/P38_probability_space_analysis.md`
4. `reports/P38_generation_stage_attribution.md`
5. `reports/P38_constraint_component_attribution.md`
6. `reports/P38_counterfactual_intervention.md`
7. `reports/P38_adaptive_sampling_proposal.md`
8. `reports/P38_novelty_analysis.md`
9. `reports/P38_decision.md`
10. `reports/P38_experiment_summary.csv`

保存：

- 原始 Sample ID。
- Checkpoint SHA256。
- Token Event Manifest。
- Prefix Graph State。
- C0/C2 Logits。
- C2 Legal Mask。
- 概率分布统计。
- 几何指纹。
- 反事实分支。
- 结构重构结果。
- 统计分析脚本。
- SHA256 清单。

---

# 十二、最终必须回答的问题

## 关于概率空间

1. C2 平均移除了多少原始概率质量？
2. 哪种 Token 类型的合法候选数最少？
3. 哪种 Token 类型的 Mask 后熵最低？
4. 哪些位置的模型分布本身就高度集中？
5. C2 的集中主要来自 Mask 还是模型本身？

## 关于几何多样性

6. 几何多样性主要在哪个生成阶段开始下降？
7. 节点选择是否决定了后续结构分支？
8. 第一端点和第二端点哪个更重要？
9. 周期标签是否显著影响最终几何结构？
10. EOS 是否只是影响终止，还是也影响结构分布？

## 关于因果性

11. 改变合法 Token 是否能够改变最终三维结构？
12. 哪些位置的替代 Token 会产生明显几何变化？
13. 哪些位置虽然 Token 不同，但最终结构等价？
14. 哪些位置的替代选择会导致重构失败？

## 关于下一步算法

15. 是否存在少数关键决策位置？
16. 是否值得采用 Entropy-aware Sampling？
17. 是否值得采用 Event-aware Sampling？
18. 是否值得采用 Structure-aware Branching？
19. 哪种方案最有可能在不放宽 C2 的情况下改善几何多样性？
20. 是否已经具备进入 P39 自适应采样 Pilot 的证据？

---

# 十三、执行纪律

1. P14—P37 历史文件只读。
2. 不覆盖历史 Checkpoint。
3. 不修改 C0/C2。
4. 所有历史 C0 使用 P28 修复后的首 EOS 规则。
5. 不使用测试集调整采样策略。
6. 不使用完整未来图构造 Prefix 特征。
7. 不把相关性当作因果性。
8. 不把 Token Diversity 当作几何多样性。
9. 不将几何距离增加等同于结构质量提高。
10. 不只分析成功结构，必须保留失败分支。
11. 不把同一序列的多个 Token 当作独立样本。
12. 不进行完整模型训练。
13. 不因为某个事件类型有显著结果就直接宣布算法创新。
14. 不为了得到 GO 无限调整统计指标。
15. 如果没有找到稳定的关键决策位置，允许最终 STOP。

**本阶段最高优先级：通过逐 Token 概率分析和受控反事实干预，找到 C2 几何多样性下降的真正决策来源，为下一步设计有依据的自适应生成算法提供证据。**

现在开始执行 P38。