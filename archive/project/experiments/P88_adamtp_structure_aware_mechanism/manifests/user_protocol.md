# P88：AdaMTP 熵选位机制归因与 SLICES 结构感知多步预测
# Mechanism Attribution and Structure-Aware Adaptive Multi-Token Prediction

## 一、研究目标

项目目录：

`@PROJECT_ROOT@`

毕业论文：

《基于深度学习的材料逆向生成》

第一核心算法候选：

**C2：Dynamic Endpoint Reference and Closure-Budget Constrained Decoding。**

第二核心算法候选：

**AdaMTP：Adaptive Multi-Token Prediction。**

本轮目标不是直接宣称第二创新点成立，而是通过严格匹配实验，确认 AdaMTP 的核心机制是否具有独立收益，并判断能否进一步改进为 SLICES 专用的结构感知多步预测算法。

本轮必须回答：

1. AdaMTP 的熵选位是否真的优于随机选择？
2. 熵选位的收益是否只是来自不同 Token 类型的监督比例变化？
3. 周期标签等低覆盖结构事件是否因为熵阈值而失去有效监督？
4. 固定结构事件覆盖是否能够改善生成性能？
5. 结构事件感知监督是否能够进一步超过原始 AdaMTP？
6. 如果存在收益，能否形成具有独立算法机制的 Structure-Aware AdaMTP？

本轮采用单训练 Seed 的机制归因 Pilot。

不直接将结果作为论文最终确认性结论。

如果机制通过，再进入 P89 三 Seed 独立复验。

---

## 二、历史证据与实验边界

### 2.1 P86 结果

P86 大规模 Transformer 搜索已经完成。

第一轮结果：

| 方法 | ALIGNN 联合产出 | 相对 MLE |
|---|---:|---:|
| MLE | 48.5% | — |
| K2 | 47.5% | -1.0 pp |
| AdaMTP | 58.5% | +10.0 pp |
| SATFormer | 53.5% | +5.0 pp |
| MegaEMA | 51.5% | +3.0 pp |

P86 仅有一个训练 Seed。

### 2.2 P87 三 Seed 独立复验

| 方法 | 三 Seed 联合产出均值 ± SD |
|---|---:|
| MLE | 48.60% ± 4.65 |
| K2 | 55.00% ± 4.85 |
| AdaMTP | 54.13% ± 5.15 |
| SATFormer | 48.73% ± 9.58 |
| MegaEMA | 45.87% ± 6.89 |
| Reverse Curriculum MTP | 52.67% ± 6.24 |

P87 的 AdaMTP 相对 MLE 提高5.53 pp，Seed 级95% CI为[-17.67,+28.74]。

AdaMTP 三 Seed 平均比 K2 低0.87 pp。

最终裁决为 CONDITIONAL GO。

因此：

- AdaMTP 值得继续做机制研究。
- 还不能认定 AdaMTP 优于 K2。
- SATFormer 暂停。
- MegaEMA 停止。
- Reverse Curriculum 保留为课程学习对照。
- K2 保留为强训练基线。

### 2.3 P87 关键机制发现

P87 原始 AdaMTP 掩码在 t+2 位置的监督保留率：

| Token 类型 | 保留率 |
|---|---:|
| V 端点引用 | 约98.4% |
| 周期标签 | 约22.4% |

这说明熵选位可能造成不同结构事件之间的监督分配严重不均衡。

但是，目前尚不能判断：

1. 周期标签本身的预测熵较高。
2. 熵阈值导致周期标签被大量屏蔽。
3. 周期标签在训练数据中的数量较少。
4. AdaMTP 的收益主要来自减少困难辅助监督。
5. AdaMTP 的收益主要来自保留了容易预测的端点 Token。

必须从 P87 原始逐位置掩码、预测熵、Token 角色和训练日志中重新核实。

不能只根据98.4%和22.4%两个比例推断根因。

---

# 三、P88-A：恢复历史 AdaMTP 实现

首先读取：

`experiments/P87_positive_transformer_candidate_replication/`

重点读取：

- `reports/P87_final_decision.md`
- `reports/P87_three_seed_results.md`
- `reports/P87_equal_budget_and_cost.md`
- `reports/P87_mechanism_and_ablation.md`
- `reports/P87_second_innovation_recommendation.md`
- AdaMTP 原始实现。
- 熵校准代码。
- 逐 Token 熵日志。
- MTP 掩码日志。
- 训练配置。
- Checkpoint。
- 三个 Seed 的训练轨迹。
- 生成请求与评价结果。

必须恢复原始 AdaMTP 代码，不重新设计一个近似版本代替。

确认：

1. 熵如何计算。
2. 熵阈值如何选择。
3. 是否存在归一化。
4. 是否按预测距离分别选位。
5. 是否使用 Token 类型信息。
6. 每批保留多少辅助标签。
7. 掩码是否动态更新。
8. MTP Loss 如何归一化。
9. t+1、t+2 的监督如何处理。
10. 熵校准是否使用了验证集或测试集。

如果发现历史实现存在错误，必须先复核 P86/P87 的实际代码行为，不能静默修改后仍沿用原始 AdaMTP 名称。

P14—P87 历史文件全部只读。

---

# 四、P88-B：建立 SLICES 结构事件解析合同

本轮需要准确识别训练序列中不同 Token 的结构角色。

不能直接通过字符串位置猜测 Token 类型。

优先复用项目现有 SLICES Parser、Tokenizer 和结构事件解析器。

建立训练样本的 Token 级角色 Manifest。

建议分类：

| 角色 | 含义 |
|---|---|
| NODE_DECLARATION | 节点声明 |
| EDGE_U_ENDPOINT | 边的 U 端点 |
| EDGE_V_ENDPOINT | 边的 V 端点 |
| PERIODIC_LABEL | 周期标签 |
| EOS | 序列终止 |
| OTHER | 其他 Token |

实际分类必须以原始 SLICES 语法为准。

如果某个结构事件实际跨越多个 Token，必须根据真实 Tokenizer 映射处理。

不能假设一个语法符号一定对应一个模型 Token。

### B1. 结构事件解析

对每条 D20000 训练样本解析：

- 节点声明范围。
- 边事件范围。
- U/V 端点。
- 周期标签。
- EOS。
- 边事件起止位置。
- Token 到事件的映射。

输出：

`manifests/P88_token_role_manifest.parquet`

`manifests/P88_structural_event_manifest.parquet`

### B2. 解析正确性

随机抽取不少于200条训练样本进行人工可读审计。

检查：

- Token 角色映射。
- 边事件完整性。
- 端点对应关系。
- 周期标签位置。
- EOS 位置。
- Padding。
- 序列截断。

如果 Parser 无法可靠识别某种结构事件：

单独标记 UNKNOWN_ROLE。

不能强行归类。

### B3. 因果性和信息泄漏

非常重要：

**结构事件信息只用于选择哪些训练标签参与辅助 Loss，不允许将未来真实结构信息输入 Transformer。**

允许：

- 使用训练样本的真实 Token 角色作为 Loss Mask 元数据。
- 使用当前前缀的 Parser 状态。
- 使用已经生成或已经观察到的结构事件。
- 根据当前前缀统计已覆盖的周期轴。

禁止：

- 将未来端点值输入模型。
- 将未来周期标签输入模型。
- 将完整目标图作为模型输入。
- 使用 CIF、DFT 或 ALIGNN 结果选择训练掩码。
- 使用正式测试结构构造训练掩码。

所有结构状态特征必须严格由当前位置之前的前缀计算。

Mask 元数据不得参与主模型的输入 Embedding 或 Attention。

---

# 五、P88-C：七个训练实验臂

本轮正式设置七个实验臂。

| 编号 | 方法 | 目的 |
|---|---|---|
| A0 | MLE | 无辅助预测基线 |
| A1 | Standard K2 | 固定多步预测基线 |
| A2 | Original AdaMTP | 原始熵选位 |
| A3 | Random-Matched MTP | 只匹配辅助监督数量 |
| A4 | Type-Matched Random MTP | 同时匹配 Token 类型和预测跨度 |
| A5 | Fixed-Coverage MTP | 平衡结构事件监督覆盖 |
| A6 | Structure-Aware MTP | 结构事件感知的监督选择 |

所有 MTP 控制实验必须尽可能匹配：

- 主任务 Loss。
- 辅助预测距离。
- 每批辅助标签总数。
- 每个预测距离的辅助标签数量。
- Loss 归一化方式。
- Batch 数据。
- 训练步数。
- 数据顺序。
- 优化器。
- 学习率。
- 训练 Seed。

任何不能完全匹配的变量必须单独记录。

## C1. A0：MLE

原始 Conditional MLE。

\[
L_{\mathrm{MLE}}
=
-\sum_t\log p_\theta(x_{t+1}\mid x_{\leq t},c)
\]

不添加任何未来预测辅助 Loss。

## C2. A1：Standard K2

沿用 P87 标准 K2。

\[
L_{\mathrm{K2}}
=
L_{\mathrm{NTP}}
+
\lambda L_{\mathrm{MTP}}^{(2)}
\]

不修改预测 Head 和损失权重。

## C3. A2：Original AdaMTP

直接使用 P87 已验证的 AdaMTP。

\[
L_{\mathrm{AdaMTP}}
=
L_{\mathrm{NTP}}
+
\lambda
\sum_{t,k}
m_{t,k}^{H}L_{t,k}
\]

其中：

- \(m^H\) 为原始熵驱动掩码。
- \(k\) 为未来预测距离。

保留原始熵阈值、校准流程、预测跨度和 Loss 归一化方式。

## C4. A3：Random-Matched MTP

目的：

验证 AdaMTP 是否仅仅因为减少辅助监督数量而获得收益。

做法：

- 每个 Batch 使用与 AdaMTP 相同的辅助标签总数。
- 每个预测距离的标签数量相同。
- 在全部合法候选位置中随机选取。
- 不根据 Token 角色或熵进行优先选择。

随机数使用预先冻结的 Seed。

保存逐 Batch Mask。

如果 AdaMTP 使用动态 Mask 数量，则 Random-Matched 必须匹配每个 Batch 的实际数量，而不是只匹配全训练平均数量。

## C5. A4：Type-Matched Random MTP

目的：

判断 AdaMTP 的收益是否来自其 Token 类型覆盖分布，而不是熵选位本身。

做法：

- 每个 Batch 匹配 AdaMTP 的辅助标签总数。
- 匹配每个预测距离的数量。
- 匹配每个 Token 角色的数量。
- 在相同预测距离、相同 Token 角色的候选位置内随机选择。

例如：

如果 AdaMTP 当前 Batch 的 t+2 掩码包含：

- 多少个 V 端点。
- 多少个周期标签。
- 多少个节点声明。

Type-Matched Random 必须保持这些计数一致。

只改变同一角色内部具体选择哪些位置。

这是本轮判断熵选位独立价值最重要的对照之一。

如果 Type-Matched Random 与 AdaMTP 性能相同：

说明原始收益可能主要来自 Token 类型覆盖分布，而不是熵排序。

## C6. A5：Fixed-Coverage MTP

目的：

验证结构事件监督覆盖是否比 AdaMTP 的不均衡覆盖更有效。

采用固定、预注册的结构角色配额。

配额必须根据 D20000 训练集的可用候选位置统计制定。

优先考虑：

- NODE_DECLARATION。
- EDGE_U_ENDPOINT。
- EDGE_V_ENDPOINT。
- PERIODIC_LABEL。
- EOS。

具体分配规则：

1. 统计每种角色在各预测距离下的可用位置。
2. 对可用结构角色采用预先定义的均衡覆盖策略。
3. 某个角色候选不足时进行容量截断。
4. 将剩余配额重新分配给其他可用角色。
5. 保持每批总辅助标签数量与 AdaMTP 一致。
6. 保持每个预测距离的辅助标签数量与 AdaMTP 一致。

必须在正式训练前生成：

`manifests/P88_fixed_coverage_quotas.json`

配额不能根据正式生成结果调整。

A5 在各角色内部随机选取位置，不使用熵。

这样可以将结构角色覆盖与具体位置排序分开。

## C7. A6：Structure-Aware MTP

这是本轮最重要的算法候选。

目标：

**在相同辅助监督预算下，优先选择具有结构意义的未来预测事件。**

不直接增加 Transformer 模块。

不改变 MTP Head。

不修改 C2。

主要修改辅助监督掩码。

### 结构事件感知机制

以 SLICES 解析出的完整结构事件作为辅助监督选择单位。

重点考虑：

- 节点声明事件。
- U/V 端点引用事件。
- 周期边事件。
- EOS 终止事件。

优先研究边事件的完整性。

普通 AdaMTP 可能在不同 Token 位置独立选择预测标签。

Structure-Aware MTP 可以在不增加辅助标签预算的条件下，优先选择具有完整结构事件信息的预测位置。

### 结构状态评分

允许使用当前位置之前的 Parser 状态构建结构评分。

建议首先检查以下状态是否可以可靠获得：

1. 当前前缀已经声明的节点数。
2. 当前前缀已经完成的边数。
3. 当前已覆盖的周期轴数量。
4. 当前已声明节点的连接度分布。
5. 当前是否处于未完成的边事件中。

可以构造归一化的结构状态评分：

\[
S_t=
w_1D_{\mathrm{axis}}(t)
+
w_2D_{\mathrm{degree}}(t)
+
w_3D_{\mathrm{event}}(t)
\]

其中：

- \(D_{\mathrm{axis}}\)：当前前缀周期轴覆盖缺口。
- \(D_{\mathrm{degree}}\)：当前前缀节点连接不足程度。
- \(D_{\mathrm{event}}\)：当前前缀结构事件完整性状态。

实际公式必须根据原始 SLICES 语法和可获得的 Parser 状态确定。

不能为了获得收益临时增加指标。

必须在训练前冻结：

- 结构状态定义。
- 评分公式。
- 权重。
- 归一化方式。
- 预测跨度。
- 每批辅助标签预算。

优先采用简单、可解释、无需额外模型前向的评分。

### 结构事件选择

Structure-Aware MTP 必须满足：

- 总辅助标签数量与 AdaMTP 一致。
- 每个预测距离的标签数量一致。
- 各结构角色配额与 Fixed-Coverage 一致。
- 优先选择完整的结构事件组。
- 在相同配额内根据前缀结构状态评分进行选择。

如果完整事件组不能恰好满足标签预算：

采用确定性贪心选择。

剩余预算使用同角色候选位置填充。

记录：

- 完整事件覆盖率。
- 部分事件覆盖率。
- 不同结构角色覆盖。
- 结构评分分布。
- 预算匹配误差。

如果 Parser 无法可靠获得所需状态：

不得使用未来目标图构造评分。

将 A6 标记 ENGINEERING BLOCKED，但继续完成 A0—A5。

### 机制限制

Structure-Aware MTP 是本轮提出的探索性改进，不是已经证明有效的创新。

只有超过 A4、A5 和原始 AdaMTP，才允许进入后续独立复验。

---

# 六、P88-D：Mask 预算匹配和监督合同

这是本轮实验能否具有科学解释力的关键。

不能出现不同方法的辅助 Loss 数量差异过大，然后把结果归因于熵或结构选择。

### D1. 每 Batch 预算匹配

对每个 Batch 记录：

- 主任务有效 Token 数。
- t+1 辅助标签数。
- t+2 辅助标签数。
- 其他预测距离辅助标签数。
- 各 Token 角色标签数。
- 完整结构事件覆盖数。
- 总辅助 Loss 项数。

A3、A4、A5、A6 必须分别满足其预定匹配合同。

### D2. 预测跨度匹配

不能让一个方法主要使用 t+2，而另一个方法使用更多其他预测距离。

每个预测距离单独统计。

所有控制方法按照 A2 原始 AdaMTP 的预测跨度分布匹配。

### D3. Loss 归一化匹配

必须使用一致的 Loss 归一化。

建议：

\[
L_{\mathrm{total}}
=
L_{\mathrm{NTP}}
+
\lambda
\frac{
\sum_{t,k}m_{t,k}L_{t,k}
}{
\sum_{t,k}m_{t,k}
}
\]

实际以 P87 原始 AdaMTP 和 K2 的训练合同为准。

如果原始 AdaMTP 使用其他归一化方式，优先保留原始合同，并让匹配控制使用相同归一化。

不能因为辅助标签减少而无意中改变整个辅助 Loss 的权重。

### D4. 监督预算误差

目标：

- 总辅助标签数量精确匹配。
- 每个预测距离精确匹配。
- A4 的 Token 角色配额精确匹配。
- A5/A6 的结构角色配额精确匹配。

如果某些 Batch 由于候选位置不足而无法满足：

记录实际偏差。

不得通过静默填充或删除请求掩盖。

### D5. 熵校准成本

P87 AdaMTP 额外使用约69秒进行熵校准。

本轮必须：

1. 读取原始校准流程。
2. 确认校准使用的数据分割。
3. 只允许使用训练集或专用校准集。
4. 禁止使用正式测试集。
5. 记录校准 GPU 时间和 CPU 时间。
6. 将校准时间计入完整训练成本。
7. 区分冷启动成本与合法缓存复用成本。

如果不同 Seed 需要重新校准，不能将一次校准成本无限摊销到多个 Seed。

本轮只使用一个新 Seed，因此优先报告真实冷启动成本。

---

# 七、P88-E：训练实验设置

## E1. 实验组

| 实验臂 | 方法 |
|---|---|
| A0 | MLE |
| A1 | K2 |
| A2 | AdaMTP |
| A3 | Random-Matched MTP |
| A4 | Type-Matched Random MTP |
| A5 | Fixed-Coverage MTP |
| A6 | Structure-Aware MTP |

共7个训练运行。

## E2. 数据

统一使用：

D20000。

复用 P81/P82/P86/P87 封存数据 Manifest。

保持：

- 训练数据。
- 验证数据。
- Tokenizer。
- 预训练权重。
- 属性条件。
- 最大序列长度。
- Batch Size。
- 数据顺序。

不新增材料数据。

不使用伪标签。

## E3. Seed

本轮统一使用新的训练 Seed：

**8801。**

必须核实此前 P86/P87 未使用该 Seed。

所有实验臂使用相同的基础数据顺序和训练随机设置。

新增模块初始化采用各自预先冻结的初始化方式。

本轮只有一个训练 Seed，结果只能作为机制筛选证据。

## E4. Checkpoint

最大2000 Updates。

保存：

- Step0。
- Step250。
- Step500。
- Step1000。
- Step1500。
- Step2000。

所有方法使用相同开发集和普通早停合同。

允许 Step0 被选中。

如果选中 Step0，必须说明该方法没有获得独立训练收益。

正式测试前冻结：

- Checkpoint。
- SHA256。
- 选步记录。
- 模型配置。

## E5. 训练顺序

推荐顺序：

1. A2 Original AdaMTP，生成逐 Batch Mask Budget Trace。
2. A0 MLE。
3. A1 K2。
4. A3 Random-Matched。
5. A4 Type-Matched Random。
6. A5 Fixed-Coverage。
7. A6 Structure-Aware。

也可以在资源允许时并行，但必须保持各实验使用完全相同的训练 Batch 序列。

如果控制方法需要使用 A2 的逐 Batch 角色配额：

必须使用已经封存的 A2 Mask Budget Trace。

不能在不同控制方法之间重新估算不同的配额。

---

# 八、P88-F：独立生成评价

本轮使用全新开发请求和正式请求。

不能复用 P86/P87 的测试请求。

### F1. 请求预算

建议：

- 开发集：每臂200条请求。
- 正式测试：每臂300条请求。

七个实验臂使用完全相同的 Request Manifest。

正式请求总数：

\[
7\times300=2100
\]

所有失败、超时和未决结构保留在分母。

如果 Benchmark 发现预算不足：

必须在正式请求冻结前统一缩小所有方法的请求数。

不能看到结果后修改请求预算。

### F2. 属性目标

沿用主目标：

\[
E_f=-1.00\pm0.35\ \mathrm{eV/atom}
\]

本轮不新增属性目标。

不重新开展多目标控制实验。

### F3. 解码

所有方法统一使用原始 C2：

- 相同 Temperature。
- 相同 Top-k。
- 相同 Top-p。
- 相同最大序列长度。
- 相同 EOS。
- 相同 CIF 重构。
- 相同合理性规则。
- 相同 StructureMatcher。
- 相同共同参考库。

不修改 C2。

不引入新的候选重排序。

不为任何方法单独调整采样参数。

### F4. 属性评价

主评价器：

官方冻结 ALIGNN。

辅助评价器：

P0。

不重新进行评价器准入审计。

不将代理预测称为真实 DFT。

### F5. 主要指标

\[
Y_{\mathrm{joint}}
=
\frac{
N_{\mathrm{reasonable,unique,novel,proxyhit}}
}{
N_{\mathrm{requests}}
}
\]

同时报告：

- 合理结构率。
- 合理唯一率。
- 共同库外合理唯一率。
- ALIGNN 联合产出率。
- P0 联合产出率。
- 代理形成能 MAE。
- 属性评价覆盖率。
- 训练集匹配率。
- 重复率。
- E2/E3 覆盖。
- 几何多样性。
- Validation NLL。

NLL 不能替代自由生成结果。

---

# 九、P88-G：核心机制比较

这是本轮最重要的结果。

必须分别完成以下比较。

## G1. AdaMTP vs Random-Matched

目的：

验证熵选位是否优于仅仅减少辅助监督数量。

如果：

\[
Y_{\mathrm{AdaMTP}}
>
Y_{\mathrm{RandomMatched}}
\]

且监督数量、跨度和 Loss 归一化匹配，则说明熵选位具有潜在独立价值。

如果两者没有差异：

不能继续声称熵选位本身带来收益。

## G2. AdaMTP vs Type-Matched Random

目的：

排除 Token 角色覆盖分布造成的混淆。

如果：

\[
Y_{\mathrm{AdaMTP}}
>
Y_{\mathrm{TypeMatchedRandom}}
\]

说明在相同 Token 类型覆盖条件下，熵选择具体位置可能具有额外价值。

如果两者相近：

原始 AdaMTP 的收益可能主要来自 Token 类型选择比例，而不是熵排名本身。

## G3. Fixed-Coverage vs Type-Matched Random

目的：

验证均衡结构事件覆盖是否有效。

如果 Fixed-Coverage 更好：

说明监督覆盖分配可能是重要因素。

如果没有收益：

不应该仅凭周期标签保留率较低，就认为提高周期标签监督一定有帮助。

## G4. Structure-Aware vs Fixed-Coverage

目的：

验证结构事件感知选择是否具有独立价值。

如果：

\[
Y_{\mathrm{StructureAware}}
>
Y_{\mathrm{FixedCoverage}}
\]

且二者辅助监督预算完全匹配：

才有证据支持结构状态选择机制。

如果两者相近：

说明结构事件分组或前缀状态评分没有提供额外收益。

## G5. Structure-Aware vs AdaMTP

目的：

判断 SLICES 专用结构感知监督是否能够超过成熟 AdaMTP。

这是下一阶段最重要的算法比较之一。

## G6. 与强基线比较

所有候选还必须与：

- MLE。
- K2。

进行比较。

不能只超过 Random-Matched 就认定第二创新点成立。

---

# 十、P88-H：机制分析与统计

本轮一个 Seed。

所有请求级 Bootstrap 只能反映请求波动，不能证明跨训练 Seed 稳定性。

建议进行4000次 Request Group Bootstrap。

必须分别报告：

- 每臂正式请求数。
- 配对差值。
- 请求级95% CI。
- 各 Seed 结果（本轮只有8801）。
- Mask 监督数量。
- Token 角色覆盖。
- 训练计算成本。

### H1. 熵分布

绘制：

- 节点声明熵。
- U 端点熵。
- V 端点熵。
- 周期标签熵。
- EOS 熵。

同时区分：

- 全词表熵。
- 合法 Token 集合内熵。

如果使用 C2 合法集合熵进行诊断，必须单独报告，不能擅自改变原始 AdaMTP 的熵选位算法。

### H2. Mask 覆盖

输出：

- 每种 Token 的候选数量。
- 实际监督数量。
- 监督保留率。
- 各预测距离保留率。
- 每批监督数量波动。
- 不同结构事件覆盖率。

重点检查：

P87 的 V 端点98.4%与周期标签22.4%的差异是否能够复现。

### H3. 梯度与训练损失

统计：

- NTP Loss。
- 各预测距离 MTP Loss。
- 不同 Token 类型辅助 Loss。
- 各任务梯度范数。
- 训练吞吐。
- 有效 Token。
- 辅助监督数量。

如果不同方法梯度范数差异明显：

记录并分析。

不能因为梯度范数大就认定某个结构事件更重要。

### H4. 概率分布

必要时复用 P86 的概率分布分析：

- 全词表预测熵。
- 合法集合预测熵。
- 合法 Token 总概率质量。
- 不同结构 Token 的 Top-k 候选。
- C0/C2 结果差异。

本轮不进行完整概率机制重新审计，只对有明显差异的实验臂开展分析。

---

# 十一、P88-I：GO/STOP 标准

本轮是单 Seed 机制 Pilot。

不要求立即通过最终论文确认门。

但必须有清晰的机制证据。

## I1. 熵选位独立价值 GO

建议满足：

1. AdaMTP 超过 Random-Matched。
2. AdaMTP 超过 Type-Matched Random，或有明确的其他机制收益。
3. 辅助标签数量和预测跨度严格匹配。
4. P0 不存在明显反向证据。
5. 结构质量护栏通过。
6. 训练成本完整计入。

如果 AdaMTP 只超过 Random-Matched，但没有超过 Type-Matched Random：

只能认为 Token 角色覆盖可能解释部分收益，不能确认熵排名的独立贡献。

## I2. Fixed-Coverage GO

如果 Fixed-Coverage 超过 Type-Matched Random：

说明固定的结构角色监督覆盖可能具有收益。

但必须检查收益是否仅来自更多周期标签监督，而不是更合理的结构事件分配。

## I3. Structure-Aware GO

建议满足：

- Structure-Aware 超过 Fixed-Coverage。
- Structure-Aware 超过 AdaMTP。
- 辅助监督预算一致。
- 请求级结果支持正向收益。
- 结构质量没有明显退化。
- P0 不存在明确反向结果。

如果只有结构事件覆盖率提高，但生成质量没有改善：

不得放行。

## I4. CONDITIONAL GO

如果存在正向收益，但区间较宽：

只允许进入一次三 Seed 独立复验。

不能直接作为论文第二创新点。

## I5. STOP

如果：

- AdaMTP 与随机匹配没有差异。
- 类型匹配后熵选位收益消失。
- Fixed-Coverage 没有收益。
- Structure-Aware 没有超过固定覆盖。
- 所有方法只改善 NLL。
- 生成指标没有改善。

则停止当前机制改进路线。

保留 K2 为训练基线。

不通过更改阈值或增加结构权重无限挽救算法。

---

# 十二、P88-J：如果通过，下一步算法是什么？

根据本轮结果选择唯一一个方向。

### 情况一：熵选位本身有效

研究：

**Structure-Calibrated Adaptive MTP。**

在熵驱动基础上进一步研究：

- 不同 Token 角色的熵校准。
- 预测跨度与熵阈值的联合分配。
- 监督预算约束。
- 跨结构事件的辅助监督分配。

必须超过原始 AdaMTP。

### 情况二：类型覆盖比熵排名更重要

研究：

**Structure-Role Balanced MTP。**

根据结构事件和 Token 角色分配未来监督预算。

重点不是增加周期标签权重，而是研究在固定辅助预算下如何最大化结构序列的学习收益。

### 情况三：结构事件分组具有额外收益

研究：

**Event-Coherent Multi-Token Prediction。**

将完整结构事件作为辅助预测单位。

研究：

- 边事件完整预测。
- 事件边界。
- 事件内部 Token 联合监督。
- 预测跨度与事件跨度的匹配。

必须证明完整事件监督优于同 Token 数量的随机分散监督。

### 情况四：所有机制都没有独立收益

停止 AdaMTP 结构感知改进。

不启动新的结构权重实验。

重新评估其他成熟算法，但不重复 P86/P87 已有阴性结果。

---

# 十三、服务器与资源配置

服务器：

`compute-2`

指定物理 GPU：

**0、6。**

共享模式。

允许与其他任务共享 GPU。

不得独占显卡。

不得终止其他任务。

不得修改其他任务配置。

GPU 预算上限：

**4 GPU·h。**

包括：

- 7个训练运行。
- 熵校准。
- 开发集选步。
- 2100条正式生成。
- ALIGNN/P0评价。
- 必要的机制诊断。

启动前执行：

```bash
hostname
nvidia-smi
nvidia-smi -L
nvidia-smi pmon -c 1
lscpu
free -h
df -h
```

执行策略：

1. CPU 完成 Token 角色解析和事件 Manifest。
2. 冻结 Mask 配额。
3. 先运行 Original AdaMTP，生成逐 Batch 监督预算记录。
4. 其他匹配控制臂读取该记录。
5. 依次或并行训练。
6. 训练完成后统一生成和评价。
7. CPU 并行处理 CIF 重构、去重和 Bootstrap。

不必等待所有 CPU 诊断完成后才启动第一个 GPU 任务，但正式训练前必须冻结监督预算合同。

支持断点续传。

如果预算不足：

优先保证七个实验臂的训练和核心 C2 生成评价。

不得只训练 AdaMTP 和 Structure-Aware 后就宣称已经完成机制归因。

如果 A6 工程受阻：

保留失败记录，继续完成 A0—A5。

不自动追加预算。

---

# 十四、交付要求

新建：

`experiments/P88_adamtp_structure_aware_mechanism/`

P14—P87 全部历史结果只读。

核心报告：

1. `reports/P88_protocol.md`
2. `reports/P88_token_role_and_event_audit.md`
3. `reports/P88_mask_budget_matching.md`
4. `reports/P88_training_results.md`
5. `reports/P88_generation_results.md`
6. `reports/P88_entropy_and_structure_mechanism.md`
7. `reports/P88_ablation_results.md`
8. `reports/P88_next_algorithm_recommendation.md`
9. `reports/P88_final_decision.md`
10. `reports/P88_experiment_summary.csv`

保存：

- Token 角色 Manifest。
- 结构事件 Manifest。
- 原始 AdaMTP Mask。
- 每批监督预算。
- 固定覆盖配额。
- 结构评分公式。
- 结构评分结果。
- 所有训练配置。
- Checkpoint。
- SHA256。
- 训练日志。
- 开发请求。
- 正式请求。
- SLICES。
- CIF。
- ALIGNN/P0预测。
- StructureMatcher 结果。
- Bootstrap 原始数据。
- GPU/CPU 资源账本。

禁止覆盖 P87 原始结果。

禁止将控制实验的失败记录删除。

不生成大量重复报告。

---

# 十五、最终结果表

## 表一：Mask 预算匹配

| 方法 | 主任务Token | t+1标签数 | t+2标签数 | 节点声明覆盖 | U覆盖 | V覆盖 | 周期标签覆盖 | EOS覆盖 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| K2 | | | | | | | | |
| AdaMTP | | | | | | | | |
| Random-Matched | | | | | | | | |
| Type-Matched Random | | | | | | | | |
| Fixed-Coverage | | | | | | | | |
| Structure-Aware | | | | | | | | |

## 表二：正式生成结果

| 方法 | 合理唯一率 | 共同库外唯一率 | ALIGNN联合产出 | P0联合产出 | 代理MAE |
|---|---:|---:|---:|---:|---:|
| MLE | | | | | |
| K2 | | | | | |
| AdaMTP | | | | | |
| Random-Matched | | | | | |
| Type-Matched Random | | | | | |
| Fixed-Coverage | | | | | |
| Structure-Aware | | | | | |

## 表三：核心机制差值

| 比较 | ALIGNN联合产出差 | 95%请求级CI | P0差值 | 结构护栏 | 结论 |
|---|---:|---|---:|---|---|
| AdaMTP−Random | | | | | |
| AdaMTP−Type-Matched | | | | | |
| Fixed−Type-Matched | | | | | |
| Structure-Aware−Fixed | | | | | |
| Structure-Aware−AdaMTP | | | | | |
| Structure-Aware−K2 | | | | | |

## 表四：实际训练成本

| 方法 | Updates | 主任务Token | 辅助Token | 校准时间 | GPU·h | 峰值显存 |
|---|---:|---:|---:|---:|---:|---:|
| MLE | | | | | | |
| K2 | | | | | | |
| AdaMTP | | | | | | |
| Random-Matched | | | | | | |
| Type-Matched Random | | | | | | |
| Fixed-Coverage | | | | | | |
| Structure-Aware | | | | | | |

## 表五：第二创新点准入

| 候选 | 独立机制证据 | 生成收益 | 监督预算公平性 | 历史去重 | 决策 |
|---|---|---|---|---|---|
| 熵选位 | | | | | |
| 类型覆盖 | | | | | |
| 固定结构覆盖 | | | | | |
| 结构事件感知 | | | | | |

---

# 十六、最终必须回答的问题

1. P87 的98.4% V端点和22.4%周期标签覆盖率能否复现？
2. 不同结构 Token 的预测熵是否存在系统性差异？
3. AdaMTP 的辅助监督数量是否明显少于 K2？
4. 相同监督数量下，AdaMTP 是否优于随机掩码？
5. 匹配 Token 类型覆盖后，熵选位是否仍有独立收益？
6. 固定结构事件覆盖能否改善生成性能？
7. 结构事件分组能否改善完整边事件预测？
8. 前缀结构状态是否能够帮助选择更有价值的辅助监督位置？
9. Structure-Aware 是否优于 Fixed-Coverage？
10. Structure-Aware 是否优于原始 AdaMTP？
11. 这些收益是否能在 ALIGNN 和 P0 两个评价器上得到支持？
12. 共同库外合理唯一率是否保持？
13. 收益是否来自减少困难 Token 的辅助监督？
14. 收益是否来自不同结构事件之间的监督重新分配？
15. 熵校准成本计入后，AdaMTP 是否仍然具有实际价值？
16. 哪个机制最值得进行三 Seed 独立复验？
17. 是否有足够依据提出 Structure-Aware AdaMTP？
18. 下一阶段最值得开展的唯一算法改进是什么？

---

# 十七、研究纪律

- 不修改 P87 的 CONDITIONAL GO 裁决。
- 不重新搜索其他 Transformer 架构。
- 不重新训练 ResFormer、Canon、DenseFormer、Gated Attention。
- 不重新训练 SATFormer、MegaEMA。
- 不修改标准 K2。
- 不修改 C2。
- 不修改 Tokenizer。
- 不修改 D20000。
- 不修改形成能目标窗口。
- 不修改共同参考库。
- 不使用伪标签。
- 不使用正式测试数据选择熵阈值。
- 不使用正式测试数据构造 Mask。
- 不将未来 Token 输入 Transformer。
- 不使用完整未来图构造结构评分。
- 不让结构事件 Manifest 成为额外模型输入。
- 不允许不同方法辅助 Loss 归一化不一致。
- 不允许不同方法辅助标签数量不受控制。
- 不将请求级 Bootstrap 当作训练 Seed 级统计。
- 不将单 Seed 机制收益称为跨 Seed 确认性收益。
- 不以验证 NLL 替代自由生成质量。
- 不将代理属性评价称为真实 DFT。
- 不通过调整熵阈值追求最好结果。
- 不通过修改结构权重挽救阴性实验。
- 不超过4 GPU·h。
- 不独占 GPU。
- 不终止其他任务。
- 所有失败和阴性结果完整保留。

---

# 十八、开始执行

现在正式执行 P88。

使用：

`compute-2`

物理 GPU：

`0、6`

共享模式。

首先恢复 P87 原始 AdaMTP 实现和逐 Token 熵日志。

随后完成：

1. SLICES Token 角色解析。
2. 结构事件解析。
3. P87 熵掩码分布复核。
4. 七个实验臂的监督预算合同。
5. 固定覆盖配额。
6. 结构状态评分规则。
7. 七个实验臂的单 Seed 训练。
8. 独立开发集选步。
9. 全新300条/臂的 C2 正式生成。
10. ALIGNN/P0评价。
11. 核心机制对照。
12. 计算成本分析。
13. 最终 GO/CONDITIONAL GO/STOP 裁决。

不要只输出计划。

不要只进行 Token 统计后就停止。

必须实际完成预算内的训练、生成和机制比较。

如果结构事件解析失败，保留 A6 的工程失败记录，但必须继续完成其他实验臂。

如果 Structure-Aware 没有超过匹配控制，不得将其包装成创新点。

如果原始 AdaMTP 的熵选位没有独立收益，明确指出，不再通过增加权重或更换阈值无限修改。

最终只允许推荐一个最值得进入 P89 三 Seed 复验的算法。

**最终研究目标：在相同多步预测监督预算下，找到一种真正利用 SLICES 结构信息、能够提高 Transformer 晶体生成能力的自适应监督机制，并证明它超过普通 MLE、标准 K2、原始 AdaMTP 和匹配随机对照。**