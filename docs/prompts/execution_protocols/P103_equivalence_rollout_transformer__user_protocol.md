# P103：SLICES 等价表示感知与自回归生成一致性研究

# Equivalence-Aware Representation and Autoregressive Consistency for SLICES Generation

## 一、研究背景与核心目标

项目：

`@PROJECT_ROOT@`

毕业论文：

《基于深度学习的材料逆向生成》

### 当前研究成果

第一创新点候选：

C2：Dynamic Endpoint Reference and Closure-Budget Constrained Decoding。

强训练基线：

K2：Parallel Multi-Token Prediction。

结构生成增强：

PRA：Pointer Reference Attention，当前定位为 L2 级 SLICES 任务适配。

已经停止的路线：

- NIAM：P101 STOP。
- RCRQ：STOP。
- ICRA：STOP。
- 几何可识别性 Transformer：P102 STOP。
- PRA-K2：未证明稳定的多目标收益。
- 通用 MoE、Attention、Residual 架构搜索：当前配置未取得足够收益。

### 本轮研究目标

不再继续增加 Pointer、Gate、Attention Head 或 MoE。

重新从 SLICES 的数据表示和自回归训练机制寻找第二创新点。

重点研究两个问题。

**问题一：等价结构表示。**

同一个晶体结构可能存在多种有效的 SLICES 序列化表示。

如果这些序列在结构层面等价，但 Token 顺序、节点编号或边的排列不同，普通自回归 Transformer 是否会将它们当成完全不同的训练目标？

能否通过结构等价关系，让模型学习与序列化顺序更加解耦的结构表示？

**问题二：自回归训练与自由生成之间的差距。**

普通 MLE 训练使用真实历史前缀，但推理时使用模型自己生成的前缀。

如果早期 Token 发生偏差，后续预测可能持续受到影响。

能否让训练过程更加关注模型自身生成的前缀和完整结构质量？

这两个问题分别对应：

- 表示层面的不变性。
- 训练与推理分布的一致性。

本轮不重新训练完整模型，不启动 GPU，不进行 DFT。

重点完成历史数据恢复、等价关系数学定义、CPU 实证分析、文献研究和算法候选筛选。

**最终最多保留两个方向进入 P104，且不要求必须获得 GO。**

---

# 二、历史实验恢复

首先恢复 P14—P102 中与等价表示、数据增强、自回归生成相关的实验。

## 2.1 MatterGPT 基线

恢复：

- 原始 MLE Checkpoint。
- D20000 训练数据。
- Tokenizer。
- SLICES Parser。
- 结构到 SLICES 的转换器。
- P96 修复后的重构后端。
- C2。
- K2。

重点确保所有历史数据使用相同的结构身份定义。

## 2.2 随机等价视图增强历史实验

这是本轮优先恢复的历史成果。

搜索历史记录中关于：

- Random Equivalent Views。
- Equivalent Serialization。
- SLICES Augmentation。
- Random Graph Ordering。
- Node Permutation。
- Edge Ordering。
- Periodic Graph Equivalence。

恢复此前随机等价视图实验的：

- 原始结构清单。
- 生成的等价视图。
- 1,847 条历史监督结构。
- 其中1,734条可用样本的具体原因。
- 不可用样本的失败归因。
- 训练数据 Manifest。
- 训练日志。
- 结构 SHA256。
- 原始 SLICES。
- 转换前后图证书。

必须回答：

1. 1,734条可用样本是否真的对应同一个周期晶体结构？
2. 等价关系采用什么定义？
3. 是否仅仅是 Token 顺序变化？
4. 是否保持元素标签？
5. 是否保持周期边位移？
6. 是否保持多重边、自环和周期轴信息？
7. 是否存在不同结构被错误判为等价？
8. 是否存在相同结构被错误判为不等价？

不能仅凭字符串不同就认为存在结构增强。

不能仅凭相同组成就认为结构等价。

## 2.3 P82—P83

恢复：

- D20000 数据。
- MLE。
- K2。
- 等预算结果。
- 多目标属性条件结果。

用于建立强基线。

## 2.4 P93—P101

恢复：

- 三个训练 Seed。
- 自由生成逐请求记录。
- Teacher-Forced 指标。
- 端点预测。
- 序列长度。
- EOS。
- 失败归因。
- P96 重构状态。
- 合理唯一率。
- 库外合理唯一率。

重点检查：

P100/P101 已经发现，局部节点身份预测改善不一定传递到自由生成。

需要判断这种差异是否与序列化表示敏感性有关。

## 2.5 P102

恢复：

- 199个参数化结构族。
- 周期图诊断。
- 结构等价相关结果。
- 44篇文献目录。
- 可识别性与简单图统计的对照。

P102 已经 STOP。

不得重新启动几何可识别性 Transformer。

但可以复用已经确认的周期图和结构身份工具。

---

# 三、P103-A：建立严格的 SLICES 等价关系

这是本轮最重要的理论任务。

不能把所有序列变换都称为等价增强。

必须首先定义什么是等价。

## A1. 建立三层等价关系

建议区分：

### Level 1：序列化等价

不同 Token 序列经过 Parser 后，得到相同的规范化周期图。

例如：

- 节点声明顺序变化。
- 节点编号变化。
- 边事件顺序变化。
- 在语法允许的范围内改变边的表示顺序。

但必须确认变换不会改变实际边的方向语义和周期位移。

### Level 2：周期图等价

两个序列解析得到的周期图在保持以下属性时同构：

- 元素标签。
- 节点身份对应关系。
- 边数量。
- 多重边。
- 自环。
- 有向边语义。
- 周期位移。
- 周期晶格约束。
- 周期子群信息。

必须使用经过验证的图同构和周期图等价算法。

不能只比较节点数、边数或组成。

### Level 3：三维晶体等价

使用 P96 的结构匹配合同，判断：

- 晶胞。
- 原子种类。
- 周期坐标。
- 原子排列。
- 晶格对称等价。
- 周期结构匹配。

只有通过严格结构匹配，才能认为两个 CIF 对应相同的三维晶体结构。

注意：

周期图等价不一定意味着三维晶体唯一。

P96 中的参数化结构族不能被强行归为唯一三维晶体。

## A2. 等价变换分类

逐项研究：

| 变换 | 是否可能等价 | 验证条件 |
|---|---|---|
| 节点重新编号 | 是 | 保持节点身份映射 |
| 节点声明顺序变化 | 待验证 | 正确更新引用 |
| 边事件顺序变化 | 待验证 | 不改变结构语义 |
| 节点编号置换 | 待验证 | 所有端点同步置换 |
| 周期代表元改变 | 待验证 | 正确更新周期位移 |
| 边方向表示变化 | 待验证 | 必须保持方向和位移语义 |
| Token 同义替换 | 不预设 | 必须符合 Parser 语法 |
| 任意 Token Shuffle | 否 | 不允许破坏结构语义 |

不能直接采用普通 NLP 的随机 Token Shuffle。

## A3. 规范化表示

研究是否能够建立：

\[
C(G)=\operatorname{Canonicalize}(G)
\]

其中：

- \(G\) 是解析后的周期图。
- \(C(G)\) 是规范化图表示。

要求：

1. 等价周期图得到相同规范表示。
2. 非等价周期图尽可能得到不同指纹。
3. 保留多重边和自环。
4. 保留周期位移。
5. 处理节点身份置换。
6. 处理周期代表元变化。
7. 具有确定性。
8. 可以记录规范化过程。

注意：

规范化周期图不一定存在唯一、最短或最自然的 SLICES 字符串。

不要将图规范化和序列规范化混为一谈。

输出：

`reports/P103_equivalence_definition.md`

`reports/P103_equivalence_transformation_catalog.csv`

---

# 四、P103-B：等价数据集构建与审计

本轮重点利用已有数据。

不从零开始构造大量新样本。

## B1. 数据来源

优先：

1. 历史1,734条可用随机等价视图。
2. D20000监督结构。
3. P93三个训练Seed的历史数据。
4. P101自由生成样本。
5. P96历史唯一CIF。
6. 已有等价结构匹配结果。

不同数据来源必须分别标记。

不能将训练结构和测试结构混合。

## B2. 等价视图清单

建立：

`manifests/P103_equivalent_view_manifest.csv`

每条记录包含：

- Material ID。
- Structure ID。
- Original SLICES。
- Equivalent SLICES。
- 原始周期图指纹。
- 等价周期图指纹。
- 原始 CIF SHA256。
- 等价关系等级。
- 节点映射。
- 边映射。
- 周期位移映射。
- 生成方法。
- 是否通过 Parser。
- 是否通过周期图认证。
- 是否通过三维结构匹配。
- 是否存在参数化结构族。

## B3. 数据泄漏

必须按规范化结构身份分组划分。

同一晶体的：

- 原始 SLICES。
- 等价 SLICES。
- 随机视图。
- 节点置换视图。
- 不同边排列视图。

必须全部进入同一个数据划分。

不能将同一结构的不同序列化视图拆到训练和测试中。

同时按 Material ID 检查数据暴露。

## B4. 等价视图数量

对每个结构统计：

- 有效视图数量。
- 视图长度。
- Token 分布。
- 节点声明顺序。
- 边顺序。
- 结构复杂度。
- 变换类型。

分析不同结构是否具有不同数量的等价表示。

不能让等价视图较多的结构无意中获得过高训练权重。

## B5. 负样本和近似等价样本

建立严格区分：

- 真正等价。
- 相同组成但不同拓扑。
- 相同周期图但不同几何。
- 同拓扑不同三维结构。
- 不同结构但具有相似 Token 分布。

不能将不同多晶型直接作为等价视图。

输出：

`reports/P103_equivalent_dataset_audit.md`

`reports/P103_equivalent_view_statistics.csv`

---

# 五、P103-C：等价表示敏感性诊断

这是本轮第一个核心实验。

目标：

**检查原始 MatterGPT 是否对同一晶体的不同合法 SLICES 表示过度敏感。**

本轮只使用历史 Checkpoint 和已有日志。

如果没有保存的 Logits/Hidden States，不进行新的 GPU Forward。

## C1. Teacher-Forced NLL

对同一结构的多个等价序列：

分别计算历史已有的：

\[
NLL(s_i\mid c)
=
-\log p_\theta(s_i\mid c)
\]

其中每条完整序列必须包含 EOS。

报告：

- 每个结构的不同等价视图 NLL。
- 每 Token 平均 NLL。
- 视图之间的 NLL 方差。
- 结构之间的 NLL 方差。
- 规范序列与随机视图差异。

必须注意：

不同长度的序列不能只比较未经归一化的 NLL。

应同时报告完整序列对数似然和每 Token 归一化结果。

## C2. 表示一致性

如果历史 Hidden States 存在：

在完成节点和边对齐后比较：

- Node Representation。
- Edge Representation。
- Graph Representation。
- Pooling Representation。

使用：

- Cosine Similarity。
- Centered Kernel Alignment（CKA）。
- Representation Distance。
- Rank Correlation。

不能直接比较未对齐的节点位置。

不同序列的第5个 Token 未必表示同一个节点或同一条边。

## C3. 下一 Token 分布一致性

对两个等价序列：

恢复对应的结构事件。

比较同一语义事件下的：

- Vocabulary Distribution。
- Endpoint Distribution。
- Token Rank。
- Conditional NLL。

需要建立正确的节点映射和边映射。

如果两个等价序列在语义上处于不同生成阶段：

不能直接比较它们的下一 Token 分布。

## C4. 序列化敏感性指标

定义结构级敏感性：

\[
S(G)=
\operatorname{Var}_{s\in\mathcal E(G)}
\left[
\frac{NLL(s)}{|s|}
\right]
\]

其中：

\(\mathcal E(G)\) 是已经验证的有限等价视图集合。

另外报告：

- Top-k 预测一致性。
- 节点身份表示一致性。
- 图表示一致性。
- 序列长度变化。
- EOS 位置变化。

注意：

有限等价视图上的方差只是经验敏感性，不等于整个等价类的真实方差。

## C5. 与简单增强对照

比较：

- 原始序列。
- 随机节点顺序。
- 随机边顺序。
- 节点和边联合变换。
- 规范化序列。

判断模型究竟对哪种变换最敏感。

输出：

`reports/P103_equivalence_sensitivity.md`

---

# 六、P103-D：Equivalence-Aware Transformer 算法候选

这是第二创新点的主要候选。

本轮只进行数学定义和历史数据验证。

不训练完整模型。

至少研究四种方法。

## D1. Random Equivalent View Augmentation

暂定：

**REVA：Random Equivalent View Augmentation**

对同一周期晶体随机采样合法的 SLICES 等价视图：

\[
s'\sim q(s'\mid G)
\]

训练：

\[
L_{\mathrm{REVA}}
=
-\mathbb E_{s'\sim q}
\log p_\theta(s'\mid c)
\]

重点研究：

1. 是否能降低序列化敏感性？
2. 是否能提高等价视图覆盖？
3. 是否会导致序列长度分布变化？
4. 是否会让模型学会不同节点编号的映射？
5. 是否影响原始生成分布？
6. 是否增加训练计算量？
7. 是否提高自由生成的结构多样性？

历史已有随机等价视图增强结果必须优先复核。

不能直接将历史收益当作确认性结果。

## D2. Equivalence-Class Marginal Likelihood

暂定：

**ECML：Equivalence-Class Marginal Likelihood**

同一个周期图可能有多个有效序列化表示。

理论上：

\[
P(G\mid c)
=
\sum_{s\in\mathcal E(G)}
P_\theta(s\mid c)
\]

因此：

\[
L_{\mathrm{ECML}}
=
-\log
\sum_{s\in\mathcal E(G)}
P_\theta(s\mid c)
\]

但实际完整等价类可能非常大，无法全部枚举。

必须研究：

- 有限等价视图近似。
- Monte Carlo 估计。
- LogSumExp 数值稳定性。
- 视图采样偏差。
- 不同结构等价视图数量不均衡。
- 是否需要对采样分布进行校正。

不能简单把有限采样视图的平均 NLL 称为完整等价类边际似然。

## D3. Structure-Aligned Contrastive Learning

暂定：

**SACL：Structure-Aligned Contrastive Learning**

对同一结构的不同等价视图：

\[
z_i=f_\theta(s_i)
\]

通过结构对齐后的表示建立一致性约束：

\[
L_{\mathrm{contrast}}
=
L_{\mathrm{InfoNCE}}
\]

但必须研究：

1. Graph Representation 是否适合做全局对比？
2. Node Representation 是否需要映射对齐？
3. Edge Representation 是否需要周期位移编码？
4. 是否存在不同结构但相同组成的困难负样本？
5. 是否会造成不同晶体表示坍缩？
6. 是否需要结构级和节点级两种对比目标？

不能直接使用句子级 CLS 对比损失后宣称完成周期图结构对齐。

## D4. Canonical Serialization Training

暂定：

**CST：Canonical Serialization Training**

先将周期图转换为规范序列，再训练自回归模型。

需要研究：

- 是否能够可靠规范化。
- 规范序列是否过度依赖某种节点编号规则。
- 规范化是否改变 Token 频率。
- 是否降低序列多样性。
- 是否导致模型只会生成一种序列顺序。
- 是否能保持原始 MatterGPT 的生成覆盖。

必须比较：

- 随机等价增强。
- 规范序列训练。
- 等价类边际似然。

不能默认规范化一定优于数据增强。

## D5. 四种方法对照

| 方法 | 核心机制 | 需要修改的部分 |
|---|---|---|
| REVA | 随机采样等价视图 | 数据与训练目标 |
| ECML | 等价类概率边际化 | 序列概率目标 |
| SACL | 结构级一致性 | 表示学习目标 |
| CST | 规范序列化 | 数据表示 |

最终最多保留两个候选进入 P104。

输出：

`reports/P103_equivalence_aware_algorithm_design.md`

---

# 七、P103-E：Rollout-Aware Training 方向研究

这是第二条独立研究路线。

本轮重点判断 Teacher Forcing 与自由生成之间的差异是否构成值得研究的独立问题。

## E1. 历史证据

恢复：

- P85—P101 的 Teacher-Forced 评价。
- P93 的端点预测。
- P100 的 Pointer 预测。
- P101 的自由生成结果。
- 每个模型的失败阶段。
- 错误序列长度。
- EOS。
- 原生图失败。
- CIF 失败。

分析：

局部预测准确率提高但自由生成没有提高的具体案例。

不能把 NIAM 的失败直接归因于 Exposure Bias。

## E2. Teacher-Forced 与 Rollout 差异

研究：

\[
L_{\mathrm{TF}}
=
-\sum_t\log p_\theta(x_t\mid x_{<t})
\]

与模型自身生成前缀下的条件预测：

\[
L_{\mathrm{rollout}}
=
-\sum_t
\log p_\theta(x_t\mid \hat x_{<t})
\]

其中：

\[
\hat x_{<t}
\]

必须来自模型实际生成的历史前缀。

历史数据没有保存对应 Logits 时：

不能直接计算上述第二个损失。

可以分析已有生成失败和前缀偏差，但必须标记为间接证据。

## E3. 错误传播

对 P101 已有生成轨迹：

分析：

1. 第一个偏离正确结构的位置。
2. 后续 Token 错误是否增加。
3. 是否出现错误节点引用。
4. 是否出现 EOS 失败。
5. 是否出现周期图结构错误。
6. 是否导致后续重构失败。

将失败分成：

- 单步随机错误。
- 早期错误传播。
- 节点身份偏差。
- 序列化顺序偏差。
- 结构闭合失败。
- 后端失败。

不能将后端失败算作 Exposure Bias。

## E4. 相关方法研究

核查：

- Scheduled Sampling。
- Professor Forcing。
- Sequence-Level Training。
- DAgger。
- On-Policy Distillation。
- Self-Training。
- Rollout-Based Training。
- Minimum Risk Training。
- Sequence-Level Reinforcement Learning。
- Differentiable Sequence Modeling。

重点判断哪些方法适合 SLICES。

不能直接复制语言模型中的 Scheduled Sampling。

因为 SLICES 具有：

- 动态节点引用。
- 周期图约束。
- C2 合法 Token 集合。
- EOS 闭合要求。

训练中使用模型自身前缀时，必须重新验证节点引用和图状态。

## E5. 候选算法

最多提出三个：

1. Prefix-Distribution Consistency。
2. Structure-Aware Scheduled Sampling。
3. On-Policy Structural Distillation。

每个方法必须给出：

- 数学定义。
- 数据需求。
- 训练成本。
- 与 MLE/K2 的区别。
- 与 C2 的关系。
- 预期收益。
- 潜在副作用。

输出：

`reports/P103_rollout_aware_analysis.md`

---

# 八、P103-F：等价表示与 Rollout 的组合可能性

两个方向可以组合，但不能预设组合有效。

必须先建立独立贡献：

| 方法 | 等价表示建模 | Rollout 建模 |
|---|---|---|
| MLE | 无 | 无 |
| REVA | 有 | 无 |
| Rollout-Aware | 无 | 有 |
| REVA + Rollout | 有 | 有 |

研究交互：

1. 等价视图增强是否降低不同序列化顺序造成的错误传播？
2. Rollout 训练是否使模型更能处理非规范前缀？
3. 两种机制是否提供重复信息？
4. 组合是否显著增加训练成本？
5. 组合是否影响生成多样性？
6. 组合是否改变属性条件响应？

如果两个单独方法都没有收益：

禁止直接训练组合模型。

如果两个方法单独有效：

才允许设计一个小规模组合 Pilot。

本轮只做数学分析和历史证据检查。

不训练组合模型。

输出：

`reports/P103_combination_feasibility.md`

---

# 九、P103-G：与 C2 和 K2 的独立性

这是论文创新点必须通过的门槛。

## G1. 与 C2 的区别

C2：

- 局部合法 Token。
- 动态节点引用。
- 闭合预算。
- EOS。
- 约束解码。

Equivalence-Aware：

- 多个有效序列对应同一个结构。
- 结构级语义一致。
- 序列化不变性。
- 结构等价概率建模。

Rollout-Aware：

- 训练与推理前缀分布差异。
- 模型自身错误传播。
- 自回归稳定性。

必须证明不是重复 C2 的合法集合约束。

## G2. 与 K2 的区别

K2：

多步辅助预测。

Equivalence-Aware：

结构等价类建模。

Rollout-Aware：

模型自身生成前缀下的训练一致性。

不能把这些方法简单混成一个总损失。

## G3. 与 PRA 的区别

PRA：

历史节点引用。

新方向：

结构等价表示和自回归稳定性。

不得重新引入 NIAM 或其他已停止 Pointer 模块。

输出：

`reports/P103_c2_k2_pra_independence.md`

---

# 十、P103-H：文献研究

本轮至少核查40篇高相关论文。

覆盖：

### H1. 等价图表示

- Graph Isomorphism。
- Graph Canonicalization。
- Permutation Invariance。
- Graph Equivariant Networks。
- Set Transformers。
- Graph Transformers。

### H2. 等价类生成

- Group-Invariant Generative Models。
- Symmetry-Aware Generation。
- Canonical Graph Generation。
- Molecular Graph Generation。
- Structure-Equivariant Learning。

### H3. 对比与一致性学习

- SimCLR。
- MoCo。
- BYOL。
- Barlow Twins。
- VICReg。
- GraphCL。
- Graph Contrastive Learning。
- Equivariant Contrastive Learning。

### H4. 序列生成

- Scheduled Sampling。
- Professor Forcing。
- DAgger。
- Sequence-Level Training。
- Minimum Risk Training。
- On-Policy Distillation。

### H5. 材料生成

- MatterGPT。
- MatterGen。
- CrystalFormer。
- CDVAE。
- DiffCSP。
- FlowMM。
- CrystalLLM。
- SLICES。
- 其他周期晶体生成工作。

### H6. 文献要求

每篇记录：

- 完整标题。
- 作者。
- 年份。
- 会议/期刊。
- DOI/arXiv。
- 官方代码。
- 核心算法。
- 数学机制。
- 与 P103 的相同点。
- 与 P103 的不同点。
- 可借鉴的部分。
- 可能存在的重复创新。

至少40篇。

已发表和 Preprint 分开。

作者代码无法确认时明确标记。

不允许虚构论文或实验结果。

优先阅读原始论文方法和实验章节。

输出：

`reports/P103_literature_review.md`

`reports/P103_literature_catalog.csv`

---

# 十一、P103-I：CPU 实证分析

本轮 GPU 预算：

**0 GPU·h。**

允许：

- 历史数据恢复。
- 周期图规范化。
- 图同构。
- SLICES Parser。
- 结构身份匹配。
- CPU NLL 汇总。
- 历史 Logits 分析。
- 历史 Hidden State 分析。
- 数据划分审计。
- 文献研究。
- 复杂度分析。

不允许：

- GPU 训练。
- GPU Forward。
- 新模型生成。
- 新 ALIGNN/P0 推理。
- 新 CIF 批量重构。
- DFT。
- 修改历史 Checkpoint。
- 修改 C2。
- 修改 K2。
- 修改 PRA。
- 修改 D20000。

如果历史 Logits 或 Hidden States 缺失：

标记 NOT AVAILABLE。

不得通过新 GPU Forward 补齐。

如果需要创建新的等价视图：

仅允许 CPU 生成少量经过严格验证的诊断样本。

这些样本不得进入训练或正式测试。

必须保存转换前后的周期图证书和 SHA256。

---

# 十二、P103-J：候选算法准入

最多保留两个方向进入 P104。

## 候选一：Equivalence-Aware Training

必须满足：

1. 等价关系定义明确。
2. 视图变换保持周期图结构。
3. 结构身份匹配可靠。
4. 历史数据存在足够有效视图。
5. 原始模型确实表现出等价表示敏感性。
6. 与 C2 不重复。
7. 有明确的自由生成收益假设。
8. 不会造成数据泄漏。

## 候选二：Rollout-Aware Training

必须满足：

1. 历史生成结果存在可定位的错误传播证据。
2. 不能仅用 NIAM 失败推断 Exposure Bias。
3. 有可靠的模型自身前缀训练数据构造方法。
4. 保持 C2 约束。
5. 不会将非法前缀作为错误监督。
6. 与 K2 有独立贡献。
7. 计算成本合理。
8. 有自由生成收益的可证伪假设。

## 候选三：组合算法

只有两个单独方向均通过准入，才允许研究组合。

不能直接将两个损失叠加。

## 决策评分

| 维度 | 权重 |
|---|---:|
| 算法创新性 | 25% |
| 历史证据 | 20% |
| 预期自由生成收益 | 20% |
| 监督数据可靠性 | 15% |
| 与 C2 的互补性 | 10% |
| 计算成本 | 10% |

评分仅用于辅助排序，不允许用综合分掩盖某个关键准入条件失败。

如果所有候选都不合格：

P103 正式 STOP。

不启动 P104。

---

# 十三、P103-K：最终必须提供的结果表

## 表一：等价视图数据

| 数据来源 | 原始结构数 | 可用等价视图数 | 严格周期图等价 | 三维结构等价 | 不确定 |
|---|---:|---:|---:|---:|---:|
| 历史随机视图 | | | | | |
| D20000 | | | | | |
| P93 | | | | | |
| 其他 | | | | | |

## 表二：等价表示敏感性

| 模型 | 结构数 | 每结构视图数 | NLL均值 | 每结构NLL方差 | 表示一致性 |
|---|---:|---:|---:|---:|---:|
| MLE | | | | | |
| K2 | | | | | |
| PRA-MLE | | | | | |
| PRA-K2 | | | | | |

## 表三：等价变换有效性

| 变换 | Parser通过 | 周期图等价 | 三维结构匹配 | 可用于训练 |
|---|---:|---:|---:|---|
| 节点重编号 | | | | |
| 节点声明顺序 | | | | |
| 边顺序 | | | | |
| 周期代表元 | | | | |
| 其他 | | | | |

## 表四：Rollout 错误分析

| 失败类型 | 请求数 | 首次错误位置 | 后续错误传播 | 最终结果 |
|---|---:|---:|---|---|
| 局部预测错误 | | | | |
| 节点引用错误 | | | | |
| 序列化敏感 | | | | |
| EOS失败 | | | | |
| 图结构失败 | | | | |
| 后端失败 | | | | |

## 表五：候选算法

| 候选 | 数据支持 | 算法创新性 | 独立于C2 | 预期生成收益 | 计算成本 | 决策 |
|---|---|---|---|---|---|---|
| REVA | | | | | | |
| ECML | | | | | | |
| SACL | | | | | | |
| CST | | | | | | |
| Rollout-Aware | | | | | | |
| 组合方案 | | | | | | |

---

# 十四、最终必须回答的20个问题

1. SLICES 中有哪些真正有效的等价序列变换？
2. 哪些变换只保持周期图等价，哪些还能保持三维晶体等价？
3. 历史1,734条可用等价视图的真实质量如何？
4. 是否存在等价视图数据泄漏？
5. 原始 MatterGPT 对等价序列化顺序是否敏感？
6. 不同等价视图的 NLL 是否存在明显差异？
7. 不同等价视图的结构表示是否保持一致？
8. REVA 是否值得重新开展训练验证？
9. ECML 是否具有可靠的有限等价类近似？
10. SACL 是否能够进行真正的节点和边结构对齐？
11. Canonical Serialization 是否会损失生成多样性？
12. 等价表示建模是否独立于 C2？
13. P101 是否存在真正的 Rollout Error Propagation？
14. 哪些错误属于 Exposure Bias，哪些只是正常采样波动？
15. Rollout-Aware Training 是否具有可靠监督？
16. Scheduled Sampling 是否适合 SLICES 的结构约束？
17. 等价表示和 Rollout-Aware 是否具有互补性？
18. 哪个候选最有希望形成第二创新点？
19. 是否存在值得进入 P104 的算法？
20. 如果没有候选通过准入，是否应该停止当前方向并重新选择研究问题？

---

# 十五、研究纪律

- 不修改 P102 的 STOP 裁决。
- 不重新启动 NIAM。
- 不重新启动 RCRQ。
- 不重新启动 ICRA。
- 不重新启动几何可识别性 Transformer。
- 不修改 C2。
- 不修改 K2。
- 不修改 PRA。
- 不修改历史 Checkpoint。
- 不修改 Tokenizer。
- 不修改 D20000。
- 不修改属性目标。
- 不修改共同参考库。
- 不将同组成当作结构等价。
- 不将周期图等价直接当作三维几何等价。
- 不允许破坏周期位移的随机变换。
- 不允许未来节点进入前缀。
- 不将 Token Shuffle 当作合法结构增强。
- 不将有限视图边际似然称为完整等价类概率。
- 不将请求级统计当作训练 Seed 级统计。
- 不将 Teacher-Forced 改善当作自由生成改善。
- 不将后端失败当作模型 Exposure Bias。
- 不将代理属性预测称为真实 DFT。
- 不虚构历史 Logits。
- 不启动 GPU。
- 不启动 DFT。
- 不重新训练。
- 保留全部阴性结果。
- 所有等价关系必须能够通过 Parser、周期图证书或结构匹配验证。

---

# 十六、交付目录

新建：

`experiments/P103_equivalence_rollout_transformer/`

目录建议：

```text
P103_equivalence_rollout_transformer/
├── manifests/
│   ├── P103_equivalent_view_manifest.csv
│   ├── P103_structure_identity_manifest.csv
│   └── P103_data_split_manifest.csv
├── src/
│   ├── equivalence_validator.py
│   ├── periodic_graph_canonicalizer.py
│   ├── equivalent_view_audit.py
│   ├── serialization_sensitivity.py
│   └── rollout_error_analysis.py
├── reports/
│   ├── P103_equivalence_definition.md
│   ├── P103_equivalence_transformation_catalog.md
│   ├── P103_equivalent_dataset_audit.md
│   ├── P103_equivalence_sensitivity.md
│   ├── P103_equivalence_aware_algorithm_design.md
│   ├── P103_rollout_aware_analysis.md
│   ├── P103_combination_feasibility.md
│   ├── P103_c2_k2_pra_independence.md
│   ├── P103_literature_review.md
│   ├── P103_supervision_and_leakage_audit.md
│   ├── P103_next_algorithm_recommendation.md
│   └── P103_final_decision.md
├── data/
├── logs/
├── figures/
└── SHA256SUMS
```

所有历史文件只读。

所有新文件保存 SHA256。

---

# 十七、开始执行

现在正式启动 P103。

本轮严格 CPU。

GPU预算：

**0 GPU·h。**

### 第一阶段：恢复历史等价视图数据

1. 找到1,734条可用历史等价视图。
2. 恢复原始结构和变换记录。
3. 核验周期图等价。
4. 核验三维结构等价。
5. 检查数据泄漏。
6. 建立等价视图 Manifest。

### 第二阶段：等价表示敏感性

1. 恢复 MLE/K2/PRA 的历史 NLL。
2. 比较同结构不同序列的 NLL。
3. 比较不同视图的序列长度。
4. 对齐结构事件。
5. 分析表示一致性。
6. 量化序列化敏感性。

### 第三阶段：Rollout 误差归因

1. 恢复 P93/P101 自由生成轨迹。
2. 定位首次偏离位置。
3. 统计错误传播。
4. 区分 Exposure Bias 与结构约束失败。
5. 检查是否存在真正可利用的训练信号。

### 第四阶段：算法和文献探索

1. 研究 REVA。
2. 研究 ECML。
3. 研究 SACL。
4. 研究 Canonical Serialization。
5. 研究 Rollout-Aware Training。
6. 研究两类方法的组合。
7. 完成至少40篇文献核查。

### 第五阶段：研究决策

1. 判断等价表示敏感性是否真实存在。
2. 判断是否存在独立于 C2 的算法空间。
3. 判断历史等价视图是否足以支撑监督。
4. 判断 Rollout-Aware 是否有明确错误传播证据。
5. 选择最多两个方向进入 P104。
6. 给出最终裁决。

如果历史等价视图不满足严格周期图等价：

立即剔除，不进入训练候选。

如果不同视图的 NLL 差异仅来自序列长度或 Token 频率：

不能直接认定模型存在严重表示缺陷。

如果自由生成错误主要来自 C2 或后端：

不能将其归因于 Exposure Bias。

如果两个方向均没有足够证据：

STOP，不启动 P104。

**本轮最终目标：找到一种能够让 Transformer 学习周期晶体结构本身，而不是过度依赖某一种 SLICES 序列化方式的训练机制；或者找到能够缩小 Teacher Forcing 与自由生成差距的独立训练算法。只有其中一个方向获得明确证据，才值得进入下一轮训练。**