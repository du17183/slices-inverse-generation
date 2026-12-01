# P90：Transformer 全组件架构创新搜索与组合研究
# Beyond-MTP Transformer Architecture Search and Compositional Optimization

## 一、研究目标

项目：

`@PROJECT_ROOT@`

毕业论文：

《基于深度学习的材料逆向生成》

研究目标：

寻找第二个具有实际生成收益、计算机算法深度和可复现性的 Transformer 创新点。

### 当前第一创新点

C2：

Dynamic Endpoint Reference and Closure-Budget Constrained Decoding。

### 当前第二创新点

尚未确定。

### 当前训练基线

- D20000 MLE。
- Standard K2 Parallel MTP。
- Frozen MatterGPT。
- Frozen MatterGPT + C2 + Temperature 1.08。

### P88 最新结果

| 方法 | ALIGNN联合产出 | P0联合产出 |
|---|---:|---:|
| MLE | 52.00% | 31.00% |
| K2 | 57.33% | 34.00% |
| AdaMTP | 55.33% | 33.67% |
| Random-Matched | 51.67% | 32.67% |
| Type-Matched Random | 52.00% | 28.33% |
| FixedCoverage | 59.67% | 34.00% |
| Structure-Aware | 55.00% | 34.00% |

FixedCoverage 是唯一通过 P88 机制筛选门槛的候选，值得进入 P89 三 Seed 独立复验。

P88 的最终结论保持不变：

第二创新点尚未确定。

### 本轮核心要求

**不再把 Transformer 创新搜索限制在 MTP。**

MTP、AdaMTP、FixedCoverage 和 Reverse Curriculum 作为独立训练目标研究路线保留。

本轮主要探索 Transformer Backbone、Attention、FFN、Normalization、Residual、Position Encoding、Dynamic Depth、Embedding 和输出层。

重点解决：

1. 现有 MatterGPT Transformer 哪些组件仍然采用基础设计？
2. 哪些成熟 Transformer 架构改进在语言模型上已经获得收益？
3. 哪些方法适合迁移到 MatterGPT？
4. 哪些方法可以在不破坏原始预训练能力的情况下实现？
5. 哪些方法能够提高 SLICES 自由生成性能？
6. 哪些方法能够提高属性条件生成性能？
7. 哪些方法能够与 C2 形成互补？
8. 哪些不同组件之间存在正向协同？
9. 哪些组合能够形成具有独立算法贡献的改进 Transformer？

本轮不预先认定任何架构有效。

必须通过实际训练、自由生成和公平对照确定收益。

---

# 二、历史实验去重与环境恢复

首先恢复 P14—P88 的核心实验索引。

重点读取：

`experiments/P85_transformer_architecture_benchmark/`

`experiments/P86_large_scale_transformer_innovation_search/`

`experiments/P87_positive_transformer_candidate_replication/`

`experiments/P88_adamtp_structure_aware_mechanism/`

同时读取 MatterGPT 原始模型源码和 P82/P83 的训练配置。

### 2.1 已经测试过的架构

| 方法 | 历史阶段 | 当前决定 |
|---|---|---|
| ResFormer | P85 | STOP |
| Canon-B | P85 | STOP |
| DenseFormer | P85 | STOP |
| Gated Attention | P85 | STOP |
| Depth-Attention | P86 | 已测试 |
| M3Former | P86 | 已测试 |
| DeepCrossAttention | P86 | 已测试 |
| mHC | P86 | 已测试 |
| HiRes | P86 | 已测试 |
| Virtual Width Networks | P86 | 已测试 |
| Attention Residuals | P86 | 已测试 |
| SATFormer | P86/P87 | STOP |
| Differential Transformer | P86 | 已测试 |
| MBF | P86 | 已测试 |
| Dynamic Tanh | P86 | 已测试 |
| xIELU | P86 | 已测试 |
| Engram | P86 | 已测试 |
| AdaMTP | P86/P87/P88 | CONDITIONAL GO |
| MuToR | P86 | 历史已测试，检查是否存在完整正式结果 |
| Future Summary Prediction | P86 | 历史已测试 |
| MTP Curriculum | P86/P87 | 已测试 |
| FixedCoverage | P88 | 等待 P89 独立复验 |

不重新训练上述相同配置。

特别注意：

P86 的候选列表不代表每个方法都一定获得了有效训练结果。

必须分别读取其：

- 实际源码。
- 训练记录。
- Checkpoint。
- 正式请求。
- 最终裁决。

对于只完成工程测试、没有完整训练的候选，可以在确认机制差异后继续，但不能把历史工程测试称为训练实验。

### 2.2 本轮独立研究范围

主要研究以下方向：

1. Attention。
2. FFN。
3. MoE。
4. Normalization。
5. Residual 与网络信息传播。
6. Position Encoding。
7. Dynamic Depth。
8. Embedding 与输出层。
9. Attention 与 FFN 组合。
10. 不同组件之间的协同优化。

MTP 不作为本轮主要研究方向。

P89 FixedCoverage 作为独立实验路线保留，不得将 P90 的结果与 P89 的训练结果混合。

---

# 三、P90-A：MatterGPT 原始 Transformer 架构审计

在搜索论文和修改模型之前，先读取 MatterGPT 的真实架构。

不能假设它使用标准 GPT-2 配置。

必须直接检查实际源码、配置和 Checkpoint。

### A1. Attention

记录：

- Attention 类型。
- Query/Key/Value 投影方式。
- Head 数量。
- Head Dimension。
- QKV 是否共享偏置。
- Attention Score 计算。
- Softmax。
- Attention Dropout。
- Output Projection。
- 是否存在 Head Mixing。
- 是否使用 QK-Norm。
- 是否使用 GQA/MQA。
- 是否使用 RoPE。

### A2. FFN

记录：

- FFN 隐藏维度。
- Expansion Ratio。
- 激活函数。
- 是否使用 SwiGLU。
- 是否使用 GEGLU。
- 是否存在门控结构。
- FFN 参数量。
- FFN 计算量。
- FFN 在总参数中的比例。

### A3. Normalization

记录：

- LayerNorm 或 RMSNorm。
- Pre-LN 或 Post-LN。
- Epsilon。
- 是否存在额外 Q/K 归一化。
- Residual Scale。
- 各层激活尺度。

### A4. Residual

记录：

- 残差连接方式。
- 残差缩放。
- 是否使用 LayerScale。
- 是否使用 ReZero。
- 是否存在跨层特征融合。
- 不同层的梯度和激活尺度。

### A5. Position Encoding

记录：

- Learned Absolute Position Embedding。
- Sinusoidal。
- RoPE。
- ALiBi。
- Relative Position Bias。
- 最大训练序列长度。
- 位置编码与预训练权重之间的关系。

### A6. Dynamic Depth

记录：

- Transformer 层数。
- 每个 Token 的实际计算层数。
- 是否存在 Layer Drop。
- 是否存在 Early Exit。
- 是否存在动态路由。
- KV Cache 实现。

### A7. Embedding 与 Output Head

记录：

- Vocabulary Size。
- Embedding Dimension。
- Token Embedding。
- Position Embedding。
- Input/Output Weight Tying。
- Output Head。
- Softmax。
- 各模块参数占比。

### A8. 架构审计交付

生成：

`reports/P90_original_mattergpt_architecture_audit.md`

以及：

`reports/P90_parameter_and_compute_breakdown.csv`

报告必须明确：

哪些组件已经采用现代架构，哪些仍然是传统实现。

如果 MatterGPT 已经使用 SwiGLU，就不能把 SwiGLU 作为一个新的架构改进候选。

如果已经使用 RoPE，也不能直接将 RoPE 重新作为创新。

---

# 四、P90-B：建立至少40篇 Transformer 论文候选库

检索2020—2026年的论文。

重点关注已经公开完整算法和实验结果的工作。

优先级：

1. 正式发表论文。
2. 有官方 GitHub。
3. 有明确数学公式。
4. 有可复现训练配置。
5. 有预训练权重迁移或微调实验。
6. 能够在当前 MatterGPT 上实现。

每篇论文必须记录：

| 字段 | 内容 |
|---|---|
| Title | 完整论文名称 |
| Authors | 作者 |
| Year | 年份 |
| Venue | 发表会议或期刊 |
| DOI/arXiv | 论文标识 |
| GitHub | 官方代码 |
| Architecture | 修改的 Transformer 组件 |
| Formula | 核心数学机制 |
| Baseline | 原始对照 |
| Improvement | 原论文实际收益 |
| Compute | 参数和计算成本 |
| Transfer | 是否支持预训练迁移 |
| Limitation | 原方法限制 |
| MatterGPT Fit | 对 SLICES 的适配空间 |
| History | 是否与 P14—P88 重复 |

不允许仅凭标题和摘要判断。

必须核查论文正文和官方代码。

对于2026年尚未正式发表的工作，标记为 Preprint。

不得将预印本宣传为正式会议成果。

不得虚构论文、GitHub 或实验数字。

---

# 五、P90-C：Attention 架构搜索

这是本轮第一个重点方向。

重点研究 Q/K/V 结构、Attention Head 交互和注意力分布。

## C1. QK-Norm

代表论文：

Query-Key Normalization for Transformers。

研究机制：

对 Query 和 Key 进行归一化，再计算 Attention。

\[
Q'=\frac{Q}{\|Q\|}
\]

\[
K'=\frac{K}{\|K\|}
\]

\[
A=\operatorname{Softmax}(\tau Q'K'^\top)
\]

研究问题：

- QK-Norm 是否改善注意力数值稳定性？
- 是否减少注意力过度集中？
- 是否改善长距离端点引用？
- 是否改善 C2 合法集合内的 Token 分布？

必须研究可学习 Temperature。

不要直接将标准点积 Attention 换成余弦相似度后称为完整 QK-Norm。

## C2. Talking-Heads Attention

代表论文：

Talking-Heads Attention。

研究机制：

允许 Attention Heads 在 Softmax 之前和之后进行线性混合。

\[
A' = W_{\mathrm{pre}}A
\]

\[
O=W_{\mathrm{post}}A'V
\]

实际公式以原论文为准。

研究：

- Head 之间的信息交换。
- 不同结构 Token 的 Head 分工。
- Attention Head 冗余。
- 结构引用预测能力。

这是一个值得优先实现的 Attention 架构候选。

## C3. Contextual Position Encoding（CoPE）

研究机制：

根据上下文内容计算相对位置，而不是完全依赖固定 Token 距离。

重点研究：

- 节点引用距离。
- 结构事件距离。
- 语义相对位置。
- 长距离依赖。

SLICES 的节点引用不一定只取决于相邻 Token 距离，因此 CoPE 具有潜在适配空间。

如果 CoPE 的完整原始实现无法迁移：

先保留原始位置路径，再添加零初始化的 CoPE 分支。

不能把自定义相对位置算法冒充原论文复现。

## C4. FIRE

代表方向：

Functional Interpolation for Relative Positional Encodings。

研究：

- 连续相对位置。
- 位置偏置函数。
- 不同序列长度下的插值能力。

重点判断：

在最大约415 Token 的 SLICES 序列上，FIRE 是否比原始位置编码更适合端点长距离引用。

## C5. Sigmoid Attention

研究不使用传统 Softmax 归一化的 Attention 变体。

重点核查：

- Sigmoid Attention。
- Attention Temperature。
- Attention Normalization。
- 输出尺度控制。

必须严格区分论文原始实现与普通 Sigmoid 替换。

## C6. 其他 Attention 候选

补充：

- QK-Norm 的不同实现。
- Talking-Heads。
- Multi-Query Attention。
- Grouped-Query Attention。
- Multi-Head Latent Attention。
- Relative Attention Bias。
- Content-Based Attention。

GQA、MQA 和 MLA 更偏向推理资源优化。

如果 MatterGPT 当前序列较短，必须先通过 Benchmark 证明有实际效率收益。

不允许仅因为它们是热门技术就优先投入大量训练。

### Attention 研究交付

记录：

- Attention Entropy。
- Head Diversity。
- Head Correlation。
- Q/K 范数。
- Attention Temperature。
- 合法 Token 概率质量。
- C0/C2 生成差异。
- KV Cache。
- 推理延迟。

---

# 六、P90-D：FFN 与 MoE 架构搜索

这是本轮最重要的非 MTP 架构方向之一。

普通 Transformer 对所有 Token 使用同一套 FFN 参数。

MoE 则根据 Token 表征选择不同专家。

## D1. Switch Transformer

研究：

- Top-1 Router。
- 专家分配。
- Load Balancing Loss。
- Capacity Factor。
- Expert Utilization。

## D2. DeepSeekMoE

研究：

- Fine-Grained Experts。
- Shared Experts。
- Routed Experts。
- 专家组合。

## D3. Expert Choice Routing

研究：

- 由专家选择 Token。
- 专家容量分配。
- Token 竞争专家。
- 负载均衡。

## D4. Soft MoE

研究：

- Soft Routing。
- Token Slots。
- Expert Mixing。
- 连续专家分配。

## D5. 普通 GLU FFN

先检查 MatterGPT 当前 FFN。

如果当前使用 GELU，可以考虑：

- SwiGLU。
- GEGLU。
- ReGLU。

如果已经使用 SwiGLU，不重复测试相同配置。

## D6. Structure-Aware MoE

这是本轮的潜在算法创新方向。

普通 MoE：

\[
y_t=\sum_{i\in TopK(r_t)}g_i(t)E_i(x_t)
\]

可以研究不同结构 Token 是否会形成不同专家分工：

- NODE_DECLARATION。
- EDGE_U_ENDPOINT。
- EDGE_V_ENDPOINT。
- PERIODIC_LABEL。
- EOS。
- ATTRIBUTE_CONDITION。

注意：

不能在一开始就强制每种 Token 使用固定专家。

首先验证普通 MoE 是否自然形成稳定专家分工。

之后再研究结构状态感知的路由机制。

结构角色只能作为受控实验中的额外路由信号，不能读取未来 Token。

### D7. MoE 公平对照

MoE 必须与 Dense FFN 进行公平比较。

分别报告：

1. 相同激活参数量。
2. 相同总参数量。
3. 相同训练 FLOPs。
4. 相同训练时间。

必须报告：

- Expert Utilization。
- Router Entropy。
- Expert Load。
- Token Drop Rate。
- Load Balancing Loss。
- Router Collapse。
- 参数量。
- 激活参数量。
- 计算量。
- 显存。
- 推理延迟。

不能只比较 MoE 的总参数量和 Dense 模型参数量。

必须考虑激活专家数量。

### D8. 小数据风险

当前 D20000 有约20,000条真实监督结构。

MoE 可能出现：

- 专家利用率不均衡。
- Router Collapse。
- 专家过拟合。
- 专家之间缺少差异。
- 专家路由只记忆 Token 类型。

因此第一轮建议：

- 4个专家。
- Top-1 或 Top-2。
- 小型 Shared Expert。
- 低容量 Router。
- 严格记录负载。

如果4专家 MoE 无法形成有效分工，不要直接扩大到64个专家。

---

# 七、P90-E：Normalization 与 Residual 搜索

本轮研究网络内部信号传播。

## E1. NormFormer

研究：

- Attention Head Scaling。
- Additional LayerNorm。
- FFN 输入归一化。
- Pre/Post-LN 组合。

## E2. DeepNorm

研究：

- 残差缩放。
- 深层 Transformer 训练稳定性。
- 初始化方式。
- 梯度传播。

注意：如果当前模型层数较浅，DeepNorm 可能没有明显收益。

## E3. ReZero

研究：

\[
x_{l+1}=x_l+\alpha_lF(x_l)
\]

初始：

\[
\alpha_l=0
\]

研究：

- 梯度传播。
- 预训练迁移。
- 收敛速度。
- 后期生成质量。

## E4. LayerScale

研究：

\[
x_{l+1}=x_l+\gamma_lF(x_l)
\]

研究不同初始化尺度对训练稳定性和生成质量的影响。

## E5. Sandwich-LN

研究 Attention 与 FFN 内部的归一化位置。

必须区分：

- Pre-LN。
- Post-LN。
- Sandwich-LN。
- NormFormer。

不能把所有 Norm 方法合并成一个实验。

## E6. QK-Norm

与 Attention 实验 C1 共用同一个实现。

不得重复训练。

---

# 八、P90-F：Position Encoding 搜索

本轮重点研究相对位置与内容相关位置。

候选：

1. RoPE。
2. ALiBi。
3. T5 Relative Position Bias。
4. FIRE。
5. CoPE。
6. NoPE。
7. Learned Absolute Position Embedding。

首先读取 MatterGPT 当前实际位置编码。

如果当前已经使用 RoPE，不再重复原始 RoPE。

重点关注 SLICES 的长距离引用：

- 节点声明与端点引用的距离。
- 端点与周期标签的相对位置。
- 序列长度。
- 节点数量。
- 结构复杂度。

建立按引用距离分组的测试集：

- 近距离引用。
- 中距离引用。
- 长距离引用。

研究不同位置编码是否改善长距离节点引用预测。

### F1. 权重迁移

位置编码通常不能保证与原模型完全函数等价。

对于不能函数保持的改造：

1. 保留原始位置编码作为参考路径。
2. 新增位置编码分支。
3. 使用零初始化或其他稳定初始化。
4. 记录初始 Logits 差异。
5. 单独记录适配成本。

如果需要从头训练才能获得有效收益：

将其归入独立训练组。

不能与预训练微调结果混在一起。

---

# 九、P90-G：Dynamic Depth 与动态计算搜索

这是另一个值得重点探索的方向。

核心问题：

**Transformer 是否需要对每个 Token 使用相同数量的计算层？**

## G1. Mixture-of-Depths（MoD）

研究：

- Token Routing。
- Top-k Token 选择。
- 动态计算预算。
- Token 跳层。
- 路由容量。

重点观察不同结构 Token 是否需要不同计算量。

## G2. Universal Transformer

研究：

- 循环共享 Transformer Block。
- 参数共享。
- 多次迭代计算。
- 表示逐步精炼。

注意与普通多层 Transformer 的计算预算匹配。

## G3. Adaptive Computation Time

研究：

- Token 自适应计算步数。
- Halting Probability。
- 计算预算。
- 动态停止。

## G4. LayerSkip

研究：

- 中间层 Early Exit。
- Self-Speculative Decoding。
- 中间层语言建模能力。
- 推理加速。

如果只提高推理速度而不改变生成质量，可以作为效率贡献。

但不能将其包装成生成质量提升。

## G5. Block-Recurrent Transformer

研究：

- 循环状态。
- 局部记忆。
- 序列信息传播。
- 参数共享。

必须考虑 SLICES 序列较短的现实。

不能预设循环架构一定优于普通 Transformer。

### G6. 主要评价

- 平均实际计算层数。
- Token-wise Depth。
- 推理延迟。
- 总 FLOPs。
- C0/C2 生成质量。
- 结构事件预测准确率。
- 不同 Token 的计算分配。
- 早退后的生成分布。

---

# 十、P90-H：Embedding 与输出层搜索

这一类不作为最高优先级，但必须检查。

候选：

- Adaptive Input Representations。
- Factorized Embedding。
- Tied Embeddings。
- Untied Embeddings。
- Adaptive Softmax。
- Hierarchical Softmax。
- Output Projection Factorization。

研究问题：

- Vocabulary 是否存在高频和低频 Token 分布差异？
- 端点引用 Token 是否具有特殊的统计分布？
- Embedding 维度是否成为模型瓶颈？
- 输出层是否限制结构 Token 的概率表达？

如果 Vocabulary 很小，Adaptive Softmax 和 Hierarchical Softmax 可能没有实际价值。

必须先统计词表大小和 Token 频率。

不允许为了增加候选数量而对不适合当前模型的技术进行无意义训练。

---

# 十一、P90-I：跨组件组合研究

本轮先完成独立方法筛选。

只有出现正向收益的组件才能进入组合实验。

禁止一开始就将多个模块堆在一起。

### I1. 第一阶段单组件

例如：

- QK-Norm。
- Talking-Heads。
- MoE。
- NormFormer。
- CoPE。
- MoD。
- Universal Transformer。

分别单独训练。

### I2. 第二阶段组合

假设：

QK-Norm 和 MoE 都获得独立收益。

设计：

| 实验 | QK-Norm | MoE |
|---|---|---|
| A0 | OFF | OFF |
| A1 | ON | OFF |
| A2 | OFF | ON |
| A3 | ON | ON |

计算交互效应：

\[
I_{AB}=Y_{AB}-Y_A-Y_B+Y_0
\]

其中：

- \(I_{AB}>0\)：正向协同迹象。
- \(I_{AB}<0\)：负向干扰。
- \(I_{AB}\approx0\)：独立收益相加或没有明显交互。

### I3. 其他建议组合

只有单组件通过后再考虑：

- QK-Norm + MoE。
- Talking-Heads + MoE。
- CoPE + MoE。
- MoE + Dynamic Depth。
- NormFormer + Dynamic Depth。
- QK-Norm + FixedCoverage。
- MoE + FixedCoverage。
- AdaMTP + Attention 改进。

其中 FixedCoverage 和 AdaMTP 属于训练目标路线。

本轮只允许将其作为历史候选组合，不自动启动。

### I4. 组合研究纪律

每个组合必须：

1. 证明两个单独模块有效。
2. 使用相同数据。
3. 使用相同训练预算。
4. 使用完整2×2对照。
5. 报告交互效应。
6. 检查额外参数和计算。
7. 进行独立请求验证。

不能因为组合模型分数最高就宣称协同。

---

# 十二、P90-J：论文与源码候选数量

本轮要求：

**至少40篇经过核实的 Transformer 论文。**

至少覆盖：

| 技术家族 | 论文数量目标 |
|---|---:|
| Attention | 8 |
| FFN/MoE | 8 |
| Normalization/Residual | 6 |
| Position Encoding | 6 |
| Dynamic Depth | 6 |
| Embedding/Output | 3 |
| 其他结构创新 | 3 |

候选论文数量是研究文献覆盖要求，不等于每篇论文都需要训练。

从中选择至少20种具体算法配置进行技术可行性评估。

本轮至少完成15种方法的实际 Pilot，前提是论文、源码、历史去重和工程检查通过。

如果某个方法：

- 没有官方实现。
- 原始公式不明确。
- 与历史方法重复。
- 不适合当前模型规模。
- 无法可靠迁移预训练权重。

必须保留记录并说明原因。

不能静默跳过。

对于实际无法运行的方法：

标记 ENGINEERING BLOCKED。

不能将源码实现测试称为模型训练实验。

---

# 十三、P90-K：统一实验设计

## K1. 训练数据

使用：

P81/P82 封存的 D20000。

统一：

- 数据 Manifest。
- 数据划分。
- Tokenizer。
- 属性条件。
- 最大415 Token。
- Batch Size。
- 预训练初始化。
- 训练优化器。

不重新下载数据。

不使用伪标签。

## K2. 基线

每个架构家族至少比较：

- Frozen MatterGPT。
- Frozen T1.08。
- D20000 MLE。
- D20000 K2。

主要架构对照使用普通 MLE，确保可以判断架构本身的独立贡献。

K2 作为强训练基线。

不把所有新架构强行与 MTP 组合。

## K3. Seed

第一轮使用一个新 Seed：

**9001。**

必须核查未在 P14—P89 使用。

所有方法使用相同基础数据顺序。

## K4. 训练步骤

每个候选：

- Step0。
- Step250。
- Step500。
- Step1000。
- Step1500。
- Step2000。

具体上限根据 Benchmark 冻结。

使用统一开发集选步。

允许 Step0 被选中。

不能使用正式测试请求选步。

## K5. 请求规模

第一轮每个可执行方法：

- 200条独立开发请求。
- 300条全新正式 C2 请求。

对有收益的候选，再开展第二轮独立复验。

如果资源不足，必须在正式测试 Manifest 冻结前统一缩小请求规模。

不能根据中途表现选择性缩小某个方法的请求数。

---

# 十四、P90-L：函数保持初始化与预训练迁移

不同架构不一定能够完全函数保持初始化。

必须分类处理。

### L1. 函数保持方法

优先：

- 零初始化残差分支。
- 单位门控。
- 恒等跨层混合。
- 保留原始 QKV 路径。
- 保留原始 Embedding。

验证：

\[
f_{\mathrm{new}}(x;\theta_0)
\approx
f_{\mathrm{base}}(x)
\]

### L2. 非函数保持方法

对于：

- RoPE 替换。
- ALiBi。
- MoE。
- Differential Attention。
- 多流残差。
- Dynamic Depth。

如果无法实现严格函数保持：

1. 采用原论文权重迁移方式。
2. 尝试保留原始主路径。
3. 记录初始 Logits 差异。
4. 单独报告初始化适配阶段。
5. 必要时开展小型从头训练对照。

不能强行将所有架构变成函数保持版本，导致算法失真。

不能把自定义适配版本冒充完整原论文复现。

### L3. 统一测试

- Checkpoint 加载。
- Forward。
- Backward。
- 梯度。
- 因果性。
- Padding。
- KV Cache。
- 完整415 Token。
- 增量推理。
- 保存恢复。
- C0/C2。
- 无未来 Token 泄漏。

---

# 十五、P90-M：实际生成评价

主要使用原始 C2。

不修改 C2。

保持：

- Temperature。
- Top-k。
- Top-p。
- 最大长度。
- EOS。
- CIF 重构。
- 合理性合同。
- StructureMatcher。
- 共同参考库。

主要属性目标：

\[
E_f=-1.00\pm0.35\ \mathrm{eV/atom}
\]

主评价器：

ALIGNN。

辅助评价器：

P0。

组成诊断：

Composition Ridge。

### M1. 主指标

\[
Y_{\mathrm{joint}}=
\frac{
N_{\mathrm{reasonable,unique,novel,proxyhit}}
}{
N_{\mathrm{requests}}
}
\]

全部失败进入分母。

### M2. 结构指标

- 合理率。
- 合理唯一率。
- 共同库外合理唯一率。
- 扩展库外唯一率。
- 训练集匹配率。
- E2/E3覆盖。
- 几何多样性。
- 重复率。

### M3. 属性指标

- ALIGNN 联合产出。
- P0 联合产出。
- 代理属性 MAE。
- 属性覆盖率。
- 目标窗口命中率。

### M4. 计算指标

- 总参数量。
- 新增参数。
- 激活参数。
- 训练 GPU·h。
- 实际 FLOPs。
- 主任务 Token。
- 峰值显存。
- 推理延迟。
- KV Cache。
- CPU 重构耗时。
- 每小时合理唯一结构产出。

不得将代理属性评价称为真实 DFT。

---

# 十六、P90-N：不同技术家族的专属指标

不能所有方法只使用同一组生成指标。

### Attention

记录：

- Attention Entropy。
- Head Diversity。
- Q/K 范数。
- Head Correlation。
- Attention Sink。
- 长距离引用准确率。
- C0/C2 概率分布差异。

### FFN/MoE

记录：

- Expert Utilization。
- Router Entropy。
- Expert Load。
- Token Drop Rate。
- Expert Specialization。
- 激活参数量。
- 路由开销。

### Normalization

记录：

- Layer Activation RMS。
- Gradient Norm。
- Residual Scale。
- 各层 Loss 贡献。
- 训练稳定性。
- 早停表现。

### Position Encoding

记录：

- 不同引用距离准确率。
- 不同序列长度表现。
- 节点声明与端点引用距离。
- 周期标签位置表现。
- 长序列生成合理率。

### Dynamic Depth

记录：

- 每个 Token 实际计算层数。
- 平均深度。
- 最深层利用率。
- Halting Probability。
- 总 FLOPs。
- 推理延迟。
- 生成质量。

### Embedding/Output

记录：

- Token Frequency。
- Embedding Norm。
- 输出分布。
- 低频 Token Accuracy。
- 端点 Token Accuracy。
- 词表覆盖。

---

# 十七、P90-O：第一轮候选准入标准

本轮采用单 Seed Pilot。

目标是筛选，不直接确认论文创新点。

### O1. 质量型架构

建议保留：

- 相对 MLE 联合产出至少提高3 pp。
- 配对请求级区间支持正向收益，或存在多个一致的正向指标。
- P0 没有明显反向结果。
- 共同库外合理唯一率下降不超过2 pp。
- 合理率没有明显退化。

### O2. 效率型架构

如果主要目标是减少计算：

允许：

- 联合产出不劣于预设2 pp界值。
- 推理或训练成本降低至少20%。
- 显存或 KV Cache 明显减少。
- 结构质量保持。

效率型贡献与质量型贡献分开裁决。

### O3. 不能只改善 NLL

NLL 下降但自由生成没有改善：

标记：

PREDICTION IMPROVEMENT ONLY。

不能作为质量型创新点。

### O4. 不要求所有预算同时获胜

根据算法目标分别报告：

- 相同主任务 Token。
- 相同更新步数。
- 相同训练时间。
- 相同参数量。
- 相同推理计算。

不能将一种预算的正向结果外推到所有预算。

### O5. 第一轮候选排序

最多保留5个候选进入第二轮。

优先考虑：

1. 实际生成收益。
2. 结构质量保持。
3. 与 C2 的互补性。
4. 与 K2 的竞争力。
5. 算法机制差异。
6. 计算成本。
7. 工程可复现性。

---

# 十八、P90-P：第二轮独立复验

第一轮完成后：

选出最多5个候选。

正式复验前必须形成阶段报告。

建议使用三个新的训练 Seed：

- 9011。
- 9012。
- 9013。

每个方法：

- D20000。
- 独立开发选步。
- 500条全新正式请求。
- 相同 C2。
- 相同 ALIGNN/P0。
- 相同参考库。

至少包含：

- MLE。
- K2。
- 最终候选。

Frozen 和 Frozen T1.08 作为参考。

三 Seed 统计：

- Seed 级均值。
- Seed 级标准差。
- Seed 级95%区间。
- 请求级 Bootstrap。
- 方向一致性。

不能将请求数视为训练 Seed 数。

如果第一轮没有候选通过：

不得自动启动第二轮。

---

# 十九、P90-Q：跨组件组合

只对第一轮或独立复验中有效的组件开展。

建议优先研究：

### 组合一：QK-Norm + MoE

Attention 数值稳定性 + FFN 专家路由。

### 组合二：Talking-Heads + MoE

Head 交互 + 专家条件计算。

### 组合三：CoPE + MoE

内容相关位置编码 + 专家路由。

### 组合四：MoE + Dynamic Depth

专家计算 + Token 动态计算路径。

### 组合五：NormFormer + Dynamic Depth

归一化稳定性 + 动态计算深度。

### 组合六：QK-Norm + FixedCoverage

Attention 架构 + 独立训练监督机制。

### 组合七：MoE + FixedCoverage

结构事件监督 + 专家路由。

以上均为候选组合，不是已经验证有效的方案。

每个组合必须先证明两个单独组件有价值。

然后进行完整2×2实验。

计算交互效应：

\[
I_{AB}=Y_{AB}-Y_A-Y_B+Y_0
\]

报告正向、负向或无明显交互。

不能只比较组合模型和 MLE。

---

# 二十、P90-R：资源与服务器

服务器：

`compute-2`

优先物理 GPU：

**0、6。**

共享模式。

允许和其他进程共享。

不得独占 GPU。

不得终止其他任务。

不得修改其他任务配置。

### 第一阶段 GPU 预算

**16 GPU·h。**

用于：

- 架构审计。
- 代表方法实现。
- 工程测试。
- 第一轮单 Seed Pilot。
- 开发集选步。
- 300条正式请求。
- 必要机制分析。

### 第二阶段 GPU 预算

最多额外申请：

**16 GPU·h。**

只用于：

- 最多5个候选三 Seed 复验。
- 有效组件的必要消融。
- 有充分依据的组合实验。

第二阶段必须等待第一阶段报告和独立决策。

不得自动超出预算。

### 资源使用

启动前：

```bash
hostname
nvidia-smi
nvidia-smi -L
nvidia-smi pmon -c 1
lscpu
free -h
df -h
```

CPU 并行：

- 论文和源码分析。
- Token 统计。
- CIF 重构。
- 结构匹配。
- Bootstrap。

GPU 并行：

- 模型训练。
- 推理。
- ALIGNN/P0 评价。

所有任务支持断点续传。

记录 GPU·h、实际计算时间、共享任务干扰和峰值显存。

如果资源不足：

先完成每个技术家族的代表方法，不得静默取消整个技术家族。

对无法完成的方法明确标记 NOT RUN 或 ENGINEERING BLOCKED。

---

# 二十一、P90-S：实验交付

新建：

`experiments/P90_beyond_mtp_transformer_component_search/`

P14—P89 全部历史文件只读。

核心报告：

1. `reports/P90_original_mattergpt_architecture_audit.md`
2. `reports/P90_literature_catalog.md`
3. `reports/P90_candidate_deduplication.md`
4. `reports/P90_attention_results.md`
5. `reports/P90_ffn_moe_results.md`
6. `reports/P90_normalization_results.md`
7. `reports/P90_position_encoding_results.md`
8. `reports/P90_dynamic_depth_results.md`
9. `reports/P90_embedding_output_results.md`
10. `reports/P90_generation_results.md`
11. `reports/P90_equal_budget_results.md`
12. `reports/P90_candidate_ranking.md`
13. `reports/P90_combination_recommendation.md`
14. `reports/P90_final_decision.md`
15. `reports/P90_experiment_summary.csv`

保存：

- 原始论文链接。
- 论文版本。
- 官方代码。
- Git Commit。
- 源码修改。
- 模型配置。
- Checkpoint。
- SHA256。
- 参数量。
- FLOPs。
- 训练日志。
- 开发 Manifest。
- 正式请求 Manifest。
- SLICES。
- CIF。
- ALIGNN/P0结果。
- 结构匹配结果。
- 统计分析。
- GPU/CPU账本。

每个候选有独立实验目录。

不得覆盖 P85/P86/P87/P88 的历史文件。

---

# 二十二、最终必须提供的结果

## 表一：40篇论文候选库

| 方向 | 论文 | 发表情况 | 官方代码 | 原论文收益 | MatterGPT适配性 |
|---|---|---|---|---|---|
| Attention | | | | | |
| FFN/MoE | | | | | |
| Norm | | | | | |
| Position | | | | | |
| Dynamic Depth | | | | | |
| Embedding | | | | | |

## 表二：第一轮实际 Pilot

| 方法 | 技术家族 | 选步 | NLL | 合理唯一率 | 库外唯一率 | ALIGNN联合产出 | P0联合产出 |
|---|---|---:|---:|---:|---:|---:|---:|
| MLE | Baseline | | | | | | |
| K2 | Baseline | | | | | | |
| QK-Norm | Attention | | | | | | |
| Talking-Heads | Attention | | | | | | |
| CoPE | Position/Attention | | | | | | |
| MoE | FFN | | | | | | |
| Expert Choice | FFN | | | | | | |
| Soft MoE | FFN | | | | | | |
| NormFormer | Norm | | | | | | |
| DeepNorm | Norm | | | | | | |
| ReZero/LayerScale | Residual | | | | | | |
| RoPE/ALiBi等 | Position | | | | | | |
| Mixture of Depths | Dynamic Depth | | | | | | |
| Universal Transformer | Dynamic Depth | | | | | | |
| Adaptive Computation Time | Dynamic Depth | | | | | | |
| 其他候选 | | | | | | | |

实际执行方法必须逐项列出，不能只保留表现好的方法。

## 表三：计算效率

| 方法 | 参数量 | 激活参数 | 训练GPU·h | FLOPs | 峰值显存 | 推理延迟 |
|---|---:|---:|---:|---:|---:|---:|
| MLE | | | | | | |
| K2 | | | | | | |
| 各候选 | | | | | | |

## 表四：组件组合

| 组合 | 单独A | 单独B | 组合AB | 交互效应 | 结论 |
|---|---:|---:|---:|---:|---|
| QK-Norm + MoE | | | | | |
| Talking-Heads + MoE | | | | | |
| MoE + Dynamic Depth | | | | | |
| NormFormer + Dynamic Depth | | | | | |

没有实际执行的组合标记 NOT RUN，不得填入预测结果。

## 表五：第二创新点最终候选

| 候选 | 独立收益 | Seed稳定性 | 机制深度 | 与C2互补性 | 组合价值 | 决定 |
|---|---|---|---|---|---|---|
| | | | | | | |

---

# 二十三、最终必须回答的问题

1. MatterGPT 原始 Transformer 使用了哪些现代架构？
2. 哪些组件仍然采用基础实现？
3. 哪些成熟论文最适合当前模型？
4. Attention 是否存在可改进空间？
5. FFN 是否存在可改进空间？
6. MoE 能否在D20000数据上形成有效专家分工？
7. Normalization 是否影响生成训练稳定性？
8. Position Encoding 是否影响节点远距离引用？
9. Dynamic Depth 是否能在不损害生成质量的情况下减少计算？
10. Embedding 和 Output Head 是否存在有效改进空间？
11. 哪些架构获得实际生成收益？
12. 哪些方法只改善NLL？
13. 哪些方法改善C0但损害C2？
14. 哪些方法提高合理唯一产出？
15. 哪些方法提高属性联合产出？
16. 哪些方法超过MLE？
17. 哪些方法超过K2？
18. 哪些方法与FixedCoverage存在互补性？
19. 哪些组件可以组合？
20. 哪些组合存在正向交互？
21. 最值得深入研究的架构是什么？
22. 如何针对SLICES形成独立算法改进？
23. 第二创新点是否已经具有足够的独立收益证据？

---

# 二十四、研究纪律

- 不修改 P88 的结果。
- 不修改 P85/P86/P87 历史裁决。
- 不重新训练已完成的相同架构配置。
- 不把 MTP 作为本轮主要搜索方向。
- 不重新训练 FixedCoverage。
- 不修改 C2。
- 不修改 Tokenizer。
- 不修改 D20000。
- 不修改属性目标窗口。
- 不修改合理性规则。
- 不修改共同参考库。
- 不新增伪标签。
- 不把论文原始收益外推到 MatterGPT。
- 不将简单模块拼接称为原创算法。
- 不将参数量增加当作性能提升。
- 不将 FLOPs 降低直接等同于实际延迟下降。
- 不使用正式测试集选步。
- 不将请求级区间当作 Seed 级区间。
- 不仅凭 NLL 宣称生成能力提升。
- 不为了让某个架构通过而修改评价门槛。
- 不强迫所有方法函数保持初始化。
- 不把迁移适配版本冒充原论文完整复现。
- 不提前堆叠多个架构。
- 不静默跳过技术家族。
- 不隐瞒工程失败。
- 不超过 GPU 预算。
- 不独占 GPU。
- 不终止其他任务。
- 全部阴性结果保留。

---

# 二十五、开始执行

现在正式启动 P90。

首先完成 MatterGPT 原始 Transformer 架构审计。

同时开展2020—2026年 Transformer 论文与官方源码检索，建立不少于40篇论文的候选库。

随后：

第一阶段：

1. Attention 候选实现。
2. FFN/MoE 候选实现。
3. Normalization 候选实现。
4. Position Encoding 候选实现。
5. Dynamic Depth 候选实现。
6. Embedding/Output 候选实现。
7. 工程兼容性与预训练权重迁移。
8. 代表方法实际训练 Pilot。

第二阶段：

1. 全部可执行候选完成独立生成评价。
2. 等主任务 Token 对照。
3. 等训练时间对照。
4. C0/C2 对照。
5. 结构和属性联合评价。
6. 技术家族内候选排序。

第三阶段：

1. 选择最多5个有正向收益的候选。
2. 进行三 Seed 独立复验。
3. 对有效组件进行2×2组合。
4. 分析正向或负向交互作用。
5. 选择最有价值的单独架构或组合。

第四阶段：

针对最终有效架构，研究其在 SLICES 中的真实缺陷。

例如：

- MoE 的专家路由是否忽略结构事件。
- QK-Norm 是否改善节点引用。
- Dynamic Depth 是否能够根据结构复杂度分配计算。
- Position Encoding 是否能够改善长距离引用。
- FFN 是否需要结构状态条件化。

提出真正有针对性的改进，而不是简单更换模块名称。

本轮不能只输出文献调研报告。

所有经过核实且技术上可执行的候选都应尽可能进入实际 Pilot。

每个技术家族至少尝试两个具有不同机制的代表方法，条件不满足时明确说明原因。

最终目标：

**从 Attention、FFN、MoE、Normalization、Position Encoding、Dynamic Depth、Embedding 等不同 Transformer 技术领域中，找到有实际生成收益的架构改进，并研究不同机制之间是否存在可复现的正向协同。**

不预先限定第二创新点必须来自 MTP。

不预先限定第二创新点只能是单一模块。

允许通过多个独立有效组件的组合形成更完整的改进 Transformer，但必须通过严格消融证明组合的独立价值。

最终为硕士论文选出一个具有实际收益、明确算法机制、独立复验和合理创新性的第二核心算法。