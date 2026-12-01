# P40：MatterGPT 条件生成能力诊断与层次化生成架构研究

## 一、研究目标

项目目录：

`@PROJECT_ROOT@`

毕业论文：

《基于深度学习的材料逆向生成》

研究视角：

计算机科学、深度学习、Transformer、条件生成、层次化序列建模、表示学习。

### 1. 当前研究背景

P14—P39 已经进行了大量算法实验。

目前已经确认：

- MatterGPT v4.0.2 可以作为基础自回归生成模型。
- C2 结构约束解码能够明显提高合理结构产出。
- C2 的几何多样性存在一定下降。
- Cross-Attention、Dynamic Gate、Graph Bias 没有形成可靠的独立收益。
- CFG 没有改善形成能条件控制。
- RBF 条件编码没有通过验证。
- 对比学习存在元素组成捷径。
- MRT、GRPO、DPO、GKD 和 On-Policy GKD 均未证明独立生成收益。
- Pointer Network 和因子化结构输出头没有优于原始 LM Head。
- EOS 课程学习、MAP-Elites、DPP、DBS、投机解码和 EOS 双分支均未通过各自放行条件。

当前最可靠的算法基础仍然是：

**SLICES 动态端点引用与闭合预算约束解码（C2）。**

但论文第二个独立算法创新尚未确定。

### 2. 本阶段核心问题

我希望从根本上回答：

**MatterGPT 是否真正学会了目标材料属性与生成结构之间的条件关系？**

具体包括：

1. 形成能条件是否真正影响 Transformer 的预测分布？
2. 改变目标形成能，模型是否会生成不同的结构？
3. 模型是否只是记住了训练数据中的结构分布？
4. 条件信息是否在 Transformer 深层逐渐丢失？
5. 当前条件编码方式是否适合连续数值属性？
6. 目标属性与结构特征是否具有可学习的潜在对应关系？
7. 是否应该将全局结构规划和局部 SLICES 序列生成分开建模？

### 3. 本阶段的研究方向

重点调查两个方向。

**方向 A：Conditional Representation Learning**

计算机研究属性：

- 条件表示学习。
- 连续数值条件编码。
- 表示解耦。
- 条件互信息。
- 条件生成。
- 多任务表示学习。
- 条件信息保留。

**方向 B：Hierarchical Autoregressive Generation**

计算机研究属性：

- 层次化 Transformer。
- Coarse-to-fine Generation。
- Latent Variable Modeling。
- Hierarchical Autoregressive Modeling。
- Graph-to-Sequence。
- 潜在结构规划。
- 多阶段生成。

本阶段不预设任何方法一定有效。

---

# 二、P40-A：完整审计 MatterGPT 的条件输入路径

这是本阶段第一优先级。

首先读取 MatterGPT v4.0.2 的真实源码。

不能仅根据论文描述推测架构。

## A1. 核查模型结构

需要定位：

1. Token Embedding。
2. Position Embedding。
3. Condition Encoder。
4. Condition Embedding。
5. Transformer Backbone。
6. Attention 层。
7. FFN。
8. LM Head。
9. Loss Function。
10. Sampling Interface。

画出实际网络架构图。

重点回答：

- 形成能是如何输入的？
- 是否经过标准化？
- 是否经过线性投影？
- 是否直接拼接到 Token Embedding？
- 是在每一层注入，还是只在输入层注入？
- 是否通过特殊 Token 表示条件？
- 条件是否影响所有 Transformer 层？
- 条件是否参与自回归每一步预测？
- 条件是否被 KV Cache 正确保留？

必须指出实际代码文件和函数位置。

## A2. 检查数值条件预处理

重点检查：

- 形成能原始单位。
- 标准化方式。
- Mean / Std。
- Min / Max。
- 归一化范围。
- 数值精度。
- 缺失条件处理。
- 条件截断。
- 条件输入的 Batch 对齐。
- 训练与推理的条件口径。

尤其检查是否存在：

训练时条件分布与推理时条件分布不一致。

如果条件归一化或输入路径存在 Bug，先修复并记录，不要立即设计新的网络。

## A3. 逐层条件影响分析

对固定 Token Prefix，分别输入不同的目标形成能。

例如：

\[
c\in\{-0.5,-1.0,-1.5,-2.0\}
\]

以上数值只是待检查的候选点，必须先确认均处于训练数据支持范围。

记录各层：

\[
h_l(c)
\]

计算：

\[
\Delta_l(c_1,c_2)
=
\|h_l(c_1)-h_l(c_2)\|_2
\]

同时计算：

- Cosine Similarity。
- Hidden State RMS。
- Logits RMS Difference。
- Logits KL Divergence。
- Logits JSD。
- Top-k Token 排名变化。
- Token Probability Difference。

重点回答：

1. 条件在输入层是否有效？
2. 条件信息经过几层后发生衰减？
3. 条件是否改变最终 Token 分布？
4. 条件是否只改变少数 Token？
5. 是否存在条件敏感但生成结构不变的情况？

不能仅凭 Hidden State 发生变化，就认定模型学会了条件控制。

## A4. 条件消融

对于同一个 Prefix，比较：

- C0：原始目标条件。
- C1：目标条件设为训练集均值。
- C2：目标条件改变到另一个训练支持范围内的值。
- C3：条件在 Batch 内随机交换。
- C4：条件输入置零，仅作为机制诊断。

C3、C4 只用于冻结模型诊断，不作为有效训练或生成条件。

检查：

- Logits 是否变化。
- Token 概率是否变化。
- 生成结构是否变化。
- 生成结构的属性代理分布是否变化。

输出：

`reports/P40_condition_path_audit.md`

---

# 三、P40-B：条件控制能力的反事实实验

这一部分比普通相关性分析更重要。

必须在相同 Prefix 下改变条件，排除其他因素。

## B1. 构造条件对照

使用训练集支持范围内的目标形成能。

先计算训练集形成能分布：

- P1。
- P5。
- P10。
- P25。
- P50。
- P75。
- P90。
- P95。
- P99。

避免使用明显超出训练范围的目标条件。

建立不同目标条件之间的配对关系。

## B2. Teacher-forced 条件敏感性

对于相同真实 SLICES 序列：

\[
S=(s_1,\ldots,s_T)
\]

分别输入不同目标条件：

\[
P_\theta(S|c_1)
\]

\[
P_\theta(S|c_2)
\]

计算：

\[
\Delta \log P
=
\log P_\theta(S|c_2)
-
\log P_\theta(S|c_1)
\]

进一步分析：

- 总序列 Log Probability。
- 不同 Token 事件的 Log Probability。
- 节点声明概率。
- 端点预测概率。
- EOS 概率。

重点判断：

**同一个结构在不同目标属性条件下，模型是否真的改变了对它的偏好？**

## B3. 条件反事实生成

使用完全相同的：

- Checkpoint。
- 初始 Prefix。
- Sampling Seed。
- Sampling 参数。
- C2 规则。

只改变目标形成能条件。

例如：

```text
同一个 MatterGPT Checkpoint
             |
       同一个 Prefix
             |
       +-----+-----+
       |           |
       v           v
    Target A    Target B
       |           |
       v           v
     SLICES A    SLICES B
       |           |
       +-----+-----+
             |
             v
       结构重构对比
```

记录：

- 生成序列差异。
- 几何结构差异。
- 结构唯一性。
- 元素组成差异。
- 晶系差异。
- 形成能代理预测分布。

必须区分：

1. 条件改变导致 Token 分布变化。
2. 条件改变导致 SLICES 字符串变化。
3. 条件改变导致三维结构变化。
4. 条件改变导致预测属性变化。

这四者不是同一件事。

## B4. 结构级条件控制

使用 P28 已验证的形成能代理模型 P0。

但必须明确：

P0 只能用于有限的代理评价，不能视为 DFT 真值。

同时建立：

- 简单均值预测器。
- 基于组成的预测器。
- P0 代理预测器。

检查 P0 是否能够区分不同形成能条件下的结构。

如果不同条件生成的结构代理分布没有明显区别，不能直接归因于生成模型，需要检查代理模型的评价能力。

## B5. 条件控制基线

比较：

1. 原始 MatterGPT。
2. 条件输入置换。
3. 条件输入均值替换。
4. 简单数值线性编码对照。

不重新训练模型。

主要评价：

- 条件敏感性。
- 条件排序能力。
- 条件改变后的结构分布差异。
- 属性代理分布变化。

输出：

`reports/P40_counterfactual_condition_analysis.md`

---

# 四、P40-C：条件信息与数据分布审计

必须先确认训练数据是否足以支撑连续属性条件生成。

## C1. 形成能数据分布

读取 P26 正式数据清单。

统计：

- 形成能范围。
- 分位数。
- 直方图。
- 各区间样本数量。
- 元素组成分布。
- 晶系分布。
- 节点数量分布。
- 序列长度分布。

重点检查：

形成能与元素组成之间是否存在强相关。

如果某些形成能区间主要对应特定元素组合，模型可能只是利用组成信息预测目标，而不是学会真正的结构条件关系。

## C2. 条件混杂分析

分析：

\[
E_f \leftrightarrow
\{\text{Composition, Crystal System, Node Count, Length}\}
\]

计算：

- 相关性。
- 条件分布差异。
- 互信息估计。
- 多变量回归。
- 控制组成后的形成能预测能力。

特别关注：

**控制元素组成和晶系之后，形成能是否仍然包含足够的结构信息？**

如果形成能与组成高度混杂，那么条件生成模型可能很难学到真正的结构—属性关系。

## C3. 标签可靠性

结合 P26、P28 的数据审计：

- 原始来源。
- 结构—属性映射。
- 同一 SLICES 多标签冲突。
- 同一结构多来源标签冲突。
- 计算方法缺失。
- CIF 对应关系缺失。

不能把来源不明确的属性标签直接当作高质量监督数据。

对无法核实的标签单独标记。

## C4. 双属性任务

目前双属性目标窗口样本不足。

不得把双属性任务作为本阶段主要算法验证任务。

可以进行数据分布和可行性审计，但不启动联合属性训练。

输出：

`reports/P40_condition_data_audit.md`

---

# 五、P40-D：重新调查 Conditional Representation Learning

本阶段不重复 P17 的 Cross-Attention、P21/P22 的 RBF、P29 的 CFG。

必须寻找机制真正不同的方法。

重点调查以下方向。

## D1. FiLM：Feature-wise Linear Modulation

参考：

FiLM: Visual Reasoning with a General Conditioning Layer

AAAI 2018。

https://arxiv.org/abs/1709.07871

GitHub：

https://github.com/ethanjperez/film

核心机制：

通过条件向量动态调节网络中间层的特征：

\[
h_l'=
\gamma(c)\odot h_l+\beta(c)
\]

研究重点：

- 条件是否应该在多个 Transformer 层注入？
- 不同层是否应该使用不同的调制参数？
- 条件调制是否比输入层线性拼接更有效？

注意：

P17 的 Cross-Attention 和 Gate 已经失败。

FiLM 不能直接假设有效，需要重点验证它是否带来真正不同的条件调制能力。

## D2. Conditional Layer Normalization / AdaLN

调查：

- Conditional Layer Normalization。
- Adaptive LayerNorm。
- AdaLN-Zero。
- DiT 条件调制。

重点研究：

通过条件信息动态改变 Transformer LayerNorm 的缩放与偏移：

\[
\operatorname{AdaLN}(h,c)
=
\gamma(c)\odot
\operatorname{LN}(h)+\beta(c)
\]

研究：

1. 是否可以复用 MatterGPT 的现有 Transformer。
2. 是否需要解冻 Backbone。
3. 条件信息在不同层的作用是否具有差异。
4. 是否比简单输入拼接更有效。

必须检查现有代码是否已经存在类似机制，不能重复实现已有功能。

## D3. Disentangled Conditional Representation

重点调查：

- β-VAE。
- FactorVAE。
- InfoGAN。
- Conditional VAE。
- Disentangled Representation Learning。
- Mutual Information Maximization。

重点问题：

能否将潜在表示拆成：

\[
z=(z_{\mathrm{structure}},z_{\mathrm{property}})
\]

使结构信息与目标属性控制信息具有相对独立的表示。

但必须注意：

形成能是结构和组成共同决定的性质，不能简单要求结构潜变量和属性潜变量统计独立。

应研究的是条件因素可控性，而不是不符合物理关系的强制解耦。

## D4. Conditional VAE

研究：

\[
q_\phi(z|S,c)
\]

\[
p_\theta(S|z,c)
\]

是否能够让模型先学习结构潜变量，再在目标属性条件下解码 SLICES。

重点检查：

- 小数据集是否能够训练。
- 潜变量是否坍缩。
- KL 是否趋近于零。
- 结构重构率。
- 条件控制能力。
- 生成多样性。

不允许只因为 VAE 能生成不同字符串就认为它具有更好的三维结构生成能力。

## D5. Conditional Mutual Information

调查：

\[
I(S;c)
\]

以及条件信息与生成 Token 的互信息估计。

重点研究：

模型生成序列是否真正保留了目标条件的信息。

但必须控制：

- 元素组成。
- 晶系。
- 序列长度。
- 数据来源。
- 结构等价性。

不能再次出现 P20 的元素组成捷径。

## D6. 文献和开源项目要求

至少检索 10 项真实论文或项目。

其中重点推荐 5 项。

每项必须提供：

1. 论文名称。
2. 作者。
3. 年份。
4. 会议或期刊。
5. arXiv 或正式论文链接。
6. 官方 GitHub。
7. 是否有训练代码。
8. 是否有预训练权重。
9. 原始任务。
10. 原始网络架构。
11. 如何迁移到 MatterGPT。
12. 需要修改哪些文件。
13. 是否需要从头训练。
14. 单机 GPU 可行性。
15. 已有研究与拟议改动的区别。

重点关注 2023—2026 年的开源研究。

不能编造项目、链接和代码路径。

如果代码无法核实，标记未核实。

输出：

`reports/P40_conditional_representation_survey.md`

---

# 六、P40-E：重新调查 Hierarchical Autoregressive Generation

这是本阶段第二个核心方向。

当前 MatterGPT 直接生成完整 SLICES：

\[
c\rightarrow
\operatorname{Transformer}
\rightarrow S
\]

研究是否可以先生成一个较短的全局结构规划，再根据规划生成完整 SLICES。

## E1. 两阶段生成架构

候选架构：

```text
             目标属性条件
                  |
                  v
          Global Structure Planner
                  |
                  v
          Latent Structure Plan
                  |
                  v
          Local Sequence Decoder
                  |
                  v
             SLICES Sequence
                  |
                  v
             C2 Constraint
                  |
                  v
             3D Reconstruction
```

全局规划器不一定需要输出完整晶体图。

可以研究：

- 结构潜变量。
- 全局 Token。
- 节点与边数量规划。
- 粗粒度结构模板。
- 层次化序列 Prefix。
- Latent Plan Tokens。

但不能直接把材料科学规则设计成算法创新。

创新重点必须是层次化生成机制。

## E2. 重点调查的成熟方法

调查：

1. Hierarchical Autoregressive Models。
2. Coarse-to-fine Sequence Generation。
3. Latent Autoregressive Models。
4. VQ-VAE。
5. VQ-Transformer。
6. Hierarchical VAE。
7. Graph-to-Sequence。
8. Discrete Latent Diffusion。
9. Two-stage Molecular Generation。
10. Hierarchical Language Models。

重点寻找已经应用于：

- SMILES。
- 分子图生成。
- 结构化序列。
- 程序生成。
- 长序列生成。
- 图到序列生成。

的真实开源项目。

## E3. 候选方案一：Latent Plan + Autoregressive Decoder

先编码训练 SLICES：

\[
z=E_\phi(S)
\]

然后：

\[
P(S|c)
=
\int P_\theta(S|z,c)P_\psi(z|c)dz
\]

研究：

- Latent Plan 是否具有稳定的结构信息。
- 是否能够控制不同结构分支。
- 是否能够改善长序列生成。
- 是否需要 VAE 或 VQ-VAE。
- 是否会出现 Posterior Collapse。

## E4. 候选方案二：Coarse-to-fine Generation

先生成粗粒度结构规划：

\[
P(G_{\mathrm{coarse}}|c)
\]

再生成细粒度 SLICES：

\[
P(S|G_{\mathrm{coarse}},c)
\]

研究：

- 第一阶段如何生成可学习的粗粒度表示。
- 第二阶段如何生成细节。
- 两个阶段是否能够端到端训练。
- 是否可以复用 MatterGPT 的 Transformer 权重。
- 结构规划是否会产生误差传播。

不能直接假设粗粒度规划越准确，最终结构越合理。

## E5. 候选方案三：Hierarchical Tokenization

调查是否可以将 SLICES 中的结构事件编码成更高层级的 Token：

- 普通 Token。
- 结构事件 Token。
- 边记录 Token。
- 更高层的局部结构单元。

但必须保留：

- 原始 SLICES 语义。
- 可逆序列化。
- 原始 Parser 兼容性。

不能仅仅合并 Token 就声称实现了层次化生成。

输出：

`reports/P40_hierarchical_generation_survey.md`

---

# 七、P40-F：已有失败算法去重

这一阶段必须防止重复投入之前 STOP 的方向。

建立算法去重表：

| 研究方向 | 历史结果 | 本阶段限制 |
|---|---|---|
| Cross-Attention | P17 STOP | 不重复相同条件融合 |
| Dynamic Gate | P17 STOP | 不重复相同门控 |
| Graph Bias | P18 STOP | 不重复相同注意力偏置 |
| RBF 条件编码 | P22 STOP | 不重复相同 RBF |
| 对比学习 | P20 STOP | 不重复相同元素计数对齐 |
| CFG | P29 STOP | 不重复相同 Condition Dropout |
| MRT | P32 STOP | 不重复相同固定候选风险 |
| GRPO | P34 STOP | 不重复当前奖励配置 |
| Pointer Head | P35 STOP | 不重复当前输出参数化 |
| Hard/Soft KD | P36 STOP | 不重复静态蒸馏 |
| On-Policy GKD | P37 STOP | 不重复当前在线蒸馏 |
| MAP-Elites | P34 STOP | 不重复当前 Prefix 变异 |
| DPP | P31 STOP | 不重复候选集合 DPP |
| EOS Branching | P39 STOP | 不重复固定 Stop/Continue 双分支 |

如果发现新论文的方法与历史失败方案高度重叠，必须解释真正不同的机制。

不能仅修改模块名称就当成新创新点。

输出：

`reports/P40_historical_failure_dedup.md`

---

# 八、P40-G：冻结模型 CPU / GPU 诊断实验

本阶段不进行完整模型训练。

允许使用冻结 Checkpoint 做前向计算。

## G1. 条件敏感性

对相同 Prefix，比较不同条件的：

- Hidden State。
- Logits。
- Token Probability。
- Full Sequence Log Probability。

按层分析。

## G2. 条件反事实生成

使用相同 Checkpoint 和 Sampling Seed。

仅改变形成能目标。

分别使用：

- C0。
- C2。

每个条件至少进行 128 条 Pilot 请求。

如果计算成本允许，可扩大到 300 条。

但不能将 Pilot 结果作为多 Seed 正式结论。

## G3. 生成结构重叠

统计不同目标条件生成的：

- 完全相同 SLICES 比例。
- StructureMatcher 等价比例。
- 几何最近邻距离。
- 元素组成分布。
- 晶系分布。
- 形成能代理分布。

必须区分：

字符串不同、结构不同、属性不同。

## G4. 条件响应模型

可以建立简单回归模型，分析目标形成能变化与生成结构属性预测之间的关系。

但必须设置：

- 简单均值基线。
- 组成预测基线。
- P0 代理评价器。
- 训练支持范围检查。

不能直接将 P0 预测结果当作真实材料性质。

## G5. 计算成本

记录：

- GPU 前向耗时。
- CPU 解析耗时。
- 三维重构耗时。
- 每分钟合理唯一结构产出。

使用 P17/P30 已验证的并行重构流水线。

输出：

`reports/P40_frozen_model_diagnostic.md`

---

# 九、P40-H：为下一阶段筛选两个最值得实现的算法

本阶段至少提出 20 个候选方案。

候选应覆盖：

### Conditional Representation

1. FiLM。
2. AdaLN。
3. Conditional VAE。
4. Disentangled Representation。
5. Conditional Mutual Information。
6. Hierarchical Conditional Embedding。
7. Conditional Token Modulation。
8. Latent Conditional Generation。
9. Multi-task Representation Learning。
10. Conditional Flow Matching。

### Hierarchical Generation

11. Latent Plan Transformer。
12. VQ-VAE + Transformer。
13. Hierarchical Autoregressive Transformer。
14. Coarse-to-fine Generation。
15. Graph-to-Sequence。
16. Hierarchical Tokenization。
17. Two-stage Molecular Generation。
18. Latent Autoregressive Modeling。
19. Hierarchical VAE。
20. Discrete Latent Diffusion。

允许根据文献调研增加更有依据的算法。

不要求 20 个全部可行。

对每个方案评分：

| 维度 | 权重 |
|---|---:|
| 计算机算法属性 | 25% |
| 开源代码与复现性 | 20% |
| 算力与实现难度 | 20% |
| 创新性与可解释性 | 15% |
| 可量化实验收益 | 15% |
| 答辩适配性 | 5% |

总分 100。

评分必须有理由，不能所有方案都给高分。

## H1. 排名前五的详细设计

每个方案必须包括：

1. 原始论文。
2. GitHub。
3. 原始算法。
4. MatterGPT 当前问题。
5. 新网络结构。
6. 具体新增模块。
7. 训练目标。
8. 需要复用的代码。
9. 需要修改的文件。
10. 是否需要重新训练。
11. 预计 GPU 成本。
12. 消融实验。
13. 预期收益。
14. 失败风险。
15. 停止条件。

## H2. 最终选出两个

优先选择：

- 一个条件表示学习算法。
- 一个层次化生成算法。

两个方向不能高度重叠。

但如果其中一个方向缺少可靠的数据基础或开源实现，不要为了凑两个而强行选择。

输出：

`reports/P40_top_candidates.md`

---

# 十、P40-I：开发与实验计划

本阶段不启动正式训练。

最终给出 P41 的可执行计划。

P41 应优先做：

1. CPU 机制验证。
2. 冻结 Backbone 小模块对照。
3. 参数量匹配基线。
4. 单 Seed GPU Pilot。
5. 通过后再做三个训练 Seed。

### 生成评价规范

今后统一采用：

Pilot：

- 每臂每种解码至少 128 条。

正式实验：

- 至少三个独立训练 Seed。
- 每臂每种解码目标 500 条。
- 资源不足最低 300 条。
- 关键结论不稳定时，根据预注册功效分析决定是否扩大。

所有方法：

- 相同条件。
- 相同 Checkpoint 初始化。
- 相同 Tokenizer。
- 相同训练 Token 预算。
- 相同生成请求。
- 相同 C0/C2 评价。
- 相同首 EOS 读取。

不能只报告最佳 Seed。

不能将大量生成请求视为独立训练 Seed。

---

# 十一、P40 交付物

建立：

`experiments/P40_condition_hierarchical_generation/`

生成：

1. `reports/P40_condition_path_audit.md`
2. `reports/P40_counterfactual_condition_analysis.md`
3. `reports/P40_condition_data_audit.md`
4. `reports/P40_frozen_model_diagnostic.md`
5. `reports/P40_conditional_representation_survey.md`
6. `reports/P40_hierarchical_generation_survey.md`
7. `reports/P40_historical_failure_dedup.md`
8. `reports/P40_top_candidates.md`
9. `reports/P40_architecture_proposals.md`
10. `reports/P40_resource_estimation.md`
11. `reports/P40_P41_execution_plan.md`
12. `reports/P40_decision.md`
13. `reports/P40_experiment_summary.csv`

同时保存：

- 源码审计记录。
- Checkpoint SHA256。
- 条件反事实结果。
- Frozen Hidden State。
- Logits 分析。
- 条件分布统计。
- 论文和仓库核验清单。
- 统计脚本。
- SHA256 文件清单。

---

# 十二、最终必须回答的问题

### 条件生成

1. MatterGPT 是否真正使用形成能条件？
2. 条件信息在哪一层进入模型？
3. 条件信息是否在深层衰减？
4. 改变条件是否真正改变结构生成分布？
5. 是否存在组成混杂？
6. 当前数据是否足以训练更好的条件表示？
7. 是否应该修改条件编码方式？

### 层次化生成

8. 直接生成完整 SLICES 是否存在明显长序列建模问题？
9. 全局结构规划是否具有独立预测价值？
10. 是否有成熟开源的层次化分子生成模型？
11. 能否复用 MatterGPT Transformer 权重？
12. 是否适合 1,847 个形成能训练结构的规模？
13. 是否需要从头训练？

### 创新点

14. 哪五个候选最值得尝试？
15. 哪两个最适合计算机专业硕士论文？
16. 哪些候选可以直接借用成熟开源代码？
17. 哪些只需要局部网络改造？
18. 哪些需要重新训练？
19. 哪些方案最有可能在合理计算成本内产生可量化收益？

### 论文

20. C2 是否足以成为第一个核心算法？
21. 第二个核心算法应该选择什么？
22. 两者如何形成完整的研究故事？
23. 如果条件生成数据不足，应该如何调整论文实验范围？

---

# 十三、执行纪律

1. P14—P39 历史文件只读。
2. 不覆盖任何历史 Checkpoint。
3. 本阶段不进行完整 Transformer 训练。
4. 不修改 C2。
5. 不修改 C0。
6. 不使用未经认证的旧 Alex 数据。
7. 不使用测试集进行模型调参。
8. 不将代理预测称为 DFT。
9. 不将 Hidden State 变化等同于条件控制成功。
10. 不将字符串变化等同于结构变化。
11. 不重复 P17、P22、P29 已经失败的同类机制。
12. 不为了得到两个创新点降低评价标准。
13. 所有论文和 GitHub 必须实际核查。
14. 不编造论文、仓库、训练结果和算力成本。
15. 如果条件信息本身无法从现有数据可靠学习，明确指出数据限制。
16. 如果层次化生成没有比原始自回归生成更合理的优势，允许 STOP。

**本阶段最高优先级：先确定 MatterGPT 的条件控制能力是否真实存在，再寻找能够解决这一问题的成熟计算机算法；同时独立评估层次化生成是否比直接 SLICES 自回归生成更适合当前数据规模。**

最终必须给出两个具体的 P41 候选方案、网络架构图、论文与 GitHub、最小可行实现、GPU 预算和明确停止条件。

现在开始执行 P40。