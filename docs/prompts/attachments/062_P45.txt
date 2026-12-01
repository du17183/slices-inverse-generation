# P45：面向 SLICES 的新型自回归生成架构筛选与多 Token 预测研究

## 一、研究目标

项目目录：

`@PROJECT_ROOT@`

毕业论文：

《基于深度学习的材料逆向生成》

专业方向：计算机科学、深度学习、Transformer、生成模型。

本阶段的核心任务仍然是寻找具有真实实验收益的第二个计算机算法创新点。

不再将材料数据库建设、DFT 标签核查或材料物理约束设计作为主线。

### 当前研究状态

P14—P44 已完成大量算法探索。

其中：

- C2 动态端点引用与闭合预算约束解码：具有较强的结构产出证据，保留为第一核心候选。
- Cross-Attention、Graph Bias、Pointer Head：当前实现 STOP。
- RBF、CFG、FUDGE：当前条件控制方案 STOP。
- MRT、GRPO、知识蒸馏：当前配置 STOP。
- 层次化事件生成：CPU 门槛未通过，完整架构尚未训练。
- D3 完整事件去噪：P44 已确认恢复能力改善，但自回归迁移和生成收益未通过。

P44 的主要结果：

| 方法 | C0 合理唯一/128 | C2 合理唯一/128 |
|---|---:|---:|
| MLE | 45 | 103 |
| 普通跨度去噪 | 15 | 101 |
| 完整事件去噪 | 26 | 104 |

D3 相对 MLE 的自回归 NLL 恶化 0.2160 nat/token。

因此停止当前 D3 预训练路线，不启动 D5，不扩大 P44 三种子实验。

### 本阶段重点研究三个方向

A. Multi-Token Prediction（MTP）。

B. Transformer-State Space Model Hybrid Architecture。

C. Latent Variable Autoregressive Generation。

优先选择 A 进入最小实现和端到端 Pilot。

B、C 本阶段原则上完成文献、源码、兼容性和算力分析，作为后续候选。

---

# 二、调整此前的算法筛选策略

必须重新审视 P14—P44 的 STOP 规则。

此前部分实验存在以下限制：

1. 只训练冻结 Backbone 上的新增模块。
2. 原始模型继承已有权重，新模块随机初始化。
3. 训练预算只有 150—500 次更新。
4. CPU 探针任务与最终生成目标不完全一致。
5. 每臂生成样本数量较少。
6. 单训练 Seed 就停止扩大实验。
7. 主要评价指标存在 C2 天花板效应。

这些限制可以支持停止当前具体配置，但不能证明整个算法家族无效。

从 P45 开始采用以下规则：

### CPU 阶段

主要负责：

- 源码核查。
- 网络接口。
- 数学正确性。
- 因果性。
- 权重兼容性。
- 参数量。
- 数据处理。
- 梯度传播。

对于必须通过端到端训练才能学习的新网络，不得仅凭冻结主干探针没有收益就直接 STOP。

### GPU Pilot 阶段

允许新增模块与 Transformer 主干共同适应。

必须设置：

- 同预算原始模型。
- 参数量匹配模型。
- 从相同初始化开始的公平对照。
- 足够的学习曲线记录。
- 统一的生成评价。

### 正式实验阶段

至少三个独立训练 Seed。

每个实验臂、每种解码方式目标 500 条请求。

不再将单 Seed 的 96 或 128 条请求作为最终算法无效的充分证据。

但对于明显的工程错误、严重性能退化或没有任何正向信号的方案，仍允许提前停止。

---

# 三、P45-A：Multi-Token Prediction

这是本阶段第一优先级。

## A1. 原始论文与代码核查

重点参考：

**Better & Faster Large Language Models via Multi-token Prediction**

ICML 2024。

正式论文：

https://proceedings.mlr.press/v235/gloeckle24a.html

arXiv：

https://arxiv.org/abs/2404.19737

官方公开模型与前向实现：

https://huggingface.co/facebook/multi-token-prediction

必须实际检查：

- Shared Transformer Trunk。
- Independent Prediction Heads。
- Shared Unembedding。
- Multi-token Prediction Loss。
- 训练内存优化。
- 多步预测与普通 Next Token Prediction 的关系。
- 额外预测头在推理阶段的处理。
- 不同模型规模上的收益。
- 小型模型和算法任务上的实验。

官方模型使用其他词表和网络维度，不能直接加载到 MatterGPT。

必须明确哪些代码能够复用，哪些只能参考数学机制。

同时检索 2024—2026 年 Multi-Token Prediction 的后续改进，包括：

- DeepSeek-V3 MTP。
- Sequential Multi-token Prediction。
- Adaptive Multi-token Prediction。
- Future Token Prediction。
- Multi-step Language Modeling。

记录真实论文、仓库、训练代码和权重状态。

---

## A2. 研究动机

MatterGPT 当前使用标准自回归目标：

\[
P(S|c)=\prod_{t=1}^{T}P(s_t|s_{<t},c)
\]

训练时每个位置的隐藏状态主要用于预测下一个 Token。

对于 SLICES：

- 当前端点与后续端点存在依赖。
- 当前端点与周期标签存在依赖。
- 当前结构事件与后续结构闭合存在依赖。

只预测下一个 Token，可能不足以鼓励隐藏状态提前学习未来多个 Token 的关联。

因此研究：

**让 Transformer 在当前时刻同时预测未来多个 Token，是否能够改善其结构化序列建模能力？**

注意，这只是研究假设。

标准自回归概率分解本身能够表达长程依赖，不能声称普通 MLE 在理论上无法建模这些关系。

---

## A3. 原始 MatterGPT 架构

```text
Target Property
       |
       v
Token + Position Embedding
       |
       v
Transformer Backbone
       |
       v
Hidden State h_t
       |
       v
Original LM Head
       |
       v
Predict Token t+1
```

---

## A4. 标准 MTP 架构

首先复现标准的 Multi-Token Prediction。

```text
Target Property
       |
       v
Shared Transformer Backbone
       |
       v
Hidden State h_t
       |
       +---------> Head 1 --> Token t+1
       |
       +---------> Head 2 --> Token t+2
       |
       +---------> Head 3 --> Token t+3
```

数学定义：

\[
h_t=f_\theta(s_{\leq t},c)
\]

\[
p_{t,k}=\operatorname{softmax}(g_k(h_t))
\]

其中：

- \(g_1\)：原始 Next Token Prediction 分支。
- \(g_k\)：新增未来 Token 预测分支。
- \(k\)：预测跨度。

训练目标：

\[
L_{\mathrm{MTP}}
=
\sum_{k=1}^{K}
\lambda_k L_k
\]

\[
L_k=
-\frac{1}{N_k}
\sum_{t\in\mathcal T_k}
\log p_{t,k}(s_{t+k})
\]

具体权重、预测头结构和共享输出层设计优先以原论文为准。

主实验先研究：

- K=1：原始 MLE。
- K=2：预测未来两个 Token。
- K=3：预测未来三个 Token。

不直接增加十几个预测头。

---

## A5. SLICES 专用改进：Event-aligned Multi-Token Prediction

标准 MTP 的预测跨度是固定 Token 数。

但 P43 已经验证，SLICES 可以无损分解成结构事件。

因此进一步研究：

**Event-aligned Multi-Token Prediction（EA-MTP）**

核心假设：

对于结构化序列，预测与事件边界相关的未来 Token，可能比固定跨度预测具有更有价值的训练监督。

例如：

```text
当前 Prefix
      |
      v
Shared Transformer
      |
      +------> Next Token Head
      |
      +------> Future Token Head
      |
      +------> Event-aligned Future Head
```

重点研究两个候选设计。

### 方案 EA1：事件边界对齐的预测目标

根据已审计的事件映射，选择后续结构事件中的预测位置作为额外监督。

事件位置仅用于构造训练标签。

不能将未来事件类型、真实事件长度或真实端点作为模型输入。

如果事件长度不固定，必须明确目标索引如何定义以及预测头是否需要额外位置查询。

### 方案 EA2：固定跨度 MTP 的事件感知权重

保持固定的未来预测跨度。

根据未来目标 Token 所属事件的位置，构造辅助监督权重：

\[
L_{\mathrm{EA-MTP}}
=
L_{\mathrm{MLE}}
+
\lambda
\sum_{k=2}^{K}
w_{t,k}L_{t,k}
\]

权重只作用于训练损失。

推理时不使用未来事件信息。

必须设置相同权重分布的随机对照，排除普通重加权收益。

第一版最多选择 EA1 或 EA2 中一种。

不能同时堆叠两种方案。

---

## A6. 与历史失败算法的机制区别

必须明确：

### 与 P19 合法端点损失的区别

P19 优化当前端点在合法候选集合内的概率。

MTP 从当前隐藏状态预测更远位置的未来 Token。

### 与 P35 Pointer Head 的区别

P35 替换原有端点输出参数化。

MTP 保留原始 LM Head，新增辅助预测分支。

### 与 P33 投机解码的区别

P33 主要研究推理加速和精确接受机制。

P45 首先研究 MTP 对模型训练与生成质量的影响。

不要求使用 MTP Head 进行推理加速。

### 与 P44 D3 去噪的区别

P44 改变输入上下文与恢复任务，存在训练—推理目标不匹配。

MTP 保留原始因果前缀和 Next Token Prediction，只增加未来预测监督。

如果实际实现只是原始 MLE 的 Token 重加权，必须明确指出，不得称为新的多步预测架构。

---

# 四、P45-B：MTP 权重兼容性与 CPU 正确性测试

## B1. 权重复用

优先使用 P17 M1 对应的 MatterGPT Checkpoint。

必须：

- 完整继承原始 Transformer。
- 完整继承原始 Token Embedding。
- 完整继承原始 LM Head。
- 完整继承原始属性条件路径。
- 仅新增必要的未来预测模块。

新增模块的初始化必须记录。

不能因为新增模块随机初始化，就与已经训练充分的原始分支直接比较初始准确率。

检查：

关闭所有辅助预测分支后，模型输出是否与原始 MatterGPT 一致。

要求在相同精度和运行配置下逐位置核验。

## B2. 因果性

对每个预测位置 t：

所有预测头只能读取：

\[
s_{\leq t}
\]

允许训练标签来自未来 Token，但不允许未来 Token 进入当前隐藏状态。

随机替换未来后缀，检查：

- 当前 Backbone Hidden State。
- Head 1 Logits。
- Head 2 Logits。
- Head 3 Logits。

历史输出不得发生超出数值容差的变化。

## B3. EOS 与 Padding

必须正确处理：

- 真实 EOS。
- EOS 后 Padding。
- 不存在的未来预测目标。
- 不同预测跨度的有效位置数量。
- 序列边界。

如果 t+3 已超出有效序列范围，该位置不得参与第三预测头损失。

不能通过重复 EOS 人为增加监督样本。

## B4. 梯度检查

记录：

- 原始 Head 梯度。
- 辅助 Head 梯度。
- Transformer 各层梯度。
- MLE 与 MTP 梯度余弦相似度。
- 不同 Loss 权重下的梯度范数。
- 是否存在 NaN。

CPU 梯度分析仅用于诊断，不作为 MTP 是否有效的最终证据。

特别检查：

辅助预测分支是否真正对共享 Backbone 产生学习信号。

## B5. 参数和计算成本

统计：

- 原始 MatterGPT 参数量。
- 新增预测头参数量。
- 可训练参数量。
- 每步额外 FLOPs。
- 峰值显存。
- Logits 计算开销。

如果多个预测头同时物化完整词表 Logits 导致显存增加，参考原论文的计算优化方式。

输出：

`reports/P45_mtp_implementation_audit.md`

---

# 五、P45-C：建立严格的 MTP 实验矩阵

优先比较以下五个模型。

| 编号 | 方法 | 研究目的 |
|---|---|---|
| M0 | 冻结原始 MatterGPT | 保留原模型能力 |
| M1 | 原始 MLE 继续训练 | 排除继续训练收益 |
| M2 | 参数量匹配 MLE | 排除参数增加收益 |
| M3 | 标准 MTP | 验证多步预测机制 |
| M4 | Event-aligned MTP | 验证事件对齐的额外贡献 |

### M2 参数量匹配对照

增加与 MTP 接近的实际可训练参数，并确保这些参数参与下一 Token 预测。

不得使用不参与计算的虚设参数匹配模型大小。

可以同时报告：

- 参数量匹配。
- 训练 FLOPs 匹配。
- GPU 时间匹配。

这些是不同的公平性口径。

### 执行顺序

第一阶段：

先训练 M1、M2、M3。

验证标准 MTP 是否具有基础收益。

第二阶段：

如果标准 MTP 有合理正向信号，再训练 M4。

如果标准 MTP 效果较弱，但预先定义的事件对齐机制有明确独立动机，也允许一次有限 M4 Pilot，不能仅因 M3 不显著就自动否决 M4。

M0 始终保留冻结权重评价。

---

# 六、P45-D：调整训练预算，避免重复此前的问题

本轮不再默认 200 步足以判断网络架构有效性。

## D1. 数据

使用 P26 审计后的：

- 24,668 条无标签 SLICES 语料。
- 1,847 个形成能工程监督结构。

核实其实际训练、验证和测试划分。

不新增 DFT 数据。

不重新开展 P43-D 数据扩展。

## D2. 训练场景

优先采用：

现有形成能 MatterGPT Checkpoint + 同预算继续训练。

这样可以直接验证 MTP 是否改善现有模型。

如果选择无标签预训练后统一条件微调，必须额外设置 P27 的等总算力直接训练强对照。

不得将两种训练场景混在同一组结论中。

## D3. 学习曲线

建议初始共同预算：

- 500 Updates。
- 1,000 Updates。
- 2,000 Updates。

在上述位置保存 Checkpoint。

先进行短时性能 Benchmark，再冻结最大训练预算。

建议首轮每臂最多 2,000 次更新，或根据 P45 实际数据规模制定统一的有效监督 Token 上限。

如果新模块尚未收敛，不得只根据前 200 步的结果判断架构失败。

但不能只延长新模型，所有比较臂必须采用相同扩展规则。

## D4. 训练预算记录

分别报告：

1. Optimizer Updates。
2. 原始序列 Token 曝光量。
3. Next Token 监督位置数量。
4. Future Token 监督位置数量。
5. 总预测标签数量。
6. Forward/Backward FLOPs 估计。
7. GPU Hours。

MTP 天然增加每个输入位置的预测监督，不能将辅助标签数量增加与原始训练语料增加混为一谈。

需要同时比较：

- 相同原始序列曝光。
- 相同计算预算。

不要求所有预算维度同时严格相等，但必须说明差异。

## D5. 不使用冻结主干作为唯一验证

冻结 Backbone 只用于模块单元测试。

正式 MTP Pilot 应允许共享 Transformer 主干更新。

否则无法检验多步预测是否改变内部序列表示。

必须保留原始权重初始化的稳定性，并与同预算 MLE 比较。

---

# 七、P45-E：MTP 推理与生成评价

第一阶段推理只使用原始 Next Token Prediction Head。

新增未来预测头在推理阶段关闭。

这样可以：

- 保持原始 Tokenizer。
- 保持自回归生成方式。
- 保持 C0/C2 规则。
- 不额外增加推理模型结构复杂度。
- 独立评价 MTP 对共享 Backbone 的训练收益。

本阶段不使用投机解码。

不使用未来 Token Head 批量提交输出。

如果未来研究 MTP 自投机推理，必须单独验证目标分布正确性，不能与本阶段生成质量实验混合。

### 生成评价规模

此次 Pilot 不再仅使用 128 条作为唯一结论依据。

采用以下预注册策略：

1. 工程冒烟：每臂每种解码 32 条。
2. 初步评价：每臂每种解码 128 条。
3. Pilot 确认：每臂每种解码 300 条。

如果工程正确、没有严重退化，应完成预定的 300 条确认评价，而不是根据 128 条中间结果任意选择是否继续。

正式实验：

- 至少三个独立训练 Seed。
- 每臂每种解码 500 条。
- 根据功效分析设置最大 1,000 条的复核规模。

### 主要评价

C0/C2 分别报告：

- 合理结构率。
- 合理且唯一结构/全部请求。
- 训练集外合理唯一结构。
- 平均几何指纹距离。
- 平均最近邻距离。
- EOS 违例。
- 长序列生成成功率。
- 形成能代理 MAE。
- 属性代理命中率。
- 每分钟合理唯一结构数量。

所有 C0 使用 P28 修复后的首 EOS 读取。

### 统一验证任务

训练目标不同，但验证时统一使用：

- 原始 Next Token NLL。
- 完整序列 NLL。
- EOS NLL。
- 长序列 NLL。
- 不同结构事件位置的 NLL。

不能将 MTP 总 Loss 与 MLE Loss 直接比较。

---

# 八、P45-F：Transformer + Mamba 混合架构调研

这是第二候选，本阶段先进行技术审计。

参考：

**Mamba: Linear-Time Sequence Modeling with Selective State Spaces**

https://arxiv.org/abs/2312.00752

**Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality**

https://arxiv.org/abs/2405.21060

官方代码：

https://github.com/state-spaces/mamba

**Jamba: A Hybrid Transformer-Mamba Language Model**

https://www.ai21.com/research/jamba-a-hybrid-transformer-mamba-language-model/

必须进一步检索 Mamba-2、Mamba-3 及近期混合语言模型。

## F1. 研究问题

当前 SLICES 是具有长程节点引用关系的结构化序列。

研究 SSM 与 Attention 混合后是否能够：

- 降低序列建模开销。
- 改善有限数据下的序列学习。
- 保持节点引用和长程依赖能力。
- 改善训练速度或显存占用。

不能因为 Mamba 具有线性复杂度，就认定它在当前几百 Token 的 SLICES 序列上一定更快。

必须使用真实长度分布测试。

## F2. 候选架构

```text
Token + Condition Embedding
           |
           v
Transformer Block
           |
           v
Mamba Block
           |
           v
Transformer Block
           |
           v
Mamba Block
           |
           v
Original-style LM Head
```

研究以下对照：

S0：纯 Transformer。

S1：纯 Mamba。

S2：Transformer-Mamba Hybrid。

S3：参数匹配的小型 Transformer。

重点检查：

- 是否能够替换部分现有 Block。
- 旧权重哪些可以保留。
- 新 Mamba Block 是否需要从头训练。
- 自回归状态缓存。
- 属性条件输入。
- C2 兼容性。
- H20 CUDA Kernel 支持。

不得将 Mamba 预训练语言模型的权重直接视为 SLICES 可用权重。

## F3. 公平初始化

如果大部分 Backbone 被替换，不能直接使用已训练 MatterGPT 作为唯一性能基线。

必须考虑：

- 相同随机初始化的 Transformer。
- 相同数据和计算预算的 Hybrid。
- 已训练 MatterGPT 作为独立部署参考。

## F4. 放行条件

本阶段只确定：

- 实现可行性。
- 真实序列长度下的计算潜力。
- 训练成本。
- 权重迁移成本。
- 是否存在与材料生成任务相匹配的研究问题。

不因为理论复杂度较低就启动完整训练。

输出：

`reports/P45_mamba_hybrid_feasibility.md`

---

# 九、P45-G：Latent Variable Autoregressive Generation 调研

这是第三候选。

参考：

**Optimus: Organizing Sentences via Pre-trained Modeling of a Latent Space**

EMNLP 2020。

https://aclanthology.org/2020.emnlp-main.378/

GitHub：

https://github.com/ChunyuanLI/Optimus

同时检索 2023—2026 年：

- Latent Language Models。
- Discrete Latent Sequence Generation。
- Autoregressive VAE。
- Conditional VAE。
- VQ-based Sequence Generation。
- Latent Transformer。

## G1. 研究问题

当前 MatterGPT 通过随机 Token 采样产生不同结构。

研究能否通过学习一个全局潜变量，使模型在开始生成之前获得不同的全局生成模式。

候选模型：

\[
z\sim p_\psi(z|c)
\]

\[
S\sim p_\theta(S|z,c)
\]

条件生成分布为：

\[
p_\theta(S|c)
=
\int p_\theta(S|z,c)p_\psi(z|c)\,dz
\]

## G2. 与 P41 的区别

P41 使用人工定义的节点数和边密度作为粗计划。

本方向研究从数据中学习的潜变量。

不再预设节点数量或边密度必须成为全局规划信息。

## G3. 主要风险

- Posterior Collapse。
- 潜变量被强自回归 Decoder 忽略。
- 训练时使用真实结构编码，推理时无法获得对应潜变量。
- 条件先验和后验分布不匹配。
- 结构重构准确率下降。
- 数据规模不足。

必须明确：

Oracle Latent 重构成功，不代表从 Prior 采样可以成功生成。

## G4. 可行性调查

优先寻找：

- 可以复用 GPT 类 Decoder 的成熟开源实现。
- 不要求重新训练大型语言模型的方案。
- 小型 Encoder + 现有 MatterGPT Decoder。
- 具有防止 Posterior Collapse 机制的方法。

本阶段不训练完整 VAE。

输出：

`reports/P45_latent_generation_feasibility.md`

---

# 十、P45-H：重新制定候选算法评价体系

不再要求所有新算法必须在所有指标上同时超过 C2。

根据算法研究目的设置主要终点。

### 生成质量型算法

主要指标：

- 合理唯一结构产出。
- 训练集外结构数量。
- 几何多样性。

### 数据效率型算法

主要指标：

- 达到相同生成质量所需的监督 Token。
- 达到相同生成质量所需的 GPU Hours。

### 网络效率型算法

主要指标：

- 参数量。
- 显存。
- 训练 FLOPs。
- 推理延迟。
- 端到端有效结构吞吐。

### 条件控制型算法

主要指标：

- 目标属性代理误差。
- 目标窗口代理命中率。
- 条件响应。

必须注明代理评价限制。

### 重要原则

一个算法可以在某个主要指标上具有明确收益，同时在其他指标上保持预先定义的非劣效。

不要求它在所有指标上全面超过基线。

但也不能通过严重损害其他关键指标换取单一收益。

必须报告质量—多样性—效率的 Pareto 权衡。

---

# 十一、P45-I：统计规范

预先冻结：

- 主要评价指标。
- 最小有意义效应。
- 非劣效护栏。
- 最大训练预算。
- 最大生成请求数。
- 置信区间计算方式。

建议生成质量主指标为：

C2 下合理且唯一结构/全部生成请求。

辅助主指标为：

C0 合理且唯一结构/全部生成请求。

同时允许预先定义独立的数据效率研究问题。

### 判定规则

GO：

主要目标出现可信收益，关键护栏通过。

CONDITIONAL GO：

存在有意义的正向点估计，但当前样本量不足以判断，允许按预注册规则扩大验证。

STOP：

明显退化、无法满足必要护栏、等预算明显劣于强基线，或达到预定最大预算后仍缺少有意义的收益。

INCONCLUSIVE：

统计证据不足，不能确认收益，也不能确认没有收益。

不得再将所有置信区间跨零的结果直接解释为算法无效。

对于单种子试验，必须区分：

- 固定 Checkpoint 的采样不确定性。
- 独立训练 Seed 的模型不确定性。

唯一结构数属于集合级指标，需要在重抽样中重新执行去重统计，不能简单将每个请求视为独立 Bernoulli 唯一性标签。

---

# 十二、P45-J：算法候选排序

至少检索 12 项真实论文和开源项目。

重点覆盖：

- Multi-Token Prediction。
- Future Token Prediction。
- Mamba Hybrid。
- State Space Model。
- Latent Autoregressive Generation。
- Conditional VAE。
- 小型结构化语言模型架构。

记录：

1. 论文名称。
2. 作者。
3. 年份。
4. 发表会议。
5. 正式链接。
6. 代码仓库。
7. 训练代码可用性。
8. 权重可用性。
9. 原始任务。
10. 是否能复用 MatterGPT。
11. 具体技术改动。
12. 预计训练成本。
13. 历史失败机制是否重叠。
14. 可量化收益。
15. 失败风险。

使用以下权重评分：

| 评价维度 | 权重 |
|---|---:|
| 计算机算法属性 | 25% |
| 开源复现便利性 | 20% |
| 实现难度与算力 | 20% |
| 创新性与可解释性 | 15% |
| 实验可量化程度 | 15% |
| 答辩适配性 | 5% |

最终保留一个主方向和最多两个备选。

不得把大量相似的 MTP 参数变体作为不同核心创新点。

---

# 十三、P45-K：资源与执行计划

服务器优先使用 compute-1。

先检查：

```bash
nvidia-smi
lscpu
free -h
df -h
```

不得终止其他运行任务。

新目录：

`experiments/P45_advanced_sequence_architecture/`

### 第一阶段

CPU：

- 历史实验去重。
- 三类算法文献与源码调查。
- MTP 架构实现。
- 权重兼容性。
- 因果性。
- 梯度单元测试。

### 第二阶段

GPU：

- 单卡短时 Benchmark。
- 冻结共同训练预算。
- MLE、参数匹配 MLE 和标准 MTP Pilot。
- 保存完整学习曲线。

建议首轮训练资源上限暂定为 3 GPU·h，具体根据真实 Benchmark 在读取生成结果之前确定。

### 第三阶段

- 统一验证。
- 每臂每种解码完成预定的生成评价。
- 并行 CPU 结构重构。
- 完整统计分析。

### 第四阶段

根据预先冻结的规则，决定是否训练 Event-aligned MTP。

### 第五阶段

分别判断：

- 标准 MTP。
- Event-aligned MTP。
- Mamba Hybrid 可行性。
- Latent Generation 可行性。

本阶段不同时启动 Mamba 和 VAE 完整训练。

---

# 十四、P45 交付物

生成：

1. `reports/P45_historical_failure_audit.md`
2. `reports/P45_mtp_source_audit.md`
3. `reports/P45_mtp_architecture.md`
4. `reports/P45_mtp_implementation_audit.md`
5. `reports/P45_event_aligned_mtp_design.md`
6. `reports/P45_mamba_hybrid_feasibility.md`
7. `reports/P45_latent_generation_feasibility.md`
8. `reports/P45_training_budget.md`
9. `reports/P45_training_curves.md`
10. `reports/P45_mtp_pilot_results.md`
11. `reports/P45_C0_C2_generation_results.md`
12. `reports/P45_diversity_analysis.md`
13. `reports/P45_compute_efficiency.md`
14. `reports/P45_candidate_ranking.md`
15. `reports/P45_novelty_audit.md`
16. `reports/P45_decision.md`
17. `reports/P45_experiment_summary.csv`

保存所有：

- Checkpoint。
- Model Config。
- 新增预测头参数。
- 训练数据清单。
- 训练日志。
- GPU 时间。
- 验证曲线。
- 原始生成 Token。
- 逐样本重构结果。
- 统计脚本。
- SHA256 清单。

---

# 十五、最终必须回答的问题

1. 标准 MTP 是否适合 MatterGPT？
2. 多步预测是否改善共享 Backbone 的自回归建模能力？
3. 是否优于冻结原始模型？
4. 是否优于同预算 MLE？
5. 是否优于参数量匹配 MLE？
6. 是否改善长序列预测？
7. 是否改善 C0/C2 的合理唯一结构产出？
8. 是否保持几何多样性？
9. 是否提高数据效率？
10. Event-aligned MTP 是否具有额外价值？
11. Mamba Hybrid 是否适合当前 SLICES 序列长度？
12. Latent Generation 是否具备可执行的数据基础？
13. 哪个方向最值得进入三 Seed 正式训练？
14. 哪个方向具有独立于 C2 的计算机算法贡献？
15. 如果仍未找到第二创新点，下一步最值得投入的架构是什么？

---

# 十六、严格执行纪律

1. P14—P44 历史文件只读。
2. 不修改原始 C2。
3. 不修改原始 C0。
4. 不开展 DFT。
5. 不扩大材料数据库作为当前主任务。
6. 不重复 P44 的完整事件去噪预训练。
7. 不重复 P35 的 Pointer 输出头。
8. 不将新增辅助监督直接等同于生成收益。
9. 不使用未来 Token 构造当前预测输入。
10. 不使用测试集调整训练超参数。
11. 不将不同目标函数的训练 Loss 直接比较。
12. 不通过增加计算预算制造收益。
13. 不仅依赖冻结 Backbone 的 CPU 探针否决需要端到端训练的网络。
14. 不仅凭 128 条单种子请求否定细微收益。
15. 不只报告最佳 Seed。
16. 不将 Token 多样性当作几何多样性。
17. 不将形成能代理预测当作 DFT。
18. 不将已有 MTP、Mamba 或 VAE 的直接迁移宣称为原创。
19. 必须给出独立的算法机制、强基线和消融实验。
20. 所有失败、STOP 和 INCONCLUSIVE 完整归档。

**本阶段最高优先级：验证 Multi-Token Prediction 能否通过对未来多个 Token 的监督改善 MatterGPT 的内部序列表示及最终生成质量，并研究事件边界对齐是否具有超出标准 MTP 的独立收益。**

研究重点必须保持在计算机算法本身。

现在开始执行 P45。