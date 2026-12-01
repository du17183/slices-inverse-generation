# P106：MatterGPT 第二创新点大规模 Transformer 算法搜索与研究方向重构

# Large-Scale Transformer Algorithm Search for MatterGPT Inverse Crystal Generation

## 一、研究背景与目标

项目：

`@PROJECT_ROOT@`

硕士论文：

《基于深度学习的材料逆向生成》

研究目标：

基于 MatterGPT 和 SLICES，研究计算机算法层面的材料逆向生成改进。

目前论文已经积累了大量实验，但第二个独立算法创新点尚未确定。

本轮正式改变研究策略：

**不再围绕已有的 MTP、Pointer、Attention 等模块持续做小幅修改，而是从 MatterGPT 的真实性能瓶颈出发，在更广泛的 Transformer、生成模型、序列优化和推理算法领域寻找有明确收益潜力的创新方向。**

本轮重点不是训练模型，而是完成系统性研究和候选筛选。

最终需要回答：

1. MatterGPT 目前真正的性能瓶颈是什么？
2. P14—P105 已经尝试过哪些算法？
3. 哪些方向已经被充分探索，应该彻底停止？
4. 哪些 Transformer 相关技术尚未在当前 MatterGPT 配置中得到有效验证？
5. 哪些已有论文的算法可以迁移到 SLICES？
6. 哪些方向可能产生独立的计算机算法创新？
7. 哪些方向具有合理的自由生成收益预期？
8. 哪些方法不依赖大规模重新训练？
9. 哪些方法可以与 C2 形成互补？
10. 最值得进入下一阶段的三个候选是什么？

本轮最终目标：

**找到一个与 C2 不重复、有明确数学机制、具有合理自由生成收益预期、能够通过独立实验验证的第二核心算法候选。**

---

# 二、当前论文研究定位

先冻结当前研究定位，防止重复搜索。

| 方法 | 当前定位 | 处理方式 |
|---|---|---|
| C2 | 第一创新点候选：动态约束解码 | 保留 |
| K2 | 强训练基线：Parallel MTP | 保留 |
| PRA | SLICES 结构引用任务适配，L2 | 保留为辅助方法 |
| PRA-K2 | 组合对照 | 不作为最终模型 |
| NIAM | P101 STOP | 不再研究 |
| RCRQ | STOP | 不再研究 |
| ICRA | STOP | 不再研究 |
| 几何可识别性 Transformer | P102 STOP | 不再研究 |
| REVA | P104 STOP | 不再研究 |
| ECML | P105 STOP | 不再研究 |
| BSP | STOP | 不再研究 |
| FixedCoverage | STOP | 不再研究 |
| 通用 MoE/Attention 变体 | 多轮未获得稳定收益 | 不再盲目扩展 |

注意：

上述方法的 STOP 不意味着所有相关领域都不值得研究。

例如：

- NIAM 停止，不代表所有节点身份建模方法都不值得研究。
- REVA 停止，不代表所有结构级训练目标都不值得研究。
- ECML 停止，不代表所有结构级概率建模方法都不值得研究。
- MoE 候选失败，不代表所有稀疏计算或动态计算方法都没有价值。

但新候选必须具有明确不同的数学机制，不能通过重新命名已有失败方法继续实验。

C2 仍是第一创新点候选，而不是免于进一步学术原创性核查的既定结论。

---

# 三、P106-A：完整历史实验审计

这是本轮第一项工作。

必须从真实实验文件中恢复 P14—P105 的研究情况。

不能只依据对话摘要和历史结论。

## A1. 实验目录恢复

项目根目录：

`@PROJECT_ROOT@`

首先扫描：

- experiments/
- reports/
- checkpoints/
- configs/
- manifests/
- logs/
- src/

建立历史实验总索引。

每个实验至少记录：

- 实验编号。
- 实验名称。
- 研究假设。
- 算法机制。
- 对照方法。
- 训练 Seed。
- 训练预算。
- 生成请求数。
- 主要指标。
- 统计区间。
- 最终裁决。
- GPU 消耗。
- 失败原因。
- 是否可以继续研究。

不要因为某个实验只有 STOP 结论就跳过其原始数据。

## A2. 必须重点恢复的历史研究

### 数据与生成基础

- MatterGPT 原始基线。
- P14—P16 数据、解码和训练改进。
- D20000 数据扩展。
- P81/P82 大数据复验。
- P83 K2 等预算验证。

### Transformer 架构

- P85 Transformer 架构搜索。
- P86 大规模架构搜索。
- P87 三 Seed 复验。
- P88 FixedCoverage 机制实验。
- P89 FixedCoverage 三 Seed 复验。
- P90 架构搜索。
- P91 MoE 与 Attention。
- P92 结构化 Transformer。
- P93 PRA-K2。
- P94/P95 PRA 机制和后端归因。

### 新算法方向

- P97 多目标条件生成。
- P98 PRA 算法创新性审计。
- P99 合法端点概率质量。
- P100 节点身份表示。
- P101 NIAM 自由生成。
- P102 周期图几何可识别性。
- P103 等价表示与 Rollout。
- P104 REVA。
- P105 ECML。

## A3. 统一实验历史矩阵

建立：

`reports/P106_historical_experiment_matrix.csv`

至少包含：

| 实验 | 技术方向 | 算法机制 | 训练Seed | 自由生成 | 主要收益 | 失败原因 | 最终裁决 |
|---|---|---|---:|---|---|---|---|

重点区分：

- 单 Seed 探索。
- 三 Seed 独立复验。
- 请求级 Bootstrap。
- Seed 级置信区间。
- Teacher-Forced 评价。
- 自由生成评价。
- 代理属性评价。
- 真实 DFT 评价。

不能将不同实验轮次的请求合并为新的确认性样本。

## A4. STOP 路线的重复研究防护

建立：

`reports/P106_stopped_research_registry.md`

记录每条已经停止的路线：

1. 失败原因。
2. 已经排除的假设。
3. 尚未排除的假设。
4. 如果重新研究，需要出现什么新的证据。
5. 哪些新方法与原方法属于同一机制。
6. 哪些方法具有真正独立的机制。

新候选如果只是对原有 STOP 方法调整参数、换名称或改变损失权重，不得进入候选名单。

---

# 四、P106-B：MatterGPT 全流程性能瓶颈定位

本轮不能一开始就搜索算法。

必须先确认真正值得解决的问题。

## B1. 建立完整生成漏斗

按照当前真实系统建立：

```text
属性条件
    ↓
Transformer 自回归生成
    ↓
SLICES 序列
    ↓
EOS / Parser
    ↓
周期图合法性
    ↓
节点与边约束
    ↓
几何重构
    ↓
唯一 CIF
    ↓
几何合理性
    ↓
共同参考库去重
    ↓
库外合理唯一结构
    ↓
ALIGNN / P0 属性评价
    ↓
联合产出
```

每个阶段都要计算：

- 输入数量。
- 通过数量。
- 失败数量。
- 失败率。
- 失败原因。
- 对最终联合产出的影响。

必须使用统一评价合同。

优先使用 P96 修复后的后端。

## B2. 模型本身的瓶颈

重点研究：

1. Teacher-Forced NLL 是否已经较低，但自由生成仍有明显损失？
2. 模型是否存在过度记忆训练序列的问题？
3. 是否存在训练后期库外结构下降？
4. 是否存在属性条件响应不足？
5. 是否存在多目标之间的性能权衡？
6. 是否存在结构长度偏差？
7. 是否存在 EOS 和序列闭合问题？
8. 是否存在不同结构规模下的泛化差异？
9. 是否存在生成分布过度集中？
10. 是否存在局部 Token 预测和完整结构质量不一致？

必须结合 P14—P105 的实际结果。

不能仅凭理论推测问题存在。

## B3. 解码和搜索瓶颈

研究：

- 单路径 Greedy/Sampling 的局限。
- Top-k/Top-p 的分布截断。
- Temperature 对结构多样性的影响。
- 候选路径之间的相关性。
- 生成失败后能否恢复。
- C2 对搜索空间的限制。
- 是否存在低成本的候选筛选机制。
- 是否能够使用结构反馈进行推理时选择。

## B4. 数据和训练瓶颈

研究：

- D1847 与 D20000 的数据规模差异。
- 标签分布。
- 数据重复。
- 结构曝光量。
- 训练 Token 预算。
- 训练时间。
- 验证 NLL。
- 自由生成质量。
- 训练后期退化。
- 结构和属性之间的训练冲突。

## B5. 属性评价瓶颈

必须明确：

ALIGNN 和 P0 都是代理评价器，不是真实 DFT。

研究：

- 两个代理的分歧。
- 代理对不同组成的误差。
- 代理对不同结构类型的误差。
- 是否存在代理窗口利用。
- 是否存在模型生成超出代理训练分布的结构。
- 哪些结论需要 DFT 才能确认。

不能将代理指标直接称为真实材料属性成功率。

## B6. 瓶颈优先级

对每个问题评分：

- 最终产出影响。
- 证据可靠性。
- 当前可解决程度。
- 与现有方法的差异。
- 实验成本。

输出：

`reports/P106_mattergpt_bottleneck_analysis.md`

`reports/P106_generation_funnel_analysis.csv`

---

# 五、P106-C：Transformer 与生成模型的广泛算法搜索

这是本轮最重要的研究任务。

**至少覆盖8个相互独立的技术方向，核查至少60篇相关论文，提出至少20个具体算法候选。**

不允许把20个候选全部集中在 MTP、Pointer 或 Attention。

以下方向都必须研究。

## C1. Sequence-Level Optimization

研究如何直接优化完整 SLICES 序列或结构级生成质量，而不是只优化 Token 级交叉熵。

重点核查：

- Minimum Risk Training。
- Sequence-Level Training。
- Minimum Bayes Risk。
- Expected Risk Minimization。
- Policy Gradient。
- Self-Critical Sequence Training。
- Differentiable Sequence Objectives。
- Structured Prediction。
- Sequence-Level Reinforcement Learning。

需要回答：

1. 是否可以对完整 SLICES 序列定义可微或可估计的奖励？
2. 是否可以利用 P96 的结构评价结果？
3. 如何避免将欠定结构错误标记为不合理？
4. 如何避免 ALIGNN 代理奖励被模型利用？
5. 是否能够减少 Teacher-Forced 与自由生成的目标差异？
6. 是否需要使用独立 Critic 或 Reward Model？

必须研究真实可行性，不要简单把所有奖励加到 Loss 中。

## C2. Preference Optimization

研究偏好学习是否能够改善 MatterGPT 的生成分布。

重点：

- DPO。
- IPO。
- KTO。
- ORPO。
- SimPO。
- Preference-Based Sequence Optimization。
- Ranking Loss。
- Pairwise Structured Preference Learning。
- Contrastive Preference Learning。

研究：

- 如何构造晶体结构偏好对？
- 是否可以使用合理性、唯一性、新颖性建立偏好？
- 是否可以在相同组成或相近结构条件下构造公平偏好？
- 是否需要专家数据？
- 是否可以使用历史生成结果？
- 如何避免模型只偏好更容易重构的结构？
- 如何避免代理属性误差污染偏好标签？

重点判断：

偏好优化是否能够比继续 MLE 微调更好地保留库外结构和结构多样性。

## C3. Inference-Time Search and Test-Time Compute

研究不修改 Backbone，通过更好的推理算法提高有效产出。

重点：

- Diverse Beam Search。
- Best-of-N。
- Sequential Monte Carlo。
- Particle Filtering。
- Monte Carlo Tree Search。
- Lookahead Decoding。
- Speculative Search。
- Adaptive Compute。
- Self-Consistency。
- Candidate Reranking。
- Verifier-Guided Search。
- Constrained Search。

需要特别研究：

如何在 C2 合法约束下开展多路径搜索。

如何让不同候选共享 Transformer KV Cache。

如何避免所有候选在早期 Token 就高度相关。

如何利用 P96 重构结果进行候选筛选。

如何控制推理成本。

如何避免将欠定结构族误判为失败。

重点回答：

是否可以在不重新训练模型的情况下，提高每 GPU 小时的合理唯一晶体产出？

## C4. Energy-Based and Verifier-Guided Generation

研究能量模型、验证器引导和结构反馈。

重点：

- Energy-Based Models。
- Plug-and-Play Language Models。
- Classifier Guidance。
- Classifier-Free Guidance。
- Contrastive Decoding。
- Verifier-Guided Generation。
- Reward-Guided Search。
- Reranking with Learned Energy。
- Neural Scoring Functions。

研究：

1. 是否可以建立轻量级结构评分模型？
2. 是否能够区分结构合法性、几何合理性和属性目标命中？
3. 如何防止代理模型被利用？
4. 是否可以将评分用于候选排序，而不是直接修改生成概率？
5. 是否可以降低额外训练成本？

不能直接将 ALIGNN 的预测值当作无误差真实奖励。

## C5. Conditional and Multi-Objective Generation

这是 MatterGPT 的核心任务之一。

重点研究：

- Classifier-Free Guidance。
- Conditional Flow/Score Guidance 的离散生成适配。
- Multi-Objective Optimization。
- Pareto Front Learning。
- Conditional Disentanglement。
- Attribute-Controlled Generation。
- Factorized Conditional Modeling。
- Test-Time Guidance。
- Multi-Task Conflict Optimization。
- Gradient Surgery。

重点检查：

P97 已经证明模型可以响应多个形成能目标，但 PRA-K2 没有超过 K2。

现在要寻找真正改善属性控制和结构质量权衡的机制。

研究：

- 形成能与带隙联合控制。
- 条件输入与结构生成之间的解耦。
- 多目标梯度冲突。
- 属性条件响应校准。
- 条件目标分布外推。
- 目标之间的 Pareto 权衡。

不能简单增加一个属性 Head 就称为创新。

## C6. Training Dynamics and Optimization

重点研究训练过程中的：

- 概率集中。
- 训练后期库外结构下降。
- 数据规模与曝光量关系。
- MLE 和 K2 的训练效率。
- 训练稳定性。
- 梯度冲突。
- 参数更新干扰。
- 过拟合与遗忘。

相关方法：

- SAM。
- ASAM。
- Lookahead Optimizer。
- Lion。
- Sophia。
- Adafactor。
- Shampoo。
- Muon。
- EMA。
- SWA。
- Stochastic Weight Averaging。
- Model Soup。
- Checkpoint Averaging。
- Fisher-Based Regularization。
- Orthogonal Gradient Updates。

重点不是简单替换优化器。

必须分析这些方法是否针对 P81/P82/P77 已经发现的真实问题。

## C7. Latent and Hierarchical Generation

研究是否可以将复杂 SLICES 生成拆成不同层次。

重点：

- Hierarchical Autoregressive Models。
- Latent Variable Models。
- Discrete Latent Codes。
- VQ-VAE。
- Residual Quantization。
- Hierarchical Transformers。
- Coarse-to-Fine Generation。
- Graph-Level Planning。
- Latent Structure Planning。
- Two-Stage Generation。

研究：

1. 是否先生成结构级规划，再生成 SLICES？
2. 是否可以将周期图结构信息压缩成潜在表示？
3. 如何保证潜在规划与最终序列一致？
4. 是否增加了新的训练难点？
5. 是否能够利用现有 D20000 数据训练？
6. 是否与 C2 的局部约束形成互补？

## C8. Alternative Transformer Architectures

这次不再仅搜索普通 Attention 变体。

重点研究：

- State Space Models。
- Mamba。
- Selective State Space。
- RetNet。
- RWKV。
- Linear Attention。
- Recurrent Memory Transformer。
- Transformer-XL。
- Compressive Transformer。
- Universal Transformer。
- Adaptive Computation Time。
- Recurrent Depth。
- Mixture-of-Depths。
- Dynamic Token Routing。

需要考虑：

MatterGPT 的序列长度、Token 数量、显存、训练吞吐和结构依赖。

不能只因为某个模型在语言任务上很强，就直接认为适合 SLICES。

## C9. Structured Prediction and Constraint Learning

研究：

- Differentiable Constraints。
- Structured Prediction。
- Constraint Propagation。
- Neural Algorithmic Reasoning。
- Differentiable Optimization。
- Structured Loss。
- Graph-Level Auxiliary Objectives。
- Dynamic Programming。
- Constraint-Aware Training。

必须与 C2 区分。

C2 已经处理局部合法 Token、动态端点和闭合预算。

新方向必须解决 C2 没有解决的问题。

不能重新开发 P102 已经 STOP 的几何可识别性路线。

## C10. Data-Centric and Curriculum Learning

研究：

- Hard Example Mining。
- Self-Paced Learning。
- Difficulty-Aware Sampling。
- Curriculum Learning。
- Data Reweighting。
- Active Learning。
- Synthetic Data Selection。
- Deduplication-Aware Training。
- Diversity-Aware Sampling。
- Loss-Aware Sampling。

结合 D20000：

研究不同结构、组成、复杂度和形成能区域是否存在训练覆盖不足。

重点判断：

是否存在比增加训练数据数量更有效的训练数据选择机制。

不能重复 REVA、FixedCoverage 和 BSP 的失败路线。

---

# 六、P106-D：建立至少20个算法候选

从上述方向中提出至少20个具体候选。

至少覆盖8个不同技术家族。

每个候选必须有真实论文或明确的算法依据。

不能只是提出一个名字。

每个候选必须提供：

1. 算法名称。
2. 所属技术家族。
3. 原始论文。
4. 原始数学目标。
5. 核心计算流程。
6. 与 MatterGPT 的结合方式。
7. 解决的具体历史瓶颈。
8. 与 C2 的关系。
9. 与 K2 的关系。
10. 与 PRA 的关系。
11. 需要修改的模型部分。
12. 是否需要重新训练。
13. 是否能够复用现有 Checkpoint。
14. 需要什么训练数据。
15. 需要多少计算资源。
16. 预期自由生成收益。
17. 潜在负面影响。
18. 最小化验证实验。
19. 明确 STOP 条件。
20. 是否存在已有工作覆盖。

建立：

`reports/P106_algorithm_candidate_catalog.csv`

候选必须真实存在，或明确标记为基于已有方法提出的新适配设计。

不能把一个尚未验证的组合算法写成已经存在的论文。

---

# 七、P106-E：至少60篇论文系统性调研

本轮至少核查60篇高相关论文。

每个主要技术家族至少5篇。

重点覆盖：

1. Sequence-Level Optimization。
2. Preference Optimization。
3. Inference-Time Search。
4. Energy-Based/Verifier-Guided Generation。
5. Conditional Generation。
6. Training Dynamics。
7. Latent/Hierarchical Generation。
8. Alternative Transformer Architectures。
9. Structured Prediction。
10. Curriculum/Data-Centric Learning。

优先选择：

- NeurIPS。
- ICML。
- ICLR。
- ACL。
- EMNLP。
- NAACL。
- CVPR。
- ICCV。
- ECCV。
- AAAI。
- IJCAI。
- Nature Machine Intelligence。
- Nature Communications。
- 相关材料生成顶级期刊。

也要研究真正相关的 arXiv 预印本。

### 文献记录要求

每篇记录：

| 字段 | 内容 |
|---|---|
| Paper ID | 唯一编号 |
| Title | 完整标题 |
| Authors | 作者 |
| Year | 年份 |
| Venue | 会议/期刊 |
| Publication Status | 已发表/预印本 |
| DOI/arXiv | 原文地址 |
| Official Code | 官方代码 |
| Algorithm Family | 技术方向 |
| Mathematical Objective | 数学目标 |
| Core Mechanism | 核心机制 |
| Training Cost | 训练成本 |
| Inference Cost | 推理成本 |
| Main Results | 主要结果 |
| Limitations | 局限 |
| MatterGPT Relevance | 相关性 |
| Novelty Difference | 与当前项目的差异 |

必须阅读：

- Abstract。
- Method。
- Experiments。
- Ablation。
- Limitations。

不能只通过论文标题和摘要判断。

论文是否已经发表必须核实。

代码地址必须核实。

无法核实的字段标记 UNKNOWN。

不能虚构论文。

不能把同一算法的不同版本当作多篇独立创新工作凑数量。

输出：

`reports/P106_literature_review.md`

`reports/P106_literature_catalog.csv`

---

# 八、P106-F：与 P14—P105 的创新性去重

这是非常重要的任务。

每个候选必须和历史研究进行逐项对比。

## F1. 与 C2 比较

C2 已解决：

- 局部 Token 合法性。
- 动态端点引用。
- 闭合预算。
- EOS 预留。
- 序列约束。

候选不能只是重新设计一个合法 Token Mask。

## F2. 与 K2 比较

K2 已解决：

- 多步辅助预测。
- 多未来位置监督。
- Parallel MTP。

候选不能只是改变 MTP Head 数量或预测跨度。

## F3. 与 PRA 比较

PRA 已解决：

- 历史节点状态检索。
- Pointer 候选。
- Vocabulary/Pointer 融合。

候选不能只是继续增加 Pointer Memory、Query、Key 或 Gate。

## F4. 与其他 STOP 方法比较

必须检查：

- NIAM。
- REVA。
- ECML。
- FixedCoverage。
- BSP。
- SATFormer。
- MegaEMA。
- DenseExperts。
- SwitchMass。
- FIRE。
- CoPE。
- SandwichLN。
- PRA 相关变体。

如果新候选与旧方法数学目标相同：

必须说明是否只是超参数或实现变化。

如果确实存在新机制：

明确写出数学差异。

输出：

`reports/P106_novelty_deduplication.md`

---

# 九、P106-G：候选方向的科学可行性筛选

20个候选不代表都值得训练。

必须建立硬性准入。

## G1. 真实瓶颈支持

候选必须对应至少一个 P14—P105 已经观察到的真实问题。

不能仅凭其他论文的成功结果就迁移。

## G2. 独立算法机制

必须说明：

- 新的优化目标。
- 新的信息流。
- 新的推理算法。
- 新的概率建模机制。
- 新的结构表示。
- 或者新的训练数据利用机制。

至少有一项明确区别。

仅仅修改隐藏维度、Head 数量或 Layer 数量不算足够的算法创新。

## G3. 自由生成收益假设

必须解释：

为什么这个机制有可能提高：

- 合理唯一率。
- 库外合理唯一率。
- 属性联合产出。
- 结构多样性。
- 每单位计算的有效结构产出。

不能只预测 NLL 改善。

## G4. 数据可行性

检查：

- 是否有可靠训练标签。
- 是否需要额外人工标注。
- 是否需要 DFT。
- 是否可以使用现有 D20000。
- 是否存在训练数据泄漏。
- 是否需要生成新数据。
- 是否需要额外代理模型。

## G5. 计算可行性

估算：

- 参数量。
- 可训练参数。
- GPU 显存。
- 训练 Token。
- 更新数。
- GPU 时间。
- 推理延迟。
- CPU 后处理成本。

优先选择可以复用现有 Checkpoint 的方法。

但不能为了省训练成本牺牲算法合理性。

## G6. STOP 条件

每个候选必须预先定义：

- 哪个指标没有改善就停止。
- 哪个机制指标没有变化就停止。
- 哪种负面权衡不可接受。
- 是否允许一次修复。
- 是否需要三 Seed 复验。

输出：

`reports/P106_candidate_feasibility.md`

---

# 十、P106-H：候选评分与 Pareto 排序

每个候选按照以下权重进行综合评分：

| 评价维度 | 权重 |
|---|---:|
| 算法创新性 | 25% |
| 历史瓶颈匹配度 | 20% |
| 自由生成收益潜力 | 20% |
| 证据与可验证性 | 15% |
| 与 C2 的互补性 | 10% |
| 计算成本 | 10% |

评分范围：

0—10分。

必须提供每个评分的依据。

不能凭主观感觉打分。

## H1. 硬性门槛

以下任意一项不通过，不得进入下一阶段：

1. 算法机制与已有方法没有实质差异。
2. 没有明确历史瓶颈支持。
3. 监督数据不可靠。
4. 无法设计公平对照。
5. 无法进行自由生成评价。
6. 与 C2 完全重复。
7. 计算成本超出可用资源。
8. 只能改善局部指标，无法提出生成收益假设。

## H2. 最终候选

最多保留三个。

推荐组合：

- 一个训练目标方向。
- 一个推理算法方向。
- 一个架构或数据学习方向。

不要求必须按这种组合选择。

如果最好的三个候选都属于同一技术家族，也必须解释原因。

输出：

`reports/P106_candidate_ranking.md`

---

# 十一、P106-I：为前三名候选设计最小验证实验

本轮不训练。

但是必须给每个候选设计一份完整的下一阶段实验方案。

## I1. 研究假设

明确写出：

当前方法的具体缺陷是什么？

新算法如何解决？

为什么预计自由生成会改善？

## I2. 最小对照

至少包含：

- Frozen MatterGPT。
- MLE。
- K2。
- C2。
- 候选算法。

如果候选是推理算法：

应与相同 Checkpoint、相同计算预算的标准推理方法比较。

如果候选是训练算法：

必须匹配训练 Token、更新数或 CUDA 时间。

如果候选是架构算法：

必须控制参数量和 FLOPs。

## I3. 评价协议

统一：

- P96 重构后端。
- 共同参考库。
- 形成能目标。
- 合理性阈值。
- C2。
- 请求 Manifest。
- 失败分母。

主要评价：

1. 合理唯一率。
2. 共同库外合理唯一率。
3. CIF 成功率。
4. E2/E3 覆盖。
5. ALIGNN 联合产出。
6. P0 联合产出。
7. 每 GPU 分钟合理唯一结构。

属性指标必须明确是代理评价。

## I4. 训练 Seed

预先设计：

- 开发 Seed。
- 正式训练 Seed。
- 独立生成请求。
- 独立验证集。
- 最终测试集。

不能使用正式测试集选择 Checkpoint。

## I5. 机制验证

每个候选必须至少提供一个能够直接验证核心假设的机制指标。

例如：

如果优化的是序列级风险，就需要直接报告结构级奖励和风险变化。

如果优化的是偏好，就需要报告偏好一致性和自由生成分布变化。

如果优化的是推理搜索，就需要报告候选相关性、搜索覆盖和单位计算有效产出。

不能只有最终成功率表。

## I6. 资源预算

为每个候选估算：

- GPUh。
- CPU 时间。
- 显存。
- 训练时间。
- 生成时间。
- 数据存储。

不能自动启动下一阶段训练。

输出：

`reports/P106_top3_experiment_designs.md`

---

# 十二、P106-J：重点研究的算法候选方向

本轮特别要求优先研究以下方向，但不预设它们一定胜出。

### J1. Minimum Risk / Sequence-Level Optimization

研究如何直接优化完整晶体结构的质量。

重点判断：

能否利用周期图、CIF 重构和合理唯一结构作为序列级目标。

### J2. Preference Optimization

研究是否可以利用历史生成的：

- 合理结构。
- 不合理结构。
- 重复结构。
- 库外结构。
- 属性代理命中结构。

建立结构级偏好训练。

注意避免把后端欠定误判为不合理。

### J3. Test-Time Search

研究是否可以在冻结 MatterGPT 的情况下，通过多路径采样、搜索和候选重排提高有效结构产出。

这是最值得优先考虑的低训练成本方向之一。

### J4. Verifier-Guided Generation

研究如何利用独立结构验证器指导候选选择。

特别区分：

- Parser。
- 周期图验证。
- 几何重构。
- 合理性。
- 属性代理。

不能让一个评价器同时承担所有任务。

### J5. Property Guidance

研究如何在不同形成能和带隙目标之间实现更稳定的条件控制。

重点检查 P97 暴露的条件响应权衡。

### J6. Hierarchical Generation

研究先生成高层结构计划，再生成 SLICES 的两阶段生成方法。

重点判断是否能减少早期错误传播和复杂结构生成困难。

### J7. Optimization and Training Dynamics

研究是否可以通过优化方法、权重平均或训练策略解决后期库外结构下降。

必须与 P77—P82 的真实结果结合。

### J8. Alternative Sequence Models

研究 Mamba、RetNet、RWKV、Transformer-XL、Recurrent Memory 等不同序列建模机制。

必须先评估 MatterGPT 的序列长度和计算瓶颈。

不能只做模型名称替换。

---

# 十三、P106-K：明确不允许做的事情

本轮禁止：

- 重新启动 NIAM。
- 重新启动 RCRQ。
- 重新启动 ICRA。
- 重新启动 REVA。
- 重新启动 ECML。
- 重新启动几何可识别性路线。
- 重新进行无目的的 Pointer 搜索。
- 继续增加 MTP Head。
- 继续增加 Attention Head。
- 继续增加 Gate。
- 继续增加 MoE 专家。
- 重复 P85—P92 已完成的架构搜索。
- 重复 P93—P101 的主要对照。
- 只凭 NLL 下降判定创新成功。
- 只凭 Teacher-Forced Top-k 判定生成改善。
- 把 ALIGNN/P0 当作真实 DFT。
- 将后端失败当作模型失败。
- 将参数化结构族直接计为不合理晶体。
- 通过事后调整评价门槛制造 GO。
- 虚构论文、实验或代码。
- 将现有方法重新命名包装为原创算法。

如果某个方向与已有 STOP 方法相似：

必须先证明数学机制不同，否则不得进入候选名单。

---

# 十四、P106-L：资源和执行限制

服务器：

`compute-2`

本轮：

CPU Only。

GPU 预算：

**0 GPU·h。**

不允许：

- GPU Forward。
- GPU 训练。
- 新模型生成。
- 新 CIF 批量重构。
- ALIGNN/P0 新推理。
- DFT。

允许：

- 历史实验数据分析。
- 源码阅读。
- CPU 统计。
- 文献检索。
- 数学推导。
- 复杂度估算。
- 小规模 CPU 原型。
- 候选算法设计。

如果历史数据缺失：

标记 NOT AVAILABLE。

不能通过新 GPU Forward 补齐。

如果某篇论文无法找到原始全文：

标记 LIMITED EVIDENCE。

不能仅根据搜索摘要编写详细算法。

不独占 CPU。

不终止其他任务。

不修改其他任务配置。

---

# 十五、P106-M：交付目录

新建：

`experiments/P106_second_innovation_large_scale_search/`

P14—P105 全部历史文件只读。

目录：

```text
P106_second_innovation_large_scale_search/
├── manifests/
│   ├── P106_historical_experiment_manifest.csv
│   ├── P106_literature_manifest.csv
│   └── P106_algorithm_candidate_manifest.csv
├── src/
│   ├── historical_bottleneck_analysis.py
│   ├── candidate_scoring.py
│   ├── literature_deduplication.py
│   └── compute_estimation.py
├── reports/
│   ├── P106_historical_experiment_matrix.md
│   ├── P106_stopped_research_registry.md
│   ├── P106_mattergpt_bottleneck_analysis.md
│   ├── P106_generation_funnel_analysis.md
│   ├── P106_literature_review.md
│   ├── P106_algorithm_candidate_catalog.md
│   ├── P106_novelty_deduplication.md
│   ├── P106_candidate_feasibility.md
│   ├── P106_candidate_ranking.md
│   ├── P106_top3_experiment_designs.md
│   ├── P106_compute_budget.md
│   ├── P106_final_decision.md
│   └── P106_next_stage_recommendation.md
├── data/
├── figures/
├── logs/
└── SHA256SUMS
```

核心 CSV：

- `P106_historical_experiment_matrix.csv`
- `P106_generation_funnel_analysis.csv`
- `P106_literature_catalog.csv`
- `P106_algorithm_candidate_catalog.csv`
- `P106_candidate_ranking.csv`
- `P106_compute_estimates.csv`
- `P106_novelty_comparison.csv`

必须保存：

- 原始文件 SHA256。
- 源码版本。
- 论文原始地址。
- DOI/arXiv。
- 官方代码链接。
- 候选算法公式。
- 历史数据来源。
- 评分依据。
- CPU 资源账本。
- 最终 SHA256SUMS。

---

# 十六、最终必须提供的结果表

## 表一：历史研究总览

| 技术方向 | 已尝试方法 | 成功证据 | 失败原因 | 是否继续 |
|---|---|---|---|---|
| MTP | | | | |
| Pointer | | | | |
| Attention | | | | |
| MoE | | | | |
| 等价表示 | | | | |
| 结构约束 | | | | |
| 属性控制 | | | | |
| 训练动态 | | | | |
| 推理搜索 | | | | |
| 其他 | | | | |

## 表二：MatterGPT 当前瓶颈

| 瓶颈 | 历史证据 | 影响阶段 | 当前方法是否解决 | 研究价值 |
|---|---|---|---|---|
| 结构不合理 | | | | |
| 重构失败 | | | | |
| 库外结构不足 | | | | |
| 属性条件控制 | | | | |
| 序列生成稳定性 | | | | |
| 训练后期退化 | | | | |
| 推理吞吐 | | | | |
| 结构多样性 | | | | |
| 长序列依赖 | | | | |
| 其他 | | | | |

## 表三：至少20个算法候选

| 编号 | 方法 | 技术家族 | 原始论文 | 解决的瓶颈 | 与C2差异 | 创新潜力 | 预期收益 |
|---|---|---|---|---|---|---|---|
| C01 | | | | | | | |
| C02 | | | | | | | |
| ... | | | | | | | |
| C20 | | | | | | | |

## 表四：候选综合评价

| 候选 | 创新性 | 历史证据 | 生成收益潜力 | 可验证性 | 与C2互补性 | 成本 | 综合分 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Top 1 | | | | | | | |
| Top 2 | | | | | | | |
| Top 3 | | | | | | | |

## 表五：前三名实验设计

| 候选 | 最小实验 | 对照方法 | 主要终点 | 机制指标 | GPU预算 | STOP条件 |
|---|---|---|---|---|---:|---|
| Top 1 | | | | | | |
| Top 2 | | | | | | |
| Top 3 | | | | | | |

---

# 十七、最终必须回答的25个问题

1. P14—P105 中哪些算法真正提高了自由生成质量？
2. 哪些算法只提高了局部预测指标？
3. 当前 MatterGPT 最大的三个性能瓶颈是什么？
4. 哪些瓶颈来自模型，哪些来自数据、解码或重构后端？
5. 目前的生成漏斗中，损失最大的阶段是什么？
6. C2 已经解决哪些问题？
7. K2 已经解决哪些问题？
8. PRA 已经解决哪些问题？
9. 哪些问题目前没有有效解决方案？
10. 是否有成熟的 Sequence-Level Optimization 方法值得迁移？
11. 是否有 Preference Optimization 方法适合晶体生成？
12. 是否可以通过 Test-Time Search 提高有效结构产出？
13. Verifier-Guided Generation 是否比增加模型参数更值得研究？
14. Property Guidance 是否能够改善多目标控制？
15. 是否存在训练后期库外结构下降的更好解决方法？
16. Hierarchical Generation 是否适合 SLICES？
17. 是否有必要研究 Mamba、RetNet、RWKV 等不同序列架构？
18. Structured Prediction 是否存在独立于 C2 的算法空间？
19. 哪些方法可以复用现有 Checkpoint？
20. 哪些方法需要完整重新训练？
21. 至少20个候选中，哪些只是已有算法迁移？
22. 哪些候选真正具有新的计算机算法机制？
23. 哪些候选有明确的自由生成收益假设？
24. 最值得进入 P107 的三个方向是什么？
25. 如果没有候选通过准入，下一步应该如何改变研究问题？

---

# 十八、最终研究决策

本轮不要求必须选出创新点。

必须允许以下结果：

### GO

至少有一个候选：

- 有明确历史瓶颈支持。
- 具有独立算法机制。
- 有可靠监督或训练信号。
- 有明确自由生成收益假设。
- 与 C2 不重复。
- 可以通过公平实验验证。

允许进入 P107 小规模 Pilot。

### CONDITIONAL GO

候选有明确机制和历史证据，但存在一项可解决的数据或工程限制。

允许先解决该限制，不允许直接启动完整训练。

### STOP

所有候选都只是已有方法的简单迁移，或没有合理的自由生成收益预期。

停止当前搜索方向，重新评估论文研究问题。

### INCONCLUSIVE

历史证据不足，无法准确判断瓶颈或候选价值。

必须指出缺少什么数据。

不得为了给出结果而强行选出前三名。

---

# 十九、开始执行

现在正式启动 P106。

服务器：

`compute-2`

模式：

CPU Only。

GPU 预算：

**0 GPU·h。**

第一阶段：历史恢复。

1. 扫描 P14—P105。
2. 恢复全部实验报告和关键原始结果。
3. 建立历史实验矩阵。
4. 建立 STOP 路线登记。
5. 识别已经充分探索的技术方向。

第二阶段：性能瓶颈。

1. 重建 MatterGPT 生成漏斗。
2. 分析结构生成失败。
3. 分析属性控制。
4. 分析库外结构。
5. 分析训练动态。
6. 分析推理成本。
7. 区分模型、数据、解码和后端问题。
8. 形成瓶颈优先级。

第三阶段：大规模算法搜索。

1. 覆盖至少8个技术家族。
2. 检索至少60篇相关论文。
3. 提出至少20个算法候选。
4. 建立数学机制对照。
5. 与 P14—P105 去重。
6. 核查原始论文和官方代码。
7. 评估计算成本。
8. 评估自由生成收益潜力。

第四阶段：候选筛选。

1. 为20个候选评分。
2. 排除与历史 STOP 方法重复的候选。
3. 排除没有可靠监督的候选。
4. 排除只改善局部 NLL 的候选。
5. 排除与 C2 完全重复的候选。
6. 最多保留三个候选。

第五阶段：实验设计。

对前三名分别制定：

- 明确数学公式。
- 训练目标。
- 网络或推理流程。
- 数据需求。
- 公平对照。
- 三 Seed 实验方案。
- 自由生成评价。
- GPU 预算。
- STOP 条件。

第六阶段：最终裁决。

明确给出：

- 当前 MatterGPT 最值得解决的瓶颈。
- 最有潜力的三个算法候选。
- 最推荐的一个候选。
- 是否值得进入 P107。
- 预计训练资源。
- 预计实验周期。
- 可能的论文创新点表述。

**本轮不训练、不生成、不运行新的代理模型，不消耗 GPU。**

如果某个候选仅仅是已有论文方法的直接迁移，必须如实标记。

如果某个候选没有明确的自由生成收益假设，不得进入前三名。

如果20个候选都没有足够创新性，允许 STOP。

最终目标不是凑出一个新的 Transformer 模块，而是找到一个真正值得投入硕士论文的第二算法创新点。

**这次请优先寻找能够改变 MatterGPT 训练目标、结构级优化方式、条件生成机制或推理算法的研究，而不是继续堆叠 Attention、Pointer、MTP 和 Gate。**