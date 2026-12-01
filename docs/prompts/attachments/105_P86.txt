# P86：大规模 Transformer 架构与训练机制创新搜索
# Large-Scale Transformer Architecture and Training Innovation Search

## 一、研究目标

项目目录：

`@PROJECT_ROOT@`

毕业论文：

《基于深度学习的材料逆向生成》

研究目标：

找到第二个具有实际生成收益、计算机算法深度和可复现性的 Transformer 创新点。

第一核心算法候选：

**C2：Dynamic Endpoint Reference and Closure-Budget Constrained Decoding。**

第二核心算法：

尚未确定。

当前强训练基线：

- D20000 Conditional MLE。
- D20000 K2 Parallel MTP。

当前强推理基线：

- Frozen MatterGPT。
- Frozen MatterGPT + C2。
- Frozen MatterGPT + C2 + Temperature 1.08。

历史架构实验：

P85 已完成：

- ResFormer。
- Canon-B。
- DenseFormer。
- Gated Attention。

四种架构全部完成工程迁移和训练，但没有达到预注册的第二创新点生成收益门槛。

P85 最终结果：

| 方法 | 联合产出率 | 相对 MLE |
|---|---:|---:|
| MLE | 42.4% | — |
| K2 | 55.0% | +12.6 pp |
| ResFormer | 41.0% | -1.4 pp |
| Canon-B | 40.2% | -2.2 pp |
| DenseFormer | 42.6% | +0.2 pp |
| Gated Attention | 44.4% | +2.0 pp |

Gated Attention 虽然改善验证 NLL，但共同库外合理唯一率下降8.4个百分点。

因此：

1. P85 的四种架构保留为历史实验和对照。
2. 不重新训练相同配置。
3. 不将四种架构直接组合。
4. 不再局限于跨层残差这一类方法。
5. 扩大搜索范围，研究其他尚未尝试的 Transformer 架构和训练目标。

本轮研究问题：

**是否存在其他已经在语言模型中验证有效的 Transformer 架构、信息流机制或训练目标，能够通过针对 SLICES 序列的适配，提高 MatterGPT 的生成能力？**

本轮要求：

- 建立不少于30篇论文的候选文献库。
- 对所有指定候选进行源码核查。
- 尽可能完成全部候选的工程实现。
- 对所有可执行候选开展实际训练 Pilot。
- 不只看验证 NLL，必须评价自由生成。
- 选出最有收益的候选开展独立复验。
- 对有效方法提出针对 SLICES 的进一步改进。

本轮允许进行较大规模的研究。

不要求在某个方法失败后立即停止整个 P86。

但必须控制单个方法的投入，避免把大量 GPU 资源消耗在明显无效的方向上。

---

# 二、历史成果与资源恢复

首先读取以下历史实验：

- P45—P55：MTP、CA-MTP、MuToR 等历史多步预测研究。
- P57—P63：结构记忆、扩散、序列化和辅助目标。
- P68：Conditional Transformer VAE。
- P76—P80：BSP、WiSE-FT、LoRA。
- P81：真实标签数据扩展。
- P82：多目标条件控制。
- P83：K2 等预算复核。
- P85：Transformer 架构横向实验。

重点读取：

`experiments/P85_transformer_architecture_benchmark/`

以及：

`experiments/P82_large_scale_conditional_control_replication/`

恢复：

- MatterGPT 原始预训练权重。
- D20000 监督训练数据。
- MLE Checkpoint。
- K2 Checkpoint。
- Frozen T1.08 参考模型。
- Tokenizer。
- C2 实现。
- P81/P82 共同参考库。
- ALIGNN。
- P0。
- 原始训练配置。
- 训练与推理代码。
- GPU 资源账本。

P14—P85 全部历史结果只读。

不得覆盖历史 Checkpoint。

不得修改原始 C2。

不得重新下载已经具备的训练数据。

不得重复 P85 已经完成的架构实验。

---

# 三、P86-A：建立大规模 Transformer 文献候选库

本轮首先检索2022—2026年 Transformer 相关论文。

目标：

**不少于30篇经过核实的论文。**

重点覆盖以下研究领域：

1. Attention 架构。
2. 跨层信息流。
3. Residual Stream。
4. 局部 Token 建模。
5. 多步预测。
6. 未来信息预测。
7. Transformer 深度与宽度。
8. FFN 与激活函数。
9. 多流网络。
10. 动态计算路径。
11. 自适应训练目标。
12. 结构化序列建模。

每篇论文必须记录：

| 字段 | 要求 |
|---|---|
| 论文名称 | 完整标题 |
| 作者 | 主要作者 |
| 发布时间 | 真实发布日期 |
| 发表地点 | 会议、期刊或预印本 |
| 论文地址 | arXiv、ACL Anthology、会议主页 |
| 官方代码 | GitHub |
| 模型规模 | 原论文参数量 |
| 训练方式 | 从头预训练或微调 |
| 核心机制 | 数学公式与网络结构 |
| 原始收益 | 作者报告的指标 |
| 额外成本 | 参数、FLOPs、显存、训练时间 |
| 权重兼容 | 能否迁移 MatterGPT |
| 任务适配 | 与 SLICES 的联系 |
| 历史去重 | 是否已经在 P14—P85 尝试 |
| 后续空间 | 可以如何针对性改进 |

必须阅读原论文方法部分、消融和实现。

不允许只根据论文标题和摘要判断。

对所有论文的存在性、发表情况、代码仓库和实验结果进行核实。

如果某篇论文：

- 不存在。
- 标题错误。
- 代码链接失效。
- 论文尚未公开完整方法。
- 只有无法验证的宣传性结果。

必须如实标记。

不能编造论文或实验结果。

## A1. 重点检索关键词

Attention：

- Differential Attention。
- Gated Attention。
- Multi-Head Latent Attention。
- Depth-Attention。
- Cross-Layer Attention。
- Attention Residuals。

Residual：

- Hyper-Connections。
- Manifold-Constrained Hyper-Connections。
- Multi-Stream Residual。
- Virtual Width Networks。
- Residual Gating。
- Dynamic Residual Routing。

MTP：

- Adaptive Multi-Token Prediction。
- Multi-Token Prediction Curriculum。
- Future Summary Prediction。
- Register-based MTP。
- Adaptive Prediction Horizon。
- Auxiliary Future Prediction。

Local Modeling：

- Multi-Band Filtering。
- Causal Convolution。
- Local Token Mixing。
- Event-Aware Sequence Modeling。

FFN：

- SwiGLU。
- xIELU。
- Dynamic Tanh。
- Gated FFN。
- Conditional FFN。

不要为了凑够30篇重复检索相同机制的论文。

---

# 四、P86-B：全部指定候选方法

本轮将之前筛选出的候选全部纳入研究。

分为四个实验家族。

## 第一组：跨层信息流与 Residual 架构

### B1. Depth-Attention

论文：

https://arxiv.org/abs/2606.05014

官方代码：

https://github.com/LUMIA-Group/Depth-Attention

研究机制：

使用 Attention 在不同 Transformer 深度之间选择 Key/Value 信息。

核心研究：

- 当前层 Query。
- 不同层 Key。
- 不同层 Value。
- 跨层信息选择。
- 层间特征混合。

重点验证：

不同 Transformer 层是否保存了不同的晶体结构信息，以及深层生成是否能够有效复用浅层信息。

### B2. M3Former

论文：

https://arxiv.org/abs/2611.02436

官方代码：

https://github.com/Kingchet10/m3former

研究机制：

Multi-Role Multi-Group Mixing。

允许 Q、K、V 和 Residual 从不同历史层读取特征，并按隐藏维度组进行独立混合。

重点验证：

- 不同层的 Q/K/V 是否具有不同的信息来源。
- 不同 Head 或隐藏维度组是否需要不同的层间信息。
- 多流融合是否改善结构序列预测。

### B3. DeepCrossAttention

论文：

https://proceedings.mlr.press/v267/heddes25a.html

研究机制：

Depth-wise Cross-Attention。

重点验证：

不同深度特征的动态聚合是否能够提高生成能力。

与 Depth-Attention 和 M3Former 分开实现。

不能将三个方法合并后只做一个实验。

### B4. mHC

论文：

https://proceedings.mlr.press/v306/xie26aa.html

研究机制：

Manifold-Constrained Hyper-Connections。

研究多个 Residual Stream 之间的混合矩阵，并通过双随机约束保持信息流稳定。

重点验证：

- 多路 Residual Stream。
- Sinkhorn-Knopp 约束。
- 残差混合矩阵。
- 梯度稳定性。
- 额外激活内存。

### B5. HiRes

论文：

https://arxiv.org/abs/2610.41711

研究机制：

Residual Width 与 Compute Width 解耦。

重点验证：

在不显著增加实际计算量的情况下，是否可以扩展网络的表示容量。

### B6. Virtual Width Networks（VWN）

论文：

https://arxiv.org/abs/2511.11238

研究机制：

通过虚拟宽度扩展隐藏表示，并使用低成本的计算路径完成训练。

重点验证：

- 虚拟隐藏维度。
- 实际计算维度。
- 表示容量。
- 优化效率。
- 训练显存。

### B7. Attention Residuals

论文：

https://arxiv.org/abs/2603.15031

官方代码：

https://github.com/MoonshotAI/Attention-Residuals

研究机制：

利用 Attention 对历史层表示进行动态加权聚合。

重点验证：

不同深度的特征是否需要动态选择，而不是普通加权平均。

### B8. SATFormer

论文：

https://arxiv.org/abs/2605.03953

官方代码：

https://github.com/SkyeGunasekaran/SATFormer

研究机制：

Selective Adaptive Value Residual。

重点验证：

- 浅层 Value 信息。
- 当前 Token。
- Attention Head。
- 动态门控。
- 结构序列阶段。

注意：

P85 已经测试 ResFormer。

SATFormer 只有在能够确认其动态选择机制与 ResFormer 有实质区别时才进入正式训练。

### B9. Differential Transformer

论文：

https://arxiv.org/abs/2410.05258

研究机制：

Differential Attention。

通过两个注意力分布之差抑制噪声：

\[
\operatorname{DiffAttn}(X)
=
(\operatorname{Softmax}(Q_1K_1^\top)
-
\lambda\operatorname{Softmax}(Q_2K_2^\top))V
\]

实际公式和归一化细节遵循原论文。

重点验证：

- Attention Noise。
- 注意力分布稀疏性。
- Head 信息选择。
- 生成稳定性。
- 结构引用 Token 的预测。

### B10. 其他跨层结构候选

如果 A 阶段找到新的独立方法：

允许补充1—3个候选。

但必须保证机制与上述方法存在清楚区别。

---

## 第二组：多步预测与未来信息学习

这是本轮优先级最高的研究家族之一。

原因：

P82/P83 已经证明 K2 在某些监督预算下有收益。

但是标准 K2 使用固定预测跨度，尚未证明不同结构 Token 应该使用相同的未来预测策略。

### B11. AdaMTP

论文：

https://arxiv.org/abs/2608.00434

研究机制：

Adaptive Multi-Token Prediction。

根据预测熵或不确定性动态决定预测跨度。

重点研究：

- 不同预测距离。
- 预测熵。
- 语义边界。
- 未来 Token 可预测性。
- 辅助预测梯度。

在 SLICES 中重点观察：

- 节点声明。
- U/V 端点引用。
- 周期标签。
- EOS。

不能直接将 Token 类型等同于预测难度。

需要根据实际数据验证。

### B12. MTP Curriculum

论文：

https://aclanthology.org/2025.acl-long.1243/

官方代码：

https://github.com/aynetdia/mtp_curriculum

研究机制：

Multi-Token Prediction Curriculum。

比较：

- Forward Curriculum。
- Reverse Curriculum。
- 标准 K2。
- 标准 MLE。

研究不同训练阶段预测跨度的变化是否能够改善收敛和生成。

### B13. Future Summary Prediction

论文：

https://proceedings.iclr.cc/paper_files/paper/2026/hash/693d7541bd31cca2dcb780abfd8d204c-Abstract-Conference.html

研究机制：

预测未来序列的摘要，而不仅是未来几个 Token。

重点验证：

- 未来局部 Token 预测。
- 未来结构摘要预测。
- 全局结构信息。
- 辅助预测目标。

针对 SLICES，可以研究未来结构摘要：

- 未来节点数量。
- 未来边数量。
- 元素类型分布。
- 周期标签统计。
- 结构序列剩余长度。

必须遵守因果性：

训练阶段允许从真实完整训练序列构造未来摘要作为监督标签。

推理阶段不能将未来真实结构摘要输入生成模型。

如果采用未来结构摘要作为辅助预测目标，必须验证它是否真正提高自由生成能力，而不是只改善摘要预测 Loss。

### B14. MuToR

论文：

https://arxiv.org/abs/2505.10518

官方代码：

https://github.com/nasosger/MuToR

研究机制：

Register-based Multi-Token Prediction。

重点验证：

- Register Token。
- 未来 Token 预测。
- 原始 Token 的因果性。
- 训练阶段与推理阶段的计算区别。

必须先核查 P45—P55 是否已经完成相同实现。

如果历史已有完全相同实验，直接复用历史结果，不重复训练。

### B15. 自适应预测跨度扩展

只有 B11—B14 出现收益后，才允许探索：

- 预测距离自适应。
- 预测目标压缩。
- 未来结构事件预测。
- 多步预测与合法 Token 集合协同。

本轮不直接把这些扩展作为成熟算法复现。

---

## 第三组：局部序列与 Attention 输出建模

### B16. Multi-Band Residual Fusion（MBF）

论文：

https://doi.org/10.1016/j.neucom.2026.134349

研究机制：

在 Attention 输出后使用多尺度因果滤波器，再通过门控融合。

重点验证：

- 局部因果卷积。
- 多尺度滤波。
- Attention Head 输出。
- 局部 Token 依赖。
- 周期边事件信息。

与 Canon 的区别：

Canon 是局部特征融合。

MBF 是 Attention 输出后的多尺度因果滤波。

不得将两者视为相同方法。

### B17. 局部因果滤波扩展

在 MBF 论文和官方实现的基础上，检查是否存在：

- 多尺度因果卷积。
- 深度可分离卷积。
- 频域局部混合。
- 动态滤波核。
- Head-specific Temporal Filtering。

只允许选择一个具有独立理论依据的实现进入实验。

不得无限增加卷积模块。

---

## 第四组：FFN、激活函数与其他架构

### B18. Dynamic Tanh（DyT）

研究机制：

使用动态 Tanh 替代部分 LayerNorm。

重点验证：

- 归一化稳定性。
- 梯度尺度。
- 激活分布。
- 小模型微调稳定性。

### B19. xIELU

研究机制：

使用新的激活函数改善 FFN 的非线性表达。

必须核查原始论文和正式实现。

如果论文或代码无法核实，不允许仅凭名称实现一个自定义激活后声称复现。

### B20. Engram

研究机制：

N-gram 条件记忆模块。

重点验证：

- 局部 Token 序列记忆。
- 隐藏状态条件检索。
- 记忆模块参数。
- 额外推理开销。

针对 SLICES，可以研究局部结构事件记忆。

例如：

- 元素声明组合。
- U/V 引用模式。
- 周期标签组合。

必须防止记忆模块直接复制训练结构。

### B21. SAT/Residual 其他成熟扩展

如果 A 阶段发现其他独立机制，可以补充。

但是不能将同一 Value Residual 机制更换名称后重复列为多个创新点。

---

# 五、P86-C：候选方法分组和实验管理

本轮计划研究至少20个具体候选。

但必须按机制分组，避免将高度相似的方法当作完全独立的创新。

| 实验家族 | 代表候选 |
|---|---|
| 跨层 Attention | Depth-Attention、DeepCrossAttention |
| 多角色层间混合 | M3Former |
| 多流 Residual | mHC、HiRes、VWN |
| Attention Residual | Attention Residuals、SATFormer |
| 差分 Attention | Differential Transformer |
| 自适应 MTP | AdaMTP |
| 训练课程 | MTP Curriculum |
| 全局未来预测 | Future Summary Prediction |
| Register MTP | MuToR |
| 多尺度局部建模 | MBF |
| 归一化 | Dynamic Tanh |
| FFN 激活 | xIELU |
| 条件记忆 | Engram |

P85 已测试：

- ResFormer。
- Canon。
- DenseFormer。
- Gated Attention。

不重新训练相同配置。

这四个方法作为历史对照。

---

# 六、P86-D：源码实现和预训练权重迁移

本轮所有方法必须尽量复用 MatterGPT 预训练权重。

但是不能假设所有架构都可以直接函数保持迁移。

必须逐个判断。

## D1. 函数保持优先

对于新增模块：

- 尽量采用零初始化残差分支。
- 尽量采用单位门控初始化。
- 尽量采用恒等层间混合初始化。
- 保留原始 Embedding。
- 保留原始 Q/K/V。
- 保留原始 FFN。
- 保留原始 LayerNorm，除非候选明确研究归一化替换。

验证：

\[
f_{\mathrm{new}}(x;\theta_0)
\approx
f_{\mathrm{MatterGPT}}(x)
\]

记录：

- 最大 Logits 绝对误差。
- 平均 Logits 绝对误差。
- Validation NLL 差异。
- 生成概率差异。
- KV Cache 一致性。

不能要求不同计算内核和低精度实现必然逐位一致。

### D2. 无法函数保持的架构

例如：

- Differential Attention。
- 大规模 Residual Stream 扩展。
- 归一化方式替换。

如果不能实现严格函数保持：

1. 尝试权重映射。
2. 尝试保留原始主路径。
3. 使用新增分支逐渐参与训练。
4. 记录架构初始化差异。
5. 单独开展有限适配 Pilot。

如果仍然无法可靠迁移：

标记：

`PRETRAINED_TRANSFER_BLOCKED`

但不能因此直接声称该架构无效。

如果确实有必要，可以建立一个小规模随机初始化的匹配对照：

- 相同模型参数规模。
- 相同数据。
- 相同训练 Token。
- 相同计算预算。

从头训练结果与预训练迁移结果必须分开报告。

不能把两种训练设置混在同一个表中比较。

### D3. 统一工程测试

所有可执行方法通过：

1. Checkpoint 加载。
2. Forward。
3. Backward。
4. 梯度非零。
5. 因果性。
6. Padding。
7. KV Cache。
8. 完整415 Token 序列。
9. 增量解码。
10. Checkpoint 保存恢复。
11. C0。
12. C2。
13. 无未来 Token 泄漏。

每种方法单独记录：

- 源码版本。
- Git Commit。
- 原始论文版本。
- 实现差异。
- 参数量。
- 计算量。
- 初始化方式。

---

# 七、P86-E：统一数据和模型基线

使用 P81/P82 封存的：

**D20000 真实监督数据。**

不重新下载数据。

不修改训练数据划分。

不使用伪标签。

统一：

- MatterGPT 初始预训练权重。
- Tokenizer。
- D20000 Manifest。
- 属性条件定义。
- 最大序列长度。
- 训练验证集。
- 形成能目标。
- C2。
- 共同参考库。

主要属性目标：

\[
E_f=-1.00\pm0.35\ \mathrm{eV/atom}
\]

主评价器：

- ALIGNN。

辅助评价器：

- P0。

组成诊断：

- Composition Ridge。

保持 P85 的评价合同。

---

# 八、P86-F：第一轮全部候选实际 Pilot

这是本轮最重要的执行阶段。

**不能只写论文调研报告，必须实际运行可执行候选。**

## F1. 基础对照

每轮都保留：

- Frozen MatterGPT。
- Frozen T1.08。
- D20000 MLE。
- D20000 K2。

其中：

K2 是强训练基线。

MLE 是新增架构的主要基础对照。

## F2. 实验规模

所有经过论文和源码核实、具备可执行实现的候选，均应进入第一轮实际 Pilot。

建议：

- 每个方法1个训练 Seed。
- 最大2000 Updates。
- 保存250、500、1000、2000步。
- 每个方法200—300条独立开发请求。
- 每个方法至少200条全新生成请求进行初步筛选。

如果资源允许，统一提高到300条。

不能让不同候选使用不同请求预算。

所有方法使用相同的训练 Seed 和训练数据。

## F3. 不同方法采用合理的训练目标

不能把所有方法强行套用同一个训练损失。

### 架构类

包括：

- Depth-Attention。
- M3Former。
- DeepCrossAttention。
- mHC。
- HiRes。
- VWN。
- Attention Residuals。
- SATFormer。
- Differential Transformer。
- MBF。
- DyT。
- xIELU。
- Engram。

优先采用原始 MLE 训练合同。

### 多步预测类

包括：

- AdaMTP。
- MTP Curriculum。
- Future Summary Prediction。
- MuToR。

必须保留各自原始方法的训练机制。

对照：

- MLE。
- 标准 K2。

不能因为 K2 的历史表现较好，就故意使用较弱的 MLE 配置。

### 多任务目标类

如果某方法包含多个辅助任务：

分别记录：

- 主任务 Loss。
- 辅助任务 Loss。
- 主任务 Token。
- 辅助任务 Token。
- 额外 Forward。
- 额外 Backward。
- 总训练计算量。

不得将额外计算量隐藏在相同步数中。

## F4. 训练预算

第一轮建议每个方法最多2000 Updates。

但必须根据实际训练速度检查：

- 单步耗时。
- 有效 Token。
- 峰值显存。
- 收敛状态。

如果某种架构单步明显较慢：

可以减少其开发调参范围，但正式比较必须报告实际成本。

不得只给有利架构增加训练预算。

## F5. 独立开发集选步

沿用 P78/P82 的普通早停原则。

所有方法：

- 使用相同开发请求。
- 使用相同验证结构合同。
- 使用相同属性目标。
- 使用相同选择指标。
- 使用相同选步预算。

允许 Step0 被选中。

不得使用正式测试请求选步。

不得使用历史测试请求重新选择 Checkpoint。

---

# 九、P86-G：公平预算和计算成本

本轮采用三种预算。

## G1. 相同主任务 Token

对每种方法记录：

- 有效主任务 Token。
- 辅助预测 Token。
- 有效 Epoch。
- Optimizer Updates。
- 总 Forward。
- 总 Backward。

主要用于比较监督学习效率。

## G2. 相同训练时间

沿用 P83 的 CUDA 更新时钟合同。

建议至少记录：

- 60秒。
- 120秒。

如果某种方法无法在规定时间内完成有效更新：

记录实际情况。

不得使用事后插值 Checkpoint。

## G3. 相同参数规模

记录：

- 原始参数。
- 新增参数。
- 可训练参数。
- 总参数。
- 峰值显存。
- 实际推理延迟。

如果架构增加参数或 FLOPs：

不一定直接淘汰。

但必须说明它获得了什么额外收益。

## G4. 资源账本

记录：

- GPU·h。
- CUDA 更新时钟。
- 同步训练时间。
- 其他任务干扰。
- 峰值显存。
- GPU 推理时间。
- CPU 重构时间。

不得将其他进程的显存和计算消耗归入本实验。

---

# 十、P86-H：统一生成评价

## H1. C2 是主要评价协议

所有候选使用原始 C2。

不修改：

- 合法 Token 集合。
- 动态端点引用。
- 闭合预算。
- EOS。
- CIF 重构。
- 合理性规则。
- StructureMatcher。

所有方法使用完全相同的：

- Temperature。
- Top-k。
- Top-p。
- 最大长度。
- Request Manifest。
- 采样 Seed。

## H2. C0 是辅助诊断

为了判断架构收益是否与 C2 互补：

对所有候选进行有限 C0 自由解码评价。

C0 主要用于区分：

- 原始序列建模能力。
- 结构约束解码后的最终收益。

不能根据 C0 或 C2 哪个结果好看而改变主要评价口径。

如果 C0 改善、C2 下降：

重点检查合法集合内的概率分布。

## H3. 主要指标

\[
Y_{\mathrm{joint}}
=
\frac{
N_{\mathrm{reasonable,unique,novel,proxyhit}}
}{
N_{\mathrm{requests}}
}
\]

即合理、唯一、共同参考库外且命中形成能代理窗口的结构产出率。

全部失败请求进入分母。

同时报告：

- 合理率。
- 合理唯一率。
- 共同库外合理唯一率。
- ALIGNN 联合产出。
- P0 联合产出。
- 代理属性 MAE。
- 训练集匹配率。
- 重复率。
- E2/E3覆盖。
- 几何多样性。
- 验证 NLL。
- Token Accuracy。
- 推理时间。
- CPU 重构成本。

NLL 只是诊断指标。

不能单独用 NLL 改善判定算法有效。

---

# 十一、P86-I：概率分布和生成机制诊断

对于所有出现明显正向或负向结果的架构，开展有限分析。

重点解释 P85 已暴露的问题：

为什么验证 NLL 改善，不一定带来 C2 之后的生成收益？

## I1. 合法集合内概率质量

对于当前位置的完整词表概率：

\[
p_\theta(v\mid x_{<t})
\]

定义当前合法集合：

\[
\mathcal A_t
\]

计算合法 Token 总概率质量：

\[
M_t=
\sum_{v\in\mathcal A_t}p_\theta(v\mid x_{<t})
\]

并分析约束归一化后的分布：

\[
p_{\mathcal A_t}(v)
=
\frac{p_\theta(v)}
{\sum_{u\in\mathcal A_t}p_\theta(u)}
\]

比较：

- MLE。
- K2。
- 有效架构。
- P85 Gated Attention。

重点统计：

- 节点声明。
- U/V 端点引用。
- 周期标签。
- EOS。

## I2. 预测熵

计算：

\[
H_t=-\sum_vp(v)\log p(v)
\]

分别统计：

- 全词表熵。
- 合法集合熵。
- 不同结构事件熵。
- 不同序列阶段熵。

研究哪些方法提高了全词表预测能力，但降低了合法集合中的有效候选分布质量。

## I3. C0/C2 分布差异

检查：

- C0 合理唯一产出。
- C2 合理唯一产出。
- C0 到 C2 的产出变化。
- 约束触发率。
- 被拒绝 Token 概率质量。
- 合法候选的排名变化。

注意：

合法集合概率质量增加不必然意味着结构生成收益增加。

必须和自由生成结果联合解释。

## I4. 机制因果验证

只对有明显收益的架构开展：

- 模块关闭。
- 恒等恢复。
- 局部模块替换。
- 关键参数冻结。

不能仅凭权重范数、注意力图或门控系数宣称机制成立。

---

# 十二、P86-J：第一轮筛选规则

本轮为单 Seed 探索性实验。

目标是找到值得独立复验的候选，不是直接确定论文最终创新点。

## J1. 生成收益

建议候选架构满足以下条件：

- 相对 D20000 MLE，ALIGNN 联合产出提高至少3 pp。
- 配对请求组区间支持正向收益，或者有非常明确的跨指标正向信号。
- P0 不出现明确反向结果。
- 共同库外合理唯一率没有明显下降。
- 结构合理率没有明显下降。

建议库外合理唯一率探索性护栏：

下降不超过2 pp。

## J2. 训练收益

如果架构：

- 等主任务 Token 下提高生成质量。
- 或更少 Token 达到相同性能。
- 或在固定训练时间下获得更高联合产出。

均可保留。

但必须说明收益来自：

- 参数表示能力。
- 优化效率。
- 辅助监督。
- 训练计算量变化。

## J3. 不能只改善 NLL

如果某种架构：

- NLL 明显改善。
- Token Accuracy 改善。
- 但 C0/C2 自由生成无收益。

不得直接放行第二创新点。

应归档为预测能力改善、生成收益未确认。

## J4. 不能以单 Seed 确认创新点

第一轮所有结果均为探索性结果。

只有进入第二轮独立复验后，才可以考虑作为论文核心创新点。

## J5. 候选排名

对所有可执行方法建立统一结果排名：

1. ALIGNN 联合产出。
2. 共同库外合理唯一率。
3. P0 联合产出。
4. 等 Token 性能。
5. 等时间性能。
6. 参数与显存成本。
7. 机制解释能力。
8. 与 C2 的互补性。

最终保留最多3个方法进入第二轮。

如果有两个方法具有高度相似机制：

优先保留一个，避免重复研究。

---

# 十三、P86-K：第二轮独立复验

第一轮完成后：

选出最多3个候选。

对它们进行独立复验。

每个候选：

- 三个新的训练 Seed。
- 使用 D20000。
- 相同初始化。
- 相同数据 Manifest。
- 相同训练合同。
- 相同独立开发请求。
- 每臂500条全新正式测试请求。

建议新 Seed：

- 8601。
- 8602。
- 8603。

正式测试前冻结：

- 选定 Checkpoint。
- 超参数。
- 模型 SHA256。
- 评价 Manifest。
- 主要终点。
- 统计方法。

### K1. 主要比较

每个候选分别与：

- D20000 MLE。
- D20000 K2。
- Frozen T1.08。

进行配对比较。

### K2. 统计分析

使用：

- Seed 级均值。
- Seed 级标准差。
- 训练 Seed 级区间。
- 请求组配对 Bootstrap。
- 训练 Seed 方向一致性。

不能将1500条请求当作1500个独立训练 Seed。

### K3. 复验通过标准

建议：

1. 平均 ALIGNN 联合产出提高至少3 pp。
2. 训练 Seed 方向一致。
3. 训练 Seed 级统计支持正向收益，或存在明确且稳定的其他独立价值。
4. P0 没有明显反向结论。
5. 共同库外合理唯一率通过护栏。
6. 计算成本可接受。
7. 与成熟方法存在明确机制区别。

只有通过复验，才允许继续研究针对 SLICES 的算法改进。

---

# 十四、P86-L：第二创新点的针对性改进

本轮不预先指定最终算法。

根据实际收益选择一个候选进行改进。

允许研究：

### L1. 跨层信息流改进

如果 Depth-Attention、M3Former 或其他跨层机制有效：

研究结构序列不同事件对历史层信息的需求差异。

### L2. 多步预测改进

如果 AdaMTP、MTP Curriculum 或 Future Summary Prediction 有效：

研究 SLICES 结构事件感知的未来预测机制。

### L3. 多尺度局部建模

如果 MBF 有效：

研究不同周期边事件的局部信息传播。

### L4. 多流表示

如果 mHC、HiRes 或 VWN 有效：

研究结构 Token 在不同表示流之间的信息分配。

### L5. 条件记忆

如果 Engram 有效：

研究结构事件记忆与训练集记忆之间的区别，避免简单复制训练结构。

### L6. 改进算法必须有自己的实验

对选定方法：

- 原始成熟算法。
- 针对 SLICES 的改进。
- 关键机制消融。
- 强基线。
- 三 Seed 复验。

不能只因为原始论文方法有效，就把它直接作为自己的原创算法。

---

# 十五、P86-M：执行预算与服务器

服务器：

`compute-2`

优先使用物理 GPU：

**0、6。**

共享模式。

如果其他已授权 GPU 可用，可以在确认资源状态后增加并行任务。

不得独占显卡。

不得终止其他任务。

不得修改其他任务配置。

### 第一轮预算

GPU 初始预算上限：

**12 GPU·h。**

用于：

- 所有候选的工程实现。
- 冒烟测试。
- 单 Seed Pilot。
- 独立开发选步。
- 初步生成评价。
- 必要机制诊断。

### 第二轮预算

最多额外申请：

**12 GPU·h。**

只用于第一轮筛选出的最多3个候选进行独立三 Seed 复验。

第二轮开始前必须生成第一轮阶段报告。

如果没有候选达到基本收益门槛：

不得自动申请第二轮预算。

### 共享运行

启动检查：

```bash
hostname
nvidia-smi
nvidia-smi -L
nvidia-smi pmon -c 1
lscpu
free -h
df -h
```

采用：

- CPU 多进程数据准备。
- GPU 训练队列。
- GPU 推理队列。
- Checkpoint 断点续传。

可以并行，但必须保证显存和设备使用安全。

训练与评价可以分批执行。

不得因为多个方法并行而覆盖不同实验日志。

### 预算不足时

优先保证：

1. 全部候选工程测试。
2. 所有可执行候选的单 Seed Pilot。
3. MLE/K2 强基线。
4. C2 正式生成评价。
5. 第一轮候选排序。

可以减少次要机制分析。

不能只运行部分方法，却宣称已经完成全部候选搜索。

如果个别方法超出预算：

保存当前进度并继续排队。

不得偷偷删除候选。

---

# 十六、P86-N：实验目录与交付

新建：

`experiments/P86_large_scale_transformer_innovation_search/`

P14—P85 全部历史文件只读。

核心报告：

1. `reports/P86_literature_catalog.md`
2. `reports/P86_candidate_deduplication.md`
3. `reports/P86_implementation_status.md`
4. `reports/P86_function_preserving_tests.md`
5. `reports/P86_training_results.md`
6. `reports/P86_generation_results.md`
7. `reports/P86_equal_budget_results.md`
8. `reports/P86_probability_distribution_analysis.md`
9. `reports/P86_candidate_ranking.md`
10. `reports/P86_second_stage_preregister.md`
11. `reports/P86_final_decision.md`
12. `reports/P86_experiment_summary.csv`

保存：

- 论文链接和版本。
- 官方代码地址。
- Git Commit。
- 源码差异。
- 架构配置。
- Checkpoint。
- 参数量。
- 训练日志。
- 开发请求。
- 正式请求。
- SLICES。
- CIF。
- ALIGNN/P0预测。
- 结构匹配。
- Bootstrap。
- GPU/CPU账本。
- SHA256SUMS。

每个候选独立目录。

禁止多个实验共享可变配置文件。

禁止覆盖已有 Checkpoint。

报告中明确区分：

- NOT STARTED。
- IMPLEMENTED。
- ENGINEERING BLOCKED。
- TRAINED。
- EVALUATED。
- STOP。
- CONDITIONAL GO。
- GO。

不得把未完成的实验标记为已验证。

---

# 十七、最终必须提供的结果表

## 表一：候选论文与源码状态

| 方法 | 论文核实 | 官方代码 | 实际实现 | 预训练迁移 | 结论 |
|---|---|---|---|---|---|
| Depth-Attention | | | | | |
| M3Former | | | | | |
| DeepCrossAttention | | | | | |
| mHC | | | | | |
| HiRes | | | | | |
| VWN | | | | | |
| Attention Residuals | | | | | |
| SATFormer | | | | | |
| Differential Transformer | | | | | |
| AdaMTP | | | | | |
| MTP Curriculum | | | | | |
| Future Summary Prediction | | | | | |
| MuToR | | | | | |
| MBF | | | | | |
| Dynamic Tanh | | | | | |
| xIELU | | | | | |
| Engram | | | | | |

如果发现重复机制、历史已经测试或论文无法核实，单独说明，不得伪造实验结果。

## 表二：第一轮实际训练结果

| 方法 | 训练目标 | 选定Step | Validation NLL | 合理唯一率 | 库外唯一率 | ALIGNN联合产出 | P0联合产出 |
|---|---|---:|---:|---:|---:|---:|---:|
| MLE | MLE | | | | | | |
| K2 | K2 | | | | | | |
| Depth-Attention | | | | | | | |
| M3Former | | | | | | | |
| DeepCrossAttention | | | | | | | |
| mHC | | | | | | | |
| HiRes | | | | | | | |
| VWN | | | | | | | |
| Attention Residuals | | | | | | | |
| SATFormer | | | | | | | |
| Differential Transformer | | | | | | | |
| AdaMTP | | | | | | | |
| MTP Curriculum | | | | | | | |
| Future Summary Prediction | | | | | | | |
| MuToR | | | | | | | |
| MBF | | | | | | | |
| Dynamic Tanh | | | | | | | |
| xIELU | | | | | | | |
| Engram | | | | | | | |

## 表三：计算效率

| 方法 | 总参数 | 新增参数 | 有效Token | 辅助Token | 训练GPU·h | 峰值显存 | 推理延迟 |
|---|---:|---:|---:|---:|---:|---:|---:|
| MLE | | | | | | | |
| K2 | | | | | | | |
| 各候选方法 | | | | | | | |

## 表四：C0/C2 差异

| 方法 | C0合理唯一率 | C2合理唯一率 | C0库外唯一率 | C2库外唯一率 | C2联合产出 |
|---|---:|---:|---:|---:|---:|
| MLE | | | | | |
| K2 | | | | | |
| 各候选方法 | | | | | |

## 表五：候选算法排名

| 方法 | 生成收益 | 结构保持 | 属性收益 | 计算成本 | 机制差异 | 是否进入复验 |
|---|---|---|---|---|---|---|
| | | | | | | |

## 表六：最终第二创新点

| 项目 | 结论 |
|---|---|
| 最佳成熟基础算法 | |
| 独立生成收益 | |
| 相对MLE收益 | |
| 相对K2收益 | |
| 主要算法缺陷 | |
| 针对SLICES的改进机制 | |
| 独立复验结果 | |
| 是否值得进入论文第二创新点 | |

---

# 十八、最终必须回答的问题

1. 30篇论文中有哪些真正适合 MatterGPT？
2. 17种指定方法中哪些存在真实且可复现的代码？
3. 哪些方法能够迁移原始预训练权重？
4. 哪些方法需要重新初始化或从头训练？
5. 哪些方法已经被 P14—P85 的历史实验覆盖？
6. 哪些方法在相同主任务 Token 下获得收益？
7. 哪些方法在相同训练时间下获得收益？
8. 哪些方法只改善 NLL，没有改善生成？
9. 哪些方法提高 C0 但降低 C2？
10. 哪些方法提高合理唯一产出？
11. 哪些方法提高共同库外产出？
12. 哪些方法提高 ALIGNN 和 P0 联合产出？
13. 哪些方法与 K2 相比具有独立优势？
14. 哪些方法与 C2 具有互补收益？
15. 哪些方法具有明确的结构序列适配空间？
16. 哪些方法只是成熟算法移植，没有原创价值？
17. 哪些方法值得进行三 Seed 独立复验？
18. 哪些方法值得进一步改进？
19. 最有希望形成第二核心创新点的是哪一种？
20. 如何将成熟架构改进为针对 SLICES 的独立算法？
21. 如果所有候选均无收益，下一步应该转向什么？

---

# 十九、研究纪律

- 不修改 P85 的 STOP 裁决。
- 不重新训练 ResFormer、Canon、DenseFormer、Gated Attention 的相同配置。
- 不修改 C2。
- 不修改 Tokenizer。
- 不修改 D20000 数据集。
- 不修改属性目标窗口。
- 不修改共同参考库。
- 不新增伪标签。
- 不将代理属性评价称为真实 DFT。
- 不将论文原始收益直接外推到 MatterGPT。
- 不将预训练权重适配版本冒充完整原论文复现。
- 不将相似机制重复计为独立候选。
- 不把多个新模块堆叠后无法进行消融。
- 不引入未来 Token 泄漏。
- 不使用正式测试结果选步。
- 不将请求级区间当作训练 Seed 级区间。
- 不以验证 NLL 代替自由生成质量。
- 不只运行最容易实现的几个方法。
- 所有可执行候选都必须尝试。
- 不允许静默跳过任何指定方法。
- 不隐瞒工程失败。
- 不为了获得 GO 修改评价门槛。
- 不超过 GPU 预算。
- 不独占 GPU。
- 不终止其他任务。
- 保留全部阴性结果。

---

# 二十、开始执行

现在正式启动 P86。

首先恢复 P85 的 MatterGPT、D20000、MLE、K2 和评价环境。

随后按照以下顺序：

### 第一阶段：文献与源码核查

建立至少30篇论文的候选库。

完成全部17种指定方法的机制核查、源码核查和历史去重。

### 第二阶段：工程实现

对每一种方法完成：

- 模块实现。
- 权重迁移。
- 初始化。
- Forward/Backward。
- 因果性。
- KV Cache。
- 参数和显存统计。

能实现的全部进入实际 Pilot。

### 第三阶段：全部候选单 Seed Pilot

每个可执行方法使用相同 D20000 数据和独立训练 Seed。

最大2000 Updates。

使用统一开发集选步。

每个候选至少完成200条全新生成请求。

C2 是主要评价协议，C0 为辅助评价。

### 第四阶段：统一比较

比较：

- MLE。
- K2。
- 所有候选方法。

完成：

- 生成收益。
- 结构质量。
- 属性代理收益。
- 等主任务 Token。
- 等训练时间。
- 参数与显存。
- 概率分布。
- 必要机制分析。

### 第五阶段：最优候选独立复验

选出最多3种方法。

使用三个新的训练 Seed。

每臂500条全新正式请求。

完成独立复验。

### 第六阶段：针对 SLICES 的算法创新

根据真实收益选择一个方法。

研究它在节点声明、端点引用、周期边事件和属性条件生成中的具体不足。

提出针对性的架构或训练机制改进。

必须超过原始成熟方法和 K2 强基线。

不能只改变模块名称。

### 最终决策

只有当某个方法同时具有：

1. 明确的成熟论文基础。
2. 在 MatterGPT 上的实际生成收益。
3. 相对强基线的独立优势。
4. 可解释的算法机制。
5. 针对 SLICES 的进一步改进空间。
6. 三 Seed 独立复验结果。

才允许推荐为论文第二核心创新点。

如果所有方法都没有收益：

如实报告全部阴性结果，重新评估是否需要从头预训练专门的小型 Transformer，或者收敛已有论文贡献。

**这次要真正把 Transformer 的不同创新方向都尝试一遍，而不是只做文献调研。**

不要只输出计划。

不要在第一个方法 STOP 后停止。

不要只训练最容易实现的方法。

所有经过核实且技术上可执行的候选都必须进入实际实验。

最终目标：

**从广泛的 Transformer 架构与训练机制中，找到至少一个在 MatterGPT 晶体生成任务上具有实际收益，并能够进一步针对 SLICES 结构序列形成独立算法改进的方向。**