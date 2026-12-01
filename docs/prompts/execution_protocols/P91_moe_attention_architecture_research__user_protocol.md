# P91：MoE 专家网络与 Attention 机制深度探索及组合实验
# Mixture-of-Experts and Attention Architecture Research for MatterGPT

## 一、研究目标

项目：

`@PROJECT_ROOT@`

毕业论文：

《基于深度学习的材料逆向生成》

当前第一创新点候选：

C2：Dynamic Endpoint Reference and Closure-Budget Constrained Decoding。

第二创新点：

尚未确定。

本轮研究重点：

**不再主要研究 MTP，而是深入研究 Transformer 的 FFN/MoE 和 Attention 两大核心组件。**

本轮目标：

1. 找到能够在 MatterGPT 上产生实际收益的 MoE 架构。
2. 找到能够改善 MatterGPT 自注意力机制的架构。
3. 区分模型容量增加与架构机制带来的真实收益。
4. 验证专家网络是否能够学习不同的晶体结构模式。
5. 验证 Attention 改进是否改善节点引用、周期边事件和属性条件建模。
6. 找到有收益的组件后开展跨组件组合实验。
7. 最终提出针对 SLICES 晶体序列的独立架构改进。

本轮不预先认定 MoE 或 Attention 一定有效。

所有结论必须由实际训练和自由生成实验支持。

---

# 二、历史实验与强基线

首先读取 P85—P90 的核心报告和实际源码。

重点：

- P85 Transformer Architecture Benchmark。
- P86 Large-Scale Transformer Innovation Search。
- P87 Positive Transformer Candidate Replication。
- P88 AdaMTP Structure-Aware Mechanism。
- P90 Beyond-MTP Transformer Component Search。

尤其读取：

`experiments/P90_beyond_mtp_transformer_component_search/reports/P90_final_decision.md`

`experiments/P90_beyond_mtp_transformer_component_search/reports/P90_experiment_summary.csv`

`experiments/P90_beyond_mtp_transformer_component_search/reports/P90_equal_budget_results.md`

`experiments/P90_beyond_mtp_transformer_component_search/reports/P90_literature_catalog.md`

### 2.1 P90 结果

| 方法 | ALIGNN联合产出 | 相对MLE |
|---|---:|---:|
| MLE | 53.00% | — |
| K2 | 54.00% | +1.00 pp |
| FIRE | 55.33% | +2.33 pp |
| CoPE | 54.67% | +1.67 pp |
| SandwichLN | 54.00% | +1.00 pp |
| DenseExperts | 56.33% | +3.33 pp |

DenseExperts：

- P90 联合产出最高。
- 请求级95% CI为 [+0.52,+6.19]。
- P0 联合产出为36.67%。
- 合理唯一率87.33%。
- 等主任务 Token 差值为 -2.00 pp。
- 估计矩阵运算量增加23.4%。

P90 最终裁决为 PILOT STOP。

但 DenseExperts 的正向信号值得进一步研究。

必须读取其真实源码、参数量、激活参数量、专家配置和计算图。

不能将 DenseExperts 直接等同于标准 Sparse MoE。

### 2.2 当前训练基线

使用：

- Frozen MatterGPT。
- Frozen MatterGPT T1.08。
- D20000 MLE。
- D20000 K2 Parallel MTP。

P87 K2：

三 Seed 平均联合产出55.00%。

P88 FixedCoverage：

单 Seed 联合产出59.67%，等待 P89 独立复验。

本轮架构研究主要使用 MLE 作为训练对照，K2 作为强训练基线。

FixedCoverage 暂不纳入 P91 的主实验，以免同时改变网络结构和训练目标。

---

# 三、P91-A：MatterGPT 架构与 FFN 实现审计

首先检查当前真实模型，而不是假设它使用标准 GPT 架构。

读取实际源码、配置和 Checkpoint。

记录：

### A1. Attention

- QKV 投影。
- Head 数量。
- Head Dimension。
- Attention Score。
- Softmax。
- Attention Dropout。
- Output Projection。
- 是否存在 QK-Norm。
- 是否存在 Head Mixing。
- 是否存在额外门控。

### A2. FFN

- FFN Hidden Dimension。
- Expansion Ratio。
- 激活函数。
- 是否使用 GELU。
- 是否使用 SwiGLU。
- 是否使用 GEGLU。
- 是否存在 FFN Gate。
- FFN 参数占比。
- FFN FLOPs 占比。

### A3. 模型规模

记录：

- Transformer 层数。
- Hidden Dimension。
- 总参数量。
- Embedding 参数量。
- Attention 参数量。
- FFN 参数量。
- Output Head 参数量。
- 每层参数分布。

### A4. 容量审计

重点检查 P90 DenseExperts：

1. 总参数量是多少？
2. 激活参数量是多少？
3. 每个 Token 实际调用多少专家？
4. 是否所有专家均参与 Forward？
5. 是否存在参数量增加但没有有效稀疏计算的情况？
6. FLOPs 增加23.4%的具体原因是什么？
7. 额外收益是否来自容量，而不是 MoE 路由？

输出：

`reports/P91_mattergpt_ffn_attention_audit.md`

`reports/P91_parameter_and_compute_breakdown.csv`

P90 的历史模型不得覆盖。

---

# 四、P91-B：MoE 文献与算法研究

本轮 MoE 是第一重点。

建立至少15篇与 MoE、稀疏 FFN 和专家路由直接相关的论文库。

重点核查原始论文和官方代码。

## B1. Switch Transformer

论文：

https://arxiv.org/abs/2101.03961

研究：

- Top-1 Router。
- Expert Capacity。
- Load Balancing Loss。
- Token Routing。
- Router Z-Loss。

核心问题：

一个 Token 应该由一个专家处理，还是多个专家共同处理？

## B2. GShard

论文：

https://arxiv.org/abs/2006.16668

研究：

- Top-2 Gating。
- Expert Parallelism。
- Auxiliary Load Balancing。
- 稀疏专家计算。

重点分析其路由和负载均衡实现。

## B3. GLaM

论文：

https://arxiv.org/abs/2112.06905

研究：

- 稀疏专家路由。
- 激活参数量。
- 总参数量与实际计算量的区别。
- 大规模 MoE 训练。

重点学习其公平计算预算比较方式。

## B4. DeepSeekMoE

论文：

https://arxiv.org/abs/2401.06066

研究：

- Fine-Grained Expert Segmentation。
- Shared Experts。
- Routed Experts。
- Expert Specialization。

这是本轮重点候选。

需要研究：

普通 MoE 为什么可能出现专家冗余？

共享专家是否适合承担通用晶体结构信息？

路由专家是否适合处理不同结构模式？

## B5. Expert Choice Routing

论文：

https://arxiv.org/abs/2202.09368

研究：

- Expert Choice。
- Expert-to-Token Assignment。
- 固定专家容量。
- Token 竞争专家。

判断其是否适合结构序列中不同 Token 的不均衡分布。

## B6. Soft MoE

论文：

https://arxiv.org/abs/2308.00951

研究：

- Soft Routing。
- Expert Slots。
- Token/Expert Mixing。
- 连续专家分配。

检查其是否适合较小规模的自回归语言模型。

## B7. 其他 MoE 候选

进一步核查：

- Mixture of Depths。
- Token Choice Routing。
- Expert Choice Routing。
- Shared Experts。
- Fine-Grained MoE。
- Sparse Upcycling。
- Residual MoE。
- Hierarchical MoE。
- Conditional Computation。

其中 Mixture of Depths 归入 Dynamic Depth，不要和 FFN MoE 混为一谈。

所有论文记录：

- 发表状态。
- DOI/arXiv。
- 官方代码。
- 参数量。
- 激活参数量。
- 原论文 Baseline。
- 原论文收益。
- 训练方式。
- 计算成本。
- 对 MatterGPT 的适配性。
- 与 P14—P90 历史实验的区别。

---

# 五、P91-C：MoE 实际实验候选

本轮至少测试以下四种不同的专家网络配置。

如果某种方法与 P90 DenseExperts 高度重复，先复用历史结果，不重新训练完全相同的配置。

### C1. Dense FFN Baseline

原始 MatterGPT FFN。

这是所有 MoE 的主要对照。

保持：

- 相同输入维度。
- 相同输出维度。
- 相同训练数据。
- 相同初始化。
- 相同优化器。

### C2. DenseExperts Capacity Control

使用 P90 已有 DenseExperts 实现。

重点是复核其容量效应。

如果原始 P90 训练配置已经完整，可以复用历史结果。

如需重新运行，使用新 Seed，确保可以与其他 MoE 公平比较。

记录：

- 总参数。
- 激活参数。
- 每 Token 矩阵运算量。
- 实际训练 FLOPs。
- 推理时间。

### C3. Switch-Style Sparse MoE

建议：

- 4个专家。
- Top-1 Routing。
- 小型 Router。
- Load Balancing Loss。
- 原始 FFN 权重迁移。

重点研究：

稀疏专家是否能够在相同或更低激活计算量下改善生成。

### C4. DeepSeekMoE-Style Shared + Routed Experts

建议：

- 1个 Shared Expert。
- 4个 Routed Experts。
- Top-1 或 Top-2。
- 低容量 Router。

具体专家数量根据 MatterGPT 原始 FFN 参数规模确定。

研究：

共享专家是否学习通用结构信息，路由专家是否学习不同的 Token 组合模式。

### C5. Expert Choice MoE

实现原论文的 Expert Choice Routing。

记录：

- 专家容量。
- Token 分配。
- 未分配 Token。
- 多专家处理 Token。
- 负载均衡。

不能把普通 Top-k Token Choice 重新命名为 Expert Choice。

### C6. Soft MoE

实现 Soft MoE 的代表机制。

重点核查：

- Soft Token Assignment。
- Expert Slots。
- 额外矩阵计算。
- 推理延迟。
- 小数据下的稳定性。

如果当前模型规模下 Soft MoE 计算成本明显过高，可以完成工程测试后标记不进入正式 Pilot。

但必须保留失败证据。

### C7. MoE 实验组

正式训练优先：

| 编号 | 方法 |
|---|---|
| M0 | Dense MLE |
| M1 | DenseExperts |
| M2 | Switch Top-1 MoE |
| M3 | Shared + Routed MoE |
| M4 | Expert Choice |
| M5 | Soft MoE |

共6个实验臂。

如果某方法与历史完全重复，不重复训练，保留历史结果并说明 Seed 差异。

---

# 六、P91-D：MoE 权重迁移和初始化

MoE 不能简单随机初始化全部专家后直接微调。

优先研究函数保持迁移。

### D1. 专家复制初始化

对于多个 Routed Experts：

使用原始 Dense FFN 权重复制初始化。

使初始专家函数一致。

如果路由权重归一化后总和为1，理论上可以保持原始 FFN 输出。

### D2. Shared + Routed 初始化

优先保证：

\[
F_{\mathrm{MoE}}(x;\theta_0)
\approx
F_{\mathrm{Dense}}(x)
\]

可以使用：

- 原始 FFN 初始化 Shared Expert。
- Routed Experts 使用原始 FFN 权重或经过严格缩放的副本。
- 新增路由分支采用单位和归一化门控。

具体公式必须与实际专家组合方式一致。

不能在多个专家完全相同的情况下，通过无归一化求和将输出放大。

### D3. 梯度检查

验证：

- Router 梯度。
- 各专家梯度。
- Shared Expert 梯度。
- 负载均衡 Loss 梯度。
- 专家之间的梯度差异。

如果专家始终获得完全相同的梯度，可能无法形成有效分工。

需要检查路由初始化和数据分配。

### D4. 迁移失败处理

如果某个 MoE 结构无法函数保持：

保留原始 Dense FFN 主路径。

通过可控的新增分支逐渐引入专家计算。

但必须标记这是预训练迁移适配版本，不冒充原论文的完整从头训练配置。

---

# 七、P91-E：MoE 结构专属机制评价

本轮不能只看生成率。

必须判断专家是否真的学会了不同的信息处理模式。

### E1. Expert Utilization

计算每个专家被分配的 Token 数量。

\[
u_i=
\frac{N_i}{\sum_jN_j}
\]

记录：

- 平均专家负载。
- 最大负载。
- 最小负载。
- 专家负载方差。
- 专家利用率。

### E2. Router Entropy

\[
H_{\mathrm{router}}
=
-\sum_i u_i\log u_i
\]

注意区分全局负载熵和单 Token Router 熵。

不能仅凭 Router Entropy 高就认定专家分工良好。

### E3. Token Role Analysis

结合 P88 的 Token Role Manifest。

统计不同专家收到的：

- NODE_DECLARATION。
- EDGE_U_ENDPOINT。
- EDGE_V_ENDPOINT。
- PERIODIC_LABEL。
- EOS。
- OTHER。

检查：

不同专家是否出现稳定且可复现的结构 Token 分工。

注意：

Token Role 只用于事后分析。

第一轮普通 MoE 不将真实未来 Token 角色直接输入 Router。

如果未来研究结构感知 Router，只能使用当前可见 Token 和前缀状态。

### E4. Expert Specialization

统计：

- 各专家的输入表示分布。
- 专家输出差异。
- 专家梯度差异。
- 专家参数相似度。
- 不同结构事件上的专家利用率。
- 结构 Token 的预测性能。

如果专家分工仅仅对应 Token 频率，不代表模型真正学会了不同结构知识。

### E5. Expert Collapse

检查：

- Router Collapse。
- Dead Experts。
- Token Dropping。
- 专家负载极度不均衡。
- 专家梯度消失。

如出现专家坍缩，保留原始结果，不通过临时更换评价合同隐藏。

---

# 八、P91-F：Attention 机制研究

第二重点是 Attention。

本轮优先测试两种机制：

1. QK-Norm。
2. Talking-Heads Attention。

如果 P90 或更早实验已经完成相同配置，复用历史结果。

不得重复相同训练配置。

## F1. QK-Norm

论文：

Query-Key Normalization for Transformers。

研究：

对 Query 和 Key 进行归一化。

\[
Q'=\operatorname{Norm}(Q)
\]

\[
K'=\operatorname{Norm}(K)
\]

\[
A=
\operatorname{Softmax}
\left(
\tau Q'K'^\top
\right)
\]

重点：

- 可学习 Temperature。
- Query/Key 范数。
- Attention Entropy。
- Head 分布。
- 长距离节点引用。
- 端点 Token 预测。
- 周期标签预测。

不直接把点积 Attention 换成余弦相似度后宣称完整复现。

### F2. Talking-Heads Attention

论文：

Talking-Heads Attention。

研究：

在 Softmax 前后对 Attention Head 进行线性混合。

\[
A'=W_{\mathrm{pre}}A
\]

\[
O=W_{\mathrm{post}}A'V
\]

具体公式遵循原论文。

初始化：

- Head Mixing 矩阵优先初始化为单位矩阵。
- 初始输出保持原始 Attention。
- 新增参数能够获得有效梯度。

重点：

- Head Diversity。
- Head Correlation。
- 不同结构 Token 的 Head 分工。
- Attention Entropy。
- 端点引用预测。
- C0/C2 生成差异。

### F3. 可选第三种 Attention

只有在源码和文献核实后，才允许选择一个第三种方法。

优先考虑：

- Sigmoid Attention。
- CoPE。
- QK-Norm 的成熟变体。

FIRE、CoPE 已经在 P90 测试过，不重复相同配置。

Differential Transformer 已在 P86 测试，不重复。

SATFormer、Attention Residuals 也不重复。

### F4. Attention 实验组

| 编号 | 方法 |
|---|---|
| A0 | Dense MLE |
| A1 | QK-Norm |
| A2 | Talking-Heads |
| A3 | 可选第三种独立 Attention |

QK-Norm 和 Talking-Heads 分别独立训练。

不能一开始就将二者组合。

---

# 九、P91-G：MoE 与 Attention 组合

这是本轮第二阶段，不是第一阶段直接执行的任务。

必须先确认单独组件有收益。

如果 QK-Norm 和 MoE 都有独立正向收益：

开展：

| 实验 | QK-Norm | MoE |
|---|---|---|
| B0 | OFF | OFF |
| B1 | ON | OFF |
| B2 | OFF | ON |
| B3 | ON | ON |

如果 Talking-Heads 和 MoE 均有收益：

再开展另一组2×2。

### G1. 组合交互效应

\[
I_{AB}=Y_{AB}-Y_A-Y_B+Y_0
\]

报告：

- 单独 A。
- 单独 B。
- 组合 AB。
- 交互效应。
- 请求级区间。
- Seed 级区间。

### G2. 组合准入

只有两个独立组件都通过第一轮收益筛选，才允许组合。

如果只有一个组件有收益：

不为了组合而引入另一个无效组件。

### G3. FixedCoverage 组合

P88 FixedCoverage 等待 P89 三 Seed 复验。

在 P89 尚未完成前，不把 FixedCoverage 当成已确认有效组件。

如果 P89 通过，可以在后续探索：

MoE + FixedCoverage。

不能在本轮将 P88 单 Seed 的正向结果包装成已确认的组合创新。

---

# 十、P91-H：公平容量与计算预算

本轮最重要的实验纪律之一：

**必须将模型容量、激活参数和实际计算量分开比较。**

DenseExperts 的23.4%矩阵运算量增加是 P90 已经暴露的问题。

本轮不能再次出现容量增加带来的混淆。

### H1. 参数量

记录：

- Total Parameters。
- Active Parameters。
- Routed Experts Parameters。
- Shared Experts Parameters。
- Router Parameters。
- Dense FFN Parameters。

### H2. 三种公平比较

第一种：相同激活参数量。

尽量让每个 Token 激活的参数量接近 Dense FFN。

第二种：相同总参数量。

控制模型容量差异。

第三种：相同训练 FLOPs。

控制实际计算预算。

不同协议分别报告，不能将它们混在一个表中。

### H3. 实际计算量

记录：

- GEMM FLOPs。
- Router FLOPs。
- Expert FLOPs。
- Dispatch/Combine 开销。
- 实际 GPU 时间。
- CUDA 更新时钟。
- 峰值显存。

矩阵运算量估计必须与实测训练吞吐区分。

不能将理论 FLOPs 直接等同于真实硬件耗时。

### H4. MoE 与 Dense 的比较

至少需要：

1. 原始 Dense FFN。
2. 参数量增加但不稀疏的 DenseExperts。
3. 激活参数量匹配的 Sparse MoE。
4. 总参数量匹配的 Sparse MoE。

这样才能判断收益究竟来自：

- 更多参数。
- 专家分工。
- 稀疏计算。
- 路由机制。

### H5. Attention 公平比较

QK-Norm、Talking-Heads 新增参数较少。

主要比较：

- 相同初始化。
- 相同数据。
- 相同 Token。
- 相同训练步数。
- 相同训练时间。

如果新增 Head Mixing 参数带来少量计算变化，完整报告即可。

---

# 十一、P91-I：训练数据与模型设置

统一使用：

P81/P82 封存的 D20000。

不重新下载数据。

不新增伪标签。

不修改训练/验证划分。

训练 Seed：

**9101。**

必须核实未在历史训练中使用。

统一：

- MatterGPT 原始预训练权重。
- Tokenizer。
- D20000 Manifest。
- 形成能条件。
- 最大415 Token。
- Batch Size。
- 优化器。
- 基础学习率。
- 验证集。

所有新架构优先采用函数保持初始化。

无法保持函数一致的架构，记录初始 Logits 差异并单独报告。

### I1. 实验组

建议第一轮：

| 编号 | 方法 | 类型 |
|---|---|---|
| M0 | MLE | Baseline |
| M1 | K2 | 强训练基线 |
| M2 | DenseExperts | 容量对照 |
| M3 | Switch Top-1 MoE | Sparse MoE |
| M4 | Shared + Routed MoE | 细粒度 MoE |
| M5 | Expert Choice | MoE |
| M6 | Soft MoE | MoE |
| A1 | QK-Norm | Attention |
| A2 | Talking-Heads | Attention |
| A3 | 可选 Attention | Attention |

共10个左右的实验臂。

如果历史 DenseExperts 完全兼容，可以复用历史结果，但必须注意其 Seed 不同，不能直接将历史结果当作本轮公平对照。

### I2. 训练预算

第一轮最多2000 Updates。

保存：

- Step0。
- Step250。
- Step500。
- Step1000。
- Step1500。
- Step2000。

所有方法使用统一独立开发集选步。

允许 Step0 被选中。

不能根据正式测试请求选择 Checkpoint。

### I3. 训练 Seed

第一轮单 Seed Pilot。

所有方法使用9101。

第二轮只对有收益候选使用：

- 9111。
- 9112。
- 9113。

三个新 Seed。

---

# 十二、P91-J：自由生成与结构评价

主要使用原始 C2。

不修改 C2。

保持：

- Temperature。
- Top-k。
- Top-p。
- EOS。
- 最大序列长度。
- CIF 重构。
- 合理性规则。
- StructureMatcher。
- 共同参考库。

主属性目标：

\[
E_f=-1.00\pm0.35\ \mathrm{eV/atom}
\]

主评价器：

ALIGNN。

辅助评价器：

P0。

### J1. 第一轮请求

每个训练臂：

- 200条独立开发请求。
- 300条全新正式 C2 请求。

所有方法使用相同 Request Manifest。

如果资源不足，必须在正式请求冻结前统一调整全部方法的请求规模。

### J2. 主要指标

\[
Y_{\mathrm{joint}}
=
\frac{
N_{\mathrm{reasonable,unique,novel,proxyhit}}
}{
N_{\mathrm{requests}}
}
\]

全部失败计入分母。

### J3. 辅助指标

- 合理结构率。
- 合理唯一率。
- 共同库外合理唯一率。
- 扩展库外唯一率。
- ALIGNN 联合产出。
- P0 联合产出。
- 属性 MAE。
- 训练集匹配率。
- E2/E3 覆盖。
- 几何多样性。
- Validation NLL。
- Token Accuracy。
- 训练吞吐。
- 推理延迟。
- CIF 重构时间。

### J4. C0 辅助评价

针对 MLE、K2、DenseExperts、最好的两个 MoE 和 Attention 候选，使用统一的小规模 C0 请求。

重点观察：

架构是否提高原始自由生成能力，以及是否与 C2 互补。

C0 不能替代 C2 主终点。

---

# 十三、P91-K：架构机制分析

### K1. MoE

必须回答：

1. 专家是否形成分工？
2. 专家分工是否跨 Seed 稳定？
3. 专家是否只学习 Token 频率？
4. 是否出现 Router Collapse？
5. Shared Expert 是否承担通用结构信息？
6. 专家数量增加是否真正带来收益？
7. 稀疏激活是否降低真实计算成本？
8. 是否存在专家之间的功能冗余？

### K2. Attention

必须回答：

1. QK-Norm 是否改变 Attention 熵？
2. Talking-Heads 是否改善 Head 信息利用？
3. 是否改善长距离端点引用？
4. 是否改善周期标签预测？
5. 是否提高合法集合内概率质量？
6. 是否改善 C2 自由生成？
7. 是否只是改善 Validation NLL？

### K3. 机制干预

只对有明显收益的候选开展。

例如：

- 关闭 MoE Router。
- 固定专家分配。
- 关闭 Shared Expert。
- 关闭 Head Mixing。
- 将 QK-Norm 恢复为原始 Attention。

训练后干预不能替代独立训练消融。

必须明确干预是否改变了模型函数、参数量和计算路径。

---

# 十四、P91-L：第一轮筛选标准

第一轮是单 Seed Pilot。

不是论文最终确认。

### L1. 质量型候选

建议满足：

- ALIGNN 联合产出相对 MLE 提高至少3 pp。
- 请求级区间支持正向收益，或有多个一致的正向指标。
- P0 没有明显反向结果。
- 共同库外合理唯一率下降不超过2 pp。
- 合理率没有明显退化。

### L2. 效率型候选

允许某方法主要获得计算效率收益：

- 联合产出不劣于预设2 pp界值。
- 训练或推理计算成本下降至少20%。
- 显存或延迟有明确收益。
- 结构质量保持。

效率型创新与质量型创新分别评价。

### L3. 进入第二轮

最多保留：

- 2个 MoE 候选。
- 2个 Attention 候选。

如果没有候选达到要求，不强制保留。

### L4. STOP

如果：

- MoE 只增加参数量。
- 专家无法形成有效分工。
- Sparse MoE 实际延迟更高且没有质量收益。
- Attention 只改善 NLL。
- C2 生成质量没有改善。
- P0 和 ALIGNN 出现明显相反结果。

停止当前配置。

保留全部阴性结果。

---

# 十五、P91-M：第二轮三 Seed 独立复验

第一轮结束后生成阶段报告。

只有通过第一轮筛选的候选进入复验。

最多4个候选。

使用三个新训练 Seed：

- 9111。
- 9112。
- 9113。

必须包括：

- MLE。
- K2。
- 候选方法。

每个 Seed 每个正式方法500条全新 C2 请求。

正式测试前冻结：

- Checkpoint。
- 超参数。
- 选步。
- Request Manifest。
- 主要评价指标。
- 统计方法。

报告：

- Seed 级均值。
- Seed 级标准差。
- Seed 级95%区间。
- 请求组 Bootstrap。
- 三个 Seed 的收益方向。

不能将请求数当作训练 Seed 数。

---

# 十六、P91-N：跨组件组合

只有单独验证有效的组件才允许进入组合。

优先组合：

1. QK-Norm + Sparse MoE。
2. Talking-Heads + Sparse MoE。
3. CoPE + Sparse MoE。
4. MoE + FixedCoverage。
5. QK-Norm + FixedCoverage。

其中：

FixedCoverage 只有在 P89 三 Seed 复验通过后才可作为已验证训练机制进入组合。

采用完整2×2实验。

计算：

\[
I_{AB}=Y_{AB}-Y_A-Y_B+Y_0
\]

必须报告：

- A 单独收益。
- B 单独收益。
- AB 组合收益。
- 交互效应。
- 参数量。
- 激活参数量。
- FLOPs。
- 训练时间。
- 推理延迟。

只有交互效应获得可靠支持，才可以讨论协同机制。

如果两个方法独立有效但组合没有额外收益，可以分别保留为独立贡献候选。

不得强制将它们组合。

---

# 十七、P91-O：针对 SLICES 的最终算法改进

本轮只负责找到成熟算法的有效基础。

如果 MoE 获得收益：

进一步研究：

**Structure-Aware Mixture of Experts for SLICES Generation。**

可能研究：

- 结构状态感知 Router。
- 共享专家与结构专家协同。
- 结构事件自适应专家分配。
- 专家计算预算。
- 专家负载均衡。

如果 Attention 获得收益：

进一步研究：

**Structure-Conditioned Attention for Crystal Sequence Modeling。**

可能研究：

- 节点引用关系。
- 长距离结构依赖。
- 周期边事件。
- 内容相关位置。
- Attention Head 动态交互。

如果 MoE 与 Attention 组合获得正向交互：

进一步研究：

**Structure-Aware Attention-Routed Expert Transformer。**

但必须注意：

以上都是下一阶段候选名称，不代表算法已经形成。

任何针对 SLICES 的结构感知模块都必须使用当前位置之前可见的信息。

不能将完整未来晶体图输入模型。

---

# 十八、P91-P：服务器与资源

服务器：

`compute-2`

物理 GPU：

**0、6。**

共享模式。

GPU 总预算上限：

**8 GPU·h。**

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

执行规则：

- 不独占 GPU。
- 不终止其他任务。
- 不修改其他任务配置。
- 不覆盖历史 Checkpoint。
- 每个实验独立配置和日志。
- 支持断点续传。
- CPU 并行进行结构重构和评价。
- GPU 并行或排队训练。

### 预算分配建议

| 阶段 | GPU预算 |
|---|---:|
| MoE 工程与初始化 | 0.5 |
| MoE 第一轮训练 | 3.0 |
| Attention 第一轮训练 | 1.5 |
| 独立生成评价 | 1.0 |
| 必要机制分析 | 0.5 |
| 预留与失败恢复 | 1.5 |
| 合计 | 8.0 |

预算不足时：

优先保证：

1. Dense FFN。
2. DenseExperts。
3. Switch MoE。
4. Shared + Routed MoE。
5. QK-Norm。
6. Talking-Heads。

Expert Choice 和 Soft MoE 在核心方法完成后继续排队。

不得静默取消。

所有未运行方法标记 NOT RUN，并说明原因。

不自动申请额外 GPU 预算。

---

# 十九、P91-Q：交付要求

新建：

`experiments/P91_moe_attention_architecture_research/`

P14—P90 历史文件只读。

核心报告：

1. `reports/P91_mattergpt_architecture_audit.md`
2. `reports/P91_moe_literature_and_implementation.md`
3. `reports/P91_attention_literature_and_implementation.md`
4. `reports/P91_moe_capacity_and_compute_audit.md`
5. `reports/P91_moe_training_results.md`
6. `reports/P91_attention_training_results.md`
7. `reports/P91_generation_results.md`
8. `reports/P91_equal_budget_results.md`
9. `reports/P91_expert_specialization.md`
10. `reports/P91_attention_mechanism_analysis.md`
11. `reports/P91_candidate_ranking.md`
12. `reports/P91_combination_preregister.md`
13. `reports/P91_final_decision.md`
14. `reports/P91_experiment_summary.csv`

保存：

- 原始论文与官方代码。
- Git Commit。
- 实现差异。
- Checkpoint。
- 模型配置。
- 专家参数。
- 路由日志。
- Attention 日志。
- 训练日志。
- 开发请求。
- 正式请求。
- SLICES。
- CIF。
- ALIGNN/P0。
- StructureMatcher。
- Bootstrap。
- GPU/CPU资源账本。
- SHA256SUMS。

---

# 二十、最终必须提供的结果表

## 表一：MoE 容量与计算

| 方法 | 总参数 | 激活参数 | 估计FLOPs | 实测训练时间 | 峰值显存 | 推理延迟 |
|---|---:|---:|---:|---:|---:|---:|
| Dense FFN | | | | | | |
| DenseExperts | | | | | | |
| Switch MoE | | | | | | |
| Shared+Routed MoE | | | | | | |
| Expert Choice | | | | | | |
| Soft MoE | | | | | | |

## 表二：MoE 专家分工

| 方法 | Expert Utilization | Router Entropy | Dead Experts | Token Drop | 结构角色分工 |
|---|---:|---:|---:|---:|---|
| Switch | | | | | |
| Shared+Routed | | | | | |
| Expert Choice | | | | | |
| Soft MoE | | | | | |

## 表三：Attention 结果

| 方法 | NLL | 合理唯一率 | 库外合理唯一率 | ALIGNN联合产出 | P0联合产出 | 推理延迟 |
|---|---:|---:|---:|---:|---:|---:|
| MLE | | | | | | |
| QK-Norm | | | | | | |
| Talking-Heads | | | | | | |
| 可选Attention | | | | | | |

## 表四：跨组件组合

| 组合 | A单独 | B单独 | AB | 交互效应 | 计算开销 |
|---|---:|---:|---:|---:|---:|
| QK-Norm+MoE | | | | | |
| Talking-Heads+MoE | | | | | |
| CoPE+MoE | | | | | |
| 其他实际组合 | | | | | |

未实际执行的组合必须标记 NOT RUN。

## 表五：第二创新点候选

| 方法 | 独立收益 | 机制证据 | 容量公平性 | 计算效率 | Seed稳定性 | 决策 |
|---|---|---|---|---|---|---|
| Switch MoE | | | | | | |
| Shared+Routed MoE | | | | | | |
| QK-Norm | | | | | | |
| Talking-Heads | | | | | | |
| 有效组合 | | | | | | |

---

# 二十一、最终必须回答的问题

1. P90 DenseExperts 的收益是否来自模型容量增加？
2. Sparse MoE 是否能够在相同激活参数量下获得收益？
3. Shared Expert 是否具有独立价值？
4. 不同专家是否学会了不同结构模式？
5. MoE 是否出现专家坍缩？
6. MoE 是否提高结构 Token 的预测能力？
7. MoE 是否提高 C2 联合产出？
8. QK-Norm 是否改善 Attention 分布？
9. Talking-Heads 是否改善 Head 之间的信息交互？
10. Attention 改进是否改善长距离端点引用？
11. 哪种方法超过 MLE？
12. 哪种方法超过 K2？
13. 哪种方法具有等 Token 收益？
14. 哪种方法具有等时间收益？
15. 哪种方法降低实际推理成本？
16. MoE 与 Attention 是否存在正向组合效应？
17. MoE 与 FixedCoverage 是否值得组合？
18. 哪个候选最适合针对 SLICES 改进？
19. 是否有充分证据进入下一轮三 Seed 独立复验？
20. 是否已经具备第二创新点的候选基础？

---

# 二十二、研究纪律

- 不修改 P90 的 PILOT STOP 裁决。
- 不重复 P85—P90 已经完成的相同架构配置。
- 不修改 C2。
- 不修改 Tokenizer。
- 不修改 D20000。
- 不修改属性目标窗口。
- 不修改共同参考库。
- 不使用伪标签。
- 不将总参数量与激活参数量混为一谈。
- 不将理论 FLOPs 当作实测延迟。
- 不将 DenseExperts 直接等同于 Sparse MoE。
- 不把专家负载均衡当作专家专业化的充分证据。
- 不使用未来 Token 作为 Router 输入。
- 不根据正式测试结果调整路由参数。
- 不以验证 NLL 替代自由生成。
- 不将请求级 Bootstrap 当作 Seed 级区间。
- 不把单 Seed 结果作为最终创新点确认。
- 不因为组合结果最高就宣称协同作用。
- 不为某个架构单独放宽计算预算。
- 不隐瞒额外计算量和参数量。
- 不超过8 GPU·h。
- 不独占 GPU。
- 不终止其他任务。
- 保留所有阴性结果和工程失败。

---

# 二十三、开始执行

现在正式启动 P91。

使用：

`compute-2`

物理 GPU：

`0、6`

共享模式。

首先恢复 P90 DenseExperts 的原始源码和 Checkpoint，查明其容量和计算成本。

然后完成：

### 第一阶段：MoE 研究

1. Dense FFN 基线。
2. DenseExperts 容量对照。
3. Switch Top-1 MoE。
4. Shared + Routed MoE。
5. Expert Choice。
6. Soft MoE。

优先完成前四种方法的实际训练。

### 第二阶段：Attention 研究

1. QK-Norm。
2. Talking-Heads。
3. 一个经过文献和源码核实的独立 Attention 候选。

### 第三阶段：统一评价

1. 独立开发选步。
2. C2 正式生成。
3. ALIGNN/P0。
4. 结构质量。
5. 等主任务 Token。
6. 等训练时间。
7. 计算与参数成本。

### 第四阶段：机制分析

1. 专家利用率。
2. 专家专业化。
3. Attention Head 信息交互。
4. 长距离节点引用。
5. C0/C2 差异。

### 第五阶段：组合准入

只有单独获得收益的组件才进入组合实验。

如果预算允许，开展一个完整2×2组合。

如果预算不足，将组合实验写入下一阶段预注册，不得削减单组件核心复验。

### 第六阶段：最终决策

最多推荐：

- 一个 MoE 候选。
- 一个 Attention 候选。
- 一个值得继续验证的组合。

不提前决定哪种方法是第二创新点。

如果 MoE 和 Attention 均无收益，保留完整阴性结果，重新评估其他 Transformer 技术家族。

**本轮真正要解决的是：DenseExperts 的收益是否来自专家分工，Attention 是否存在可改善的结构序列建模瓶颈，以及两个不同组件能否形成可验证的正向协同。**

不要只输出研究计划。

必须完成预算内可执行方法的真实训练和生成评价。

所有结论以实际实验为准。