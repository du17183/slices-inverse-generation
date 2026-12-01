# P47：Constraint-aware Multi-Token Prediction
# 面向 SLICES 结构化序列生成的约束感知多步预测训练方法

## 一、研究目标

项目目录：

`@PROJECT_ROOT@`

毕业论文：

《基于深度学习的材料逆向生成》

研究方向：

- Transformer
- Multi-Token Prediction
- Adaptive Auxiliary Supervision
- Constraint-aware Learning
- Structured Sequence Generation
- Multi-task Optimization

本阶段目标：

在已有 K=2 MTP 的基础上，设计一种具有明确技术差异的约束感知多 Token 预测方法，简称 CA-MTP。

不要求从零发明全新的深度学习架构。

允许借鉴已有多任务学习、动态损失加权和多步预测算法，但必须提出针对 SLICES 结构化生成问题的具体机制，并通过公平实验验证其相对标准 MTP 的独立收益。

## 二、历史实验背景

P45 和 P46 已经完成标准 MTP 实验。

P46 使用三个独立训练 Seed，每个 Seed、每臂、每种解码方式均为 500 条生成请求。

主要结果：

| 指标 | K=2 相对同曝光 MLE |
|---|---:|
| C0 合理唯一率 | −4.20 pp |
| C2 合理唯一率 | +9.67 pp |
| C2 合理唯一率95% CI | [+4.64, +14.69] pp |
| C2 相对参数匹配 MLE | +10.47 pp |
| 统一下一词 NLL | −0.303 nat/token |
| 长序列 NLL | −0.467 nat/token |
| 近似等 GPU 时间 C2 收益 | +8.80 pp |
| C2 几何多样性 | 最低保留94.6% |
| C2 形成能代理 MAE | +0.060 eV/atom |

C2 训练集外合理唯一结构：

- 同曝光 MLE：923。
- K=2 MTP：1,205。
- 冻结 MatterGPT：1,335。

C2 训练匹配结构：

- 冻结 MatterGPT：31。
- K=2 MTP：133。

P46 最终结论为 INCONCLUSIVE。

必须正确理解：

1. 标准 MTP 已经具有跨训练 Seed 的 C2 正向生成证据。
2. 尚未证明它全面优于原始 MatterGPT。
3. C0、新颖性和属性代理评价存在真实的性能权衡。
4. 当前不能将标准 MTP 直接称为独立原创算法。
5. CA-MTP 的目标是解决标准 MTP 的现有缺陷，而不是简单重复 MTP。

---

## 三、P47 核心研究假设

标准 MTP 使用固定辅助损失权重：

\[
L_{\mathrm{MTP}}
=
L_1+\lambda_0L_2
\]

其中：

\[
L_1=
-\log p_\theta(s_{t+1}|s_{\leq t},c)
\]

\[
L_2=
-\log p_\theta(s_{t+2}|s_{\leq t},c)
\]

对于 SLICES，不同生成位置具有不同的约束状态。

例如：

- 元素或节点声明阶段。
- 第一端点预测阶段。
- 第二端点预测阶段。
- 周期标签阶段。
- 节点覆盖尚未完成阶段。
- 结构闭合阶段。
- EOS 决策阶段。

这些状态可能对应不同的辅助预测收益和优化冲突。

研究假设：

**根据当前可观测前缀的约束压力，自适应分配未来 Token 监督强度，有可能缓解固定 MTP 辅助任务造成的生成性能权衡。**

注意：

这是假设，不是已经证实的结论。

不能预先认定高约束压力一定需要更大的辅助监督，也不能认定一定需要更小的监督。

---

## 四、P47-A：历史源码与机制去重审计

首先读取：

`experiments/P46_mtp_k2_replication/`

重点：

- `reports/P46_decision.md`
- `reports/P46_generation_results.md`
- `reports/P46_preregistered_analysis.md`
- `reports/P46_validation_nll.md`
- `reports/P46_novelty_and_memorization_analysis.md`
- `reports/P46_novelty_audit.md`
- K=2 MTP 实际训练代码。
- 三 Seed 模型配置。
- 初始化权重和训练日志。

同时读取：

- P18 Prefix Parser 与 Graph Bias。
- P19 Legal-set Loss。
- P25 LESS / Unlikelihood。
- P30 C2 约束解码。
- P38 C2 约束干预诊断。
- P41 粗结构计划。
- P44 完整事件去噪。
- P45 EA1 事件对齐 MTP。

特别核查 CA-MTP 是否与以下失败方案重复：

1. 固定事件类型加权。
2. 基于真实未来事件的对齐监督。
3. Legal Endpoint Loss。
4. 普通 Token Difficulty Reweighting。
5. 基于节点数和边密度的粗粒度计划。
6. 简单增加辅助 Loss。

P45 EA1 已经 STOP。

P47 不允许通过修改名称重复 EA1。

必须说明 CA-MTP 与历史方法在输入、训练目标、权重机制和推理流程上的具体区别。

输出：

`reports/P47_historical_mechanism_audit.md`

---

## 五、P47-B：文献与已有算法审计

必须实际检索相关论文和开源实现。

### 1. Multi-Token Prediction

重点参考：

Better & Faster Large Language Models via Multi-token Prediction

ICML 2024。

https://proceedings.mlr.press/v235/gloeckle24a.html

https://arxiv.org/abs/2404.19737

调查：

- 标准 MTP。
- Sequential MTP。
- Adaptive MTP。
- Future Token Prediction。
- Dynamic Horizon Prediction。
- Confidence-aware MTP。

### 2. 多任务动态损失加权

重点参考：

GradNorm: Gradient Normalization for Adaptive Loss Balancing in Deep Multitask Networks

https://arxiv.org/abs/1711.02257

Multi-Task Learning Using Uncertainty to Weigh Losses for Scene Geometry and Semantics

https://arxiv.org/abs/1705.07115

Gradient Surgery for Multi-Task Learning（PCGrad）

https://arxiv.org/abs/2001.06782

调查：

- Dynamic Loss Weighting。
- Gradient Conflict。
- Auxiliary Task Selection。
- Token-level Adaptive Weighting。
- Constraint-aware Training。

### 3. 结构化序列生成

重点调查：

- Grammar-constrained Generation。
- Constraint-aware Language Model Training。
- Grammar-aware Multi-token Prediction。
- Structured Sequence Auxiliary Supervision。
- Molecular Language Modeling。

必须回答：

1. 是否已有基于语法约束状态调整 MTP 权重的工作？
2. 是否已有利用合法集合概率进行辅助监督分配的方法？
3. CA-MTP 的具体改进是否与已有算法重复？
4. 哪些部分可以直接复用已有代码？
5. 哪些部分需要针对 SLICES 新增？
6. 最终能够主张何种程度的算法贡献？

禁止编造论文、GitHub 和实验结果。

文献无法访问时标记未核实。

不要求必须具有顶会级别的原创性，但必须有清楚的算法差异。

输出：

`reports/P47_literature_and_novelty_audit.md`

---

## 六、P47-C：构建因果约束状态

这是本阶段的核心数据接口。

给定当前真实训练前缀：

\[
S_{\leq t}=(s_1,\ldots,s_t)
\]

使用 P30 已冻结的 C2 Prefix Parser：

\[
q_t=\operatorname{Parser}(S_{\leq t})
\]

提取当前能够观测到的状态。

### C1. 候选状态特征

优先检查：

- 当前语法阶段。
- 当前合法下一 Token 集合。
- 合法候选数量。
- 已声明节点数量。
- 已覆盖节点数量。
- 尚未覆盖节点数量。
- 未完成事件状态。
- 剩余序列预算。
- 当前最小闭合预算。
- EOS 是否允许。

具体字段必须来自 C2 实际代码。

如果某个字段无法从当前前缀确定，禁止使用。

### C2. 合法集合

定义：

\[
A_t=A(S_{\leq t})
\]

其中 \(A_t\) 是 C2 在当前位置允许生成的下一 Token 集合。

首先审计 C2 合法集合是否能够覆盖训练语料中的真实下一 Token。

对于真实训练 Token 不属于合法集合的情况：

- 保留原始 MLE 监督。
- 记录冲突。
- 不修改训练标签。
- 不将样本静默删除。
- 根据预注册规则处理该位置的辅助权重。

### C3. 约束干预压力

使用冻结的共同初始化 MatterGPT 模型：

\[
p_{\mathrm{ref}}(s|S_{\leq t},c)
\]

定义原始模型分配给非法候选的概率质量：

\[
r_t=
1-\sum_{s\in A_t}
p_{\mathrm{ref}}(s|S_{\leq t},c)
\]

其中：

- \(r_t\in[0,1]\)。
- 值越大，说明在这一真实前缀下，C2 需要移除的原始概率质量越多。
- 该值只表示当前模型与约束规则之间的冲突程度。

不能直接把 \(r_t\) 解释为材料结构错误概率。

也不能认为高 \(r_t\) 必然意味着辅助预测更有价值。

### C4. 闭合预算压力

使用 C2 实际实现中的当前剩余预算和最小闭合预算。

设：

\[
b_t=B_{\mathrm{remaining},t}
-
B_{\mathrm{closure},t}
\]

如果 C2 可以可靠提供该值，则作为第二个候选状态变量。

如果不能可靠计算，不额外发明材料物理规则。

第一版 CA-MTP 优先使用 \(r_t\)，不同时叠加大量状态特征。

### C5. 因果性检查

必须保证：

1. 不使用真实未来 Token 作为权重模块输入。
2. 不使用真实未来事件长度。
3. 不使用完整结构节点总数，除非当前前缀已明确声明。
4. 不使用真实未来端点。
5. 不使用真实未来 EOS 位置。
6. 不使用完整 CIF 计算权重。
7. 不使用测试集属性标签。

执行后缀扰动测试：

固定当前前缀，随机替换未来后缀。

验证：

- 当前 Parser State 不变。
- 当前合法集合不变。
- 当前约束压力不变。
- 当前 CA-MTP 权重不变。

输出：

`reports/P47_causal_constraint_state.md`

---

## 七、P47-D：约束压力与 MTP 优化冲突诊断

在正式设计自适应权重之前，先确认约束压力与辅助监督之间是否存在可分析的关系。

### D1. 前缀状态统计

优先使用历史 P45/P46 训练、验证前缀。

统计：

- 合法集合大小。
- 非法概率质量。
- 当前语法阶段。
- 剩余预算。
- MLE NLL。
- Future Token NLL。
- 下一 Token 预测准确率。
- 第二 Token 预测准确率。

按训练晶体组和前缀类型分层。

检查约束压力是否仅仅是以下变量的替代：

- Token 类型。
- 序列位置。
- 序列长度。
- 普通预测难度。
- EOS 邻近程度。

如果高度相关，必须设置相应对照。

### D2. 梯度冲突分析

使用 P46 标准 K=2 Checkpoint 和共同初始化模型。

定义：

\[
g_1=\nabla_{\theta}L_1
\]

\[
g_2=\nabla_{\theta}L_2
\]

其中 \(\theta\) 为共享 Transformer 参数。

计算：

\[
\cos(g_1,g_2)
=
\frac{g_1^\top g_2}
{\|g_1\|\|g_2\|+\epsilon}
\]

比较：

- 低约束压力前缀。
- 中约束压力前缀。
- 高约束压力前缀。
- 不同语法阶段。
- 不同序列长度。

记录：

- 梯度余弦相似度。
- 梯度范数。
- 负梯度冲突比例。
- 不同 Transformer 层的结果。

不要求每个 Token 单独计算完整模型梯度。

可以使用分层 minibatch 聚合，以降低成本。

必须说明聚合粒度。

### D3. 诊断边界

梯度冲突只能作为机制线索。

不能因为 CPU 梯度探针不显著，就直接判定端到端 CA-MTP 无效。

也不能因为梯度余弦相似度为正，就提前认定生成收益成立。

本阶段主要检查：

- 约束压力是否提供非平凡信息。
- 是否存在稳定的状态差异。
- 自适应权重是否具有合理研究动机。

输出：

`reports/P47_constraint_gradient_diagnostics.md`

---

## 八、P47-E：CA-MTP 第一版算法

本阶段只实现一种主要算法。

不增加大型网络模块。

不改变 MatterGPT Backbone。

不改变 K=2 预测头。

不改变原始 Tokenizer。

### E1. 标准 MTP

保留 P46 的标准训练目标：

\[
L_{\mathrm{standard}}
=
L_1+\lambda_0L_2
\]

其中 \(\lambda_0\) 使用 P46 实际配置。

### E2. CA-MTP

定义：

\[
L_{\mathrm{CA-MTP}}
=
L_1+
\lambda_0
\frac{\sum_t m_t w_t\ell_{2,t}}
{\sum_t m_t}
\]

其中：

- \(m_t\)：未来第二 Token 的有效监督掩码。
- \(\ell_{2,t}\)：当前位置的第二 Token 预测损失。
- \(w_t\)：当前约束状态决定的辅助监督权重。

原始 Next Token Loss 始终保留。

不降低主任务权重。

### E3. 第一版权重机制

使用冻结参考模型产生的约束压力：

\[
r_t=
1-\sum_{s\in A_t}p_{\mathrm{ref}}(s|S_{\leq t},c)
\]

根据训练集统计，将约束压力转换为标准化分数：

\[
u_t\in[0,1]
\]

优先使用训练集经验分位数映射。

冻结映射后用于验证集。

验证集不得重新拟合分位数。

第一版采用保护主任务的保守设计：

\[
\tilde w_t=1-\alpha u_t
\]

其中：

\[
\alpha=0.5
\]

解释：

- 低约束压力：保持较强的未来 Token 监督。
- 高约束压力：相对降低辅助任务的影响。
- 希望在约束敏感位置保护原始下一 Token 学习。

这只是一种待验证的机制假设。

高压力方向是否应减权，需要结合 D 阶段诊断说明。

如果诊断结果强烈支持相反方向，可以在读取正式生成结果之前预注册一次方向调整，并保留调整记录。

禁止在观察生成结果后切换方向。

### E4. 权重归一化

必须避免 CA-MTP 的收益仅仅来自降低整体辅助 Loss。

使用：

\[
w_t=
\frac{\tilde w_t}
{\operatorname{Mean}_{\mathrm{valid}}(\tilde w)}
\]

在有效辅助监督位置上保持：

\[
\operatorname{Mean}(w_t)=1
\]

使标准 MTP 与 CA-MTP 的平均辅助权重一致。

注意：

平均权重相同不意味着实际 Loss 或梯度范数相同。

必须额外报告：

- 实际辅助 Loss。
- 实际梯度范数。
- 权重分布。
- 最小和最大权重。
- 不同语法阶段的平均权重。

### E5. Stop-gradient

约束压力来自冻结参考模型。

所有权重必须：

- 不参与梯度更新。
- 不允许模型通过改变 \(r_t\) 降低自身辅助损失。
- 不将权重计算网络与主模型共同优化。

第一版优先使用离线预计算权重。

避免增加训练前向成本。

所有预计算必须使用训练前缀。

### E6. 为什么不先使用可学习 MLP 权重网络？

如果直接令：

\[
\lambda_t=f_\phi(h_t,q_t)
\]

并联合最小化加权辅助 Loss，权重网络可能通过不断降低困难位置权重来获得更低损失。

这种退化解不能证明模型学习了有效的监督分配。

因此第一版采用确定性、可解释、有界且归一化的动态权重。

只有第一版取得实际收益，才考虑可学习权重模块。

### E7. 推理方式

CA-MTP 权重仅在训练阶段使用。

推理时：

- 不计算动态辅助权重。
- 不执行参考模型。
- 不使用 Future Token Head。
- 不新增 Transformer Block。
- 不增加原始生成模型参数。

继续使用 P46 的原始 Next Token Head。

分别使用 C0 和 C2 解码。

输出：

`reports/P47_ca_mtp_algorithm.md`

---

## 九、P47-F：公平对照实验

本阶段必须证明收益来自约束状态信息，而不是普通 Loss 权重调整。

设置以下实验臂：

| 编号 | 方法 | 作用 |
|---|---|---|
| A0 | Frozen MatterGPT | 原始能力参考 |
| A1 | 同曝光 MLE | 强基线 |
| A2 | 标准 K=2 MTP | 核心比较对象 |
| A3 | 低固定权重 K=2 MTP | 排除降低辅助监督的收益 |
| A4 | 随机匹配权重 MTP | 排除权重分布本身的收益 |
| A5 | 语法阶段固定权重 MTP | 排除普通事件类型加权 |
| A6 | CA-MTP | 核心改进方法 |

### F1. A3：低固定权重对照

采用预先指定的：

\[
L=L_1+0.5\lambda_0L_2
\]

用于判断降低辅助任务总体强度是否已经足以缓解 P46 的性能权衡。

不允许在多个权重中选择测试集表现最好的值。

### F2. A4：随机匹配权重对照

使用 A6 的权重分布。

但打乱具体训练位置与权重之间的对应关系。

优先在相同语法阶段和序列长度区间内打乱。

保证：

- 权重均值一致。
- 权重方差一致。
- 权重范围一致。
- 有效辅助监督数量一致。

只有 A6 优于 A4，才有证据说明状态与权重的对应关系有价值。

### F3. A5：静态语法阶段加权

按当前语法阶段使用固定平均权重。

不同阶段的权重从训练集 A6 权重统计获得。

不使用真实未来事件信息。

该对照用于排除：

CA-MTP 只是对某些结构事件赋予固定权重。

只有 A6 优于 A5，才有证据说明连续约束压力提供了超出语法类型的信息。

### F4. 参数匹配

A2—A6 使用完全相同的 K=2 网络结构。

CA-MTP 第一版不增加可训练参数，因此参数量天然匹配。

必要时复用 P46 参数匹配 MLE 结果作为辅助参考，但不能替代本轮关键对照。

---

## 十、P47-G：单 Seed Pilot

本阶段先执行单 Seed。

训练 Seed：

42。

优先使用 compute-1 空闲 GPU，GPU3/4 空闲时优先考虑。

不得终止其他正在运行的任务。

### G1. 初始化

所有训练臂从 P46 共同基础 Checkpoint 开始。

不能直接从训练完成的 K=2 MTP 继续训练 CA-MTP，再与从原始模型开始训练的标准 MTP 比较。

必须保持：

- 相同 Backbone 初始化。
- 相同预测头初始化规则。
- 相同训练数据。
- 相同数据顺序。
- 相同 Optimizer。
- 相同学习率。
- 相同训练步数。
- 相同原始 Token 曝光。

A0 仅评价，不训练。

### G2. P46 权重复用

如果 A1、A2 的历史 Checkpoint 与本轮配置、数据划分、训练 Seed 完全一致，可以复用其权重。

但必须使用本轮新的生成请求进行统一评测。

不得直接使用 P46 旧生成结果与 P47 新结果作为唯一主比较。

### G3. 训练预算

优先沿用 P46 实际训练预算。

记录：

- Optimizer Updates。
- 原始 Token 曝光。
- Next Token 监督数。
- Future Token 监督数。
- 实际 GPU 时间。
- 权重预计算成本。
- 训练 FLOPs。
- 峰值显存。

除了等原始 Token 曝光，还应提供近似等计算成本比较。

CA-MTP 权重预计算的时间必须计入完整训练成本。

### G4. 分阶段运行

第一阶段：

- 因果性检查。
- 权重分布检查。
- 梯度检查。
- 32 条请求工程冒烟。

第二阶段：

- 完成所有预注册训练臂。
- 保存最终 Checkpoint。
- 统一验证 NLL。
- 完成每臂每种解码 500 条请求。

如果预算确实不足，允许在读取正式结果前统一降为每臂每种解码 300 条。

不允许根据中间结果选择性扩大某个算法的请求数。

本阶段暂不启动三个训练 Seed 正式实验。

---

## 十一、P47-H：生成评价

所有模型分别进行：

- C0 自由生成。
- C2 约束生成。

默认每臂每种解码 500 条请求。

七个实验臂总计目标：

\[
7\times2\times500=7000
\]

条请求。

必须采用新的、预先冻结的配对生成请求清单。

保留全部失败请求。

### H1. 统一生成指标

报告：

1. SLICES 解析成功率。
2. CIF 重构成功率。
3. 合理结构率。
4. 合理唯一结构率。
5. 训练集外合理唯一结构率。
6. EOS 违例率。
7. 节点覆盖失败率。
8. 长序列闭合成功率。
9. 几何多样性。
10. 形成能代理 MAE。
11. 属性目标代理命中率。
12. 每分钟合理唯一结构数。

所有 C0 使用 P28 修复后的首 EOS 读取。

所有 C2 使用 P30 冻结实现。

### H2. 新颖性

重点计算：

\[
R_{\mathrm{novel}}
=
\frac{N_{\mathrm{reasonable,unique,outside\ train}}}
{N_{\mathrm{all\ requests}}}
\]

同时报告训练集匹配数。

不能仅以不同 SLICES 字符串判断材料结构新颖性。

必须使用冻结 StructureMatcher 和几何指纹。

### H3. 形成能代理

复用现有冻结 P0 代理模型。

不重新训练代理模型。

不得根据代理结果修改生成结构。

必须报告：

- 合理结构上的条件 MAE。
- 全部请求中的目标窗口命中率。
- 各方法有效样本组成和晶系分布。

防止不同方法生成成功样本的分布差异造成 MAE 比较偏差。

明确形成能仅为代理评价，并非 DFT。

---

## 十二、P47-I：核心放行标准

本阶段研究目的不是让所有指标同时提升。

主要目标是：

**相对标准 K=2 MTP，在保留 C2 生成收益的前提下，缓解 C0 生成退化。**

### I1. 主要终点

CA-MTP 相对标准 K=2：

C0 合理唯一结构率。

建议最小有意义改善：

+3 个百分点。

该阈值必须在读取正式结果之前冻结。

### I2. C2 收益保留

CA-MTP 相对标准 K=2：

C2 合理唯一率非劣效容差：

−2 个百分点。

同时必须检查 CA-MTP 相对同曝光 MLE 的 C2 正向收益是否仍然存在。

不能通过牺牲主要 C2 优势换取 C0 恢复。

### I3. 结构新颖性护栏

相对标准 K=2：

- 训练集外合理唯一结构率不得明显下降。
- 建议非劣效容差为 −2 个百分点。
- 训练集匹配倾向应尽可能降低。

同时必须报告相对冻结 MatterGPT 的剩余差距。

不能隐藏冻结模型仍然具有更高新颖性的情况。

### I4. 几何多样性

使用 P30 冻结指纹。

相对标准 MTP 和同曝光 MLE：

至少保留90%的主要几何多样性指标。

### I5. 属性控制

相对同曝光 MLE：

形成能代理 MAE 恶化不得超过：

0.05 eV/atom。

同时检查相对标准 K=2 是否具有改善。

### I6. 计算成本

不得明显增加完整训练成本。

推理阶段应与原始 MatterGPT 保持相同的模型计算路径。

端到端吞吐必须固定 CPU Worker、缓存和重构设置进行比较。

---

## 十三、P47-J：统计分析

必须提前建立：

`reports/P47_preregistered_analysis.md`

明确：

- 主要终点。
- 最小有意义效应。
- 非劣效容差。
- 请求数量。
- 训练预算。
- Checkpoint 选择规则。
- 置信区间方法。
- 多重比较处理。

主要比较：

A6 vs A2。

关键机制比较：

- A6 vs A3。
- A6 vs A4。
- A6 vs A5。

使用配对请求进行 Bootstrap。

对于唯一结构率，Bootstrap 中必须重新执行集合级去重统计。

报告95% CI。

区分：

- 单个固定 Checkpoint 的采样不确定性。
- 不同训练 Seed 的训练不确定性。

单 Seed 结果不允许外推为跨训练 Seed 的稳定收益。

护栏不能仅依靠点估计判定正式通过。

正式非劣效结论需要对应置信区间支持。

---

## 十四、P47-K：算法机制归因

这是论文创新性的核心。

必须回答：

### K1. CA-MTP 是否优于标准 MTP？

如果 A6 不优于 A2，则不能宣称改进成立。

### K2. 收益是否只是降低辅助权重？

比较 A6 和 A3。

如果 A3 可以获得相同或更好的生成权衡，则说明动态机制可能没有必要。

### K3. 收益是否来自权重分布？

比较 A6 和 A4。

如果打乱后的权重可以获得相同收益，则没有证据表明约束状态与监督分配之间存在有效对应关系。

### K4. 收益是否只是语法类型加权？

比较 A6 和 A5。

如果静态阶段加权已经足够，则不应将复杂约束压力作为独立算法贡献。

### K5. 是否缓解了辅助任务冲突？

比较：

- MLE 梯度范数。
- Future Token 梯度范数。
- 梯度余弦相似度。
- 不同约束压力区间的预测误差。
- 端点预测准确率。
- EOS 预测准确率。

只能根据真实结果解释机制。

不能因为生成有所改善，就自动归因于梯度冲突缓解。

输出：

`reports/P47_mechanism_and_ablation.md`

---

## 十五、P47-L：GO / CONDITIONAL GO / STOP

### GO：允许进入三个 Seed 正式实验

必须具备以下证据：

1. CA-MTP 相对标准 K=2 达到有意义的 C0 改善。
2. C2 生成收益基本保留。
3. 相对同曝光 MLE 仍有 C2 正向优势。
4. 新颖性没有进一步明显退化。
5. 形成能代理评价达到预注册护栏。
6. CA-MTP 相比低固定权重、随机权重和静态阶段权重具有独立收益信号。
7. 没有明显增加训练和推理成本。

单 Seed GO 仅代表允许正式复核。

不代表算法创新已成立。

### CONDITIONAL GO

如果：

- 主要指标具有有意义的正向点估计。
- 但部分置信区间过宽。
- 且没有严重退化。

允许根据预注册方案进行一次有限独立复核。

不得无限扩大采样数量。

### STOP

出现以下情况：

- CA-MTP 无法改善标准 K=2 的性能权衡。
- 低固定权重已经可以取得相同收益。
- 随机权重与约束状态权重表现相当。
- 静态语法阶段权重已经足够。
- C2 原有收益明显消失。
- 新颖性进一步严重下降。
- 属性代理评价明显退化。
- 发现未来信息泄漏。

如果 STOP，归档本版本。

不再无限调整 \(\alpha\)、权重函数或新增复杂 Loss。

下一阶段再考虑 Attention–Mamba-2 Hybrid 或其他独立架构。

---

## 十六、P47-M：正式三 Seed 实验预案

仅在单 Seed Pilot 通过后允许执行。

建议正式训练 Seed：

43、44、45。

使用与 Pilot 不同的正式生成请求清单。

保留 Seed 42 作为探索性结果。

正式实验至少包括：

- 同曝光 MLE。
- 标准 K=2 MTP。
- Pilot 中最强的非约束感知权重对照。
- CA-MTP。

根据 Pilot 结果和机制归因要求决定是否保留全部消融。

每个训练 Seed、每臂、每种解码：

500 条请求。

冻结 MatterGPT 作为独立参考。

必须报告：

- 各 Seed 单独结果。
- 跨 Seed 效应量。
- 保守95% CI。
- 计算成本。
- 新颖性和属性评价。
- CA-MTP 相对标准 MTP 的独立增量。

只有正式实验验证后，才讨论是否作为论文第二核心算法创新。

---

## 十七、P47-N：资源和执行纪律

项目：

`@PROJECT_ROOT@`

新实验目录：

`experiments/P47_constraint_aware_mtp/`

开始前检查：

- GPU 占用。
- CPU 内存。
- 磁盘空间。
- P46 Checkpoint 完整性。
- 数据集 SHA256。
- C2 Parser 版本。

执行要求：

1. 优先复用现有已审计数据。
2. 优先预计算冻结参考模型的约束压力。
3. 不重复训练完全一致的历史对照。
4. 不覆盖历史 Checkpoint。
5. 不影响其他 GPU 任务。
6. 不增加 DFT 任务。
7. 不扩大材料数据库。
8. 不改变 P46 基础 MTP 架构。
9. 不修改 C0/C2。
10. 不使用未经认证的旧 Alex 数据。

参考 P46 实际资源消耗制定预算。

建议本轮单 Seed Pilot GPU 资源上限暂定为3 GPU·h，包含训练、权重预计算和生成评价。

具体预算根据冒烟 Benchmark 在正式训练前冻结。

不允许根据实验结果随意扩大计算预算。

---

## 十八、P47-O：交付物

生成：

1. `reports/P47_historical_mechanism_audit.md`
2. `reports/P47_literature_and_novelty_audit.md`
3. `reports/P47_causal_constraint_state.md`
4. `reports/P47_constraint_gradient_diagnostics.md`
5. `reports/P47_ca_mtp_algorithm.md`
6. `reports/P47_preregistered_analysis.md`
7. `reports/P47_training_results.md`
8. `reports/P47_weight_distribution.md`
9. `reports/P47_generation_results.md`
10. `reports/P47_diversity_novelty_analysis.md`
11. `reports/P47_property_control_analysis.md`
12. `reports/P47_mechanism_and_ablation.md`
13. `reports/P47_compute_efficiency.md`
14. `reports/P47_decision.md`
15. `reports/P47_experiment_summary.csv`

保存：

- Prefix State Manifest。
- Legal Token Set Manifest。
- Constraint Pressure Manifest。
- Weight Manifest。
- 训练配置。
- Checkpoint。
- 梯度诊断。
- 学习曲线。
- 原始生成 Token。
- CIF 重构结果。
- StructureMatcher 结果。
- 几何指纹。
- 逐请求评价。
- 统计脚本。
- SHA256 清单。

---

## 十九、最终必须回答的问题

1. 约束压力是否可以从因果前缀可靠计算？
2. 约束压力是否仅仅反映普通语法阶段？
3. 不同约束状态下是否存在辅助任务冲突差异？
4. CA-MTP 是否改善标准 MTP 的 C0 生成能力？
5. CA-MTP 是否保留标准 MTP 的 C2 收益？
6. CA-MTP 是否优于降低固定辅助权重？
7. CA-MTP 是否优于随机权重？
8. CA-MTP 是否优于静态语法阶段权重？
9. 是否缓解训练集结构匹配倾向？
10. 是否保持几何多样性？
11. 是否改善形成能代理评价？
12. 是否增加训练成本？
13. 是否具有独立于 C2 的训练算法贡献？
14. 是否具有超出标准 MTP 的具体改进机制？
15. 是否值得进入三个 Seed 正式实验？
16. 是否具备成为硕士论文第二个算法创新点的潜力？

---

## 二十、最终研究要求

本阶段不是重新发明 MTP，而是在标准 MTP 已有正向实验基础上进行针对性改进。

论文算法创新的核心应该是：

**利用结构化序列的因果约束状态，自适应分配未来 Token 辅助监督，缓解固定多步预测任务与主自回归任务之间的性能权衡。**

必须通过以下证据链：

标准 MTP 存在明确问题。

→ 约束状态具有可观测信息。

→ 提出针对性的辅助监督分配机制。

→ 在相同架构和训练预算下完成公平对照。

→ 证明相对标准 MTP 和普通权重调整具有额外收益。

→ 通过独立训练 Seed 验证稳定性。

不要为了追求复杂性增加不必要的网络模块。

不要为了寻找完全原创的算法而放弃已经具有实验基础的成熟方法。

当前目标是获得一个计算机学科相关、具有明确改进机制、可以复现且具有实际生成收益的硕士论文算法贡献。

现在开始执行 P47 单 Seed Pilot，而不是仅输出研究计划。