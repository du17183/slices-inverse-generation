# P62：图序列化顺序优化与等价表示边缘似然训练
# Topology-aware Serialization and Equivalence-Marginalized Likelihood for SLICES

## 一、研究目标

项目目录：

`@PROJECT_ROOT@`

毕业论文：

《基于深度学习的材料逆向生成》

研究定位必须以计算机学科为主：

- Transformer。
- 自回归生成。
- 图结构序列化。
- 概率建模。
- 隐变量边缘化。
- 深度学习训练目标。
- 结构化序列学习。

允许复现已有成熟算法，并针对 SLICES 进行有明确技术意义的改进。

不要求创新程度达到顶级会议论文标准，但必须具有实际收益、可复现性和完整消融实验。

当前研究状态：

- C2 动态端点引用与闭合预算约束解码：第一核心算法候选。
- 标准 K=2 Parallel MTP：已有三 Seed 局部收益。
- GA-SRM：STOP。
- 自适应计算分配：STOP。
- 连续几何流：STOP。
- DER 离散扩散：STOP。
- SCJD 联合约束扩散：STOP。
- 第二核心算法：尚未确定。

本阶段同时研究两个相对独立的方向：

### P62-A：TLS

Topology-aware Locality-preserving Serialization。

拓扑感知的局部性保持序列化。

研究如何通过优化图结构的序列化顺序，使 Transformer 更容易学习局部结构关系和长距离节点引用。

### P62-B：EML

Equivalence-Marginalized Likelihood。

等价表示边缘似然训练。

研究如何将同一晶体的多个等价 SLICES 表示视为同一结构的不同生成路径，通过修改训练目标改善结构级概率学习。

本阶段不进行两个机制的联合训练。

先分别验证独立收益，再决定是否组合。

---

# 二、历史实验复核

首先读取 P14—P61-C 中与当前研究相关的报告及真实源码。

重点：

- P20：多视图对比学习。
- P26：数据重建。
- P27：无标签预训练。
- P29：随机等价序列增强。
- P30：C2 约束解码。
- P35：结构化预测头。
- P43：结构事件表示与无损回环。
- P44：事件去噪预训练。
- P46：K=2 MTP 三 Seed 实验。
- P48：W3 固定权重。
- P53/P54：周期图关系预测。
- P57：GA-SRM。
- P60：离散扩散。
- P61-C：联合约束扩散。

目录名称以服务器实际文件系统为准，不得假设历史目录一定存在。

## 2.1 重点复核 P29

必须明确：

1. P29 使用了哪些等价变换？
2. 是否进行了节点重编号？
3. 是否进行了边事件重排序？
4. 是否改变周期平移标签？
5. 是否使用不同晶胞基底？
6. 等价结构的认证标准是什么？
7. 随机增强在哪些指标上产生过正向信号？
8. 哪些结果未通过统计或多样性护栏？

本轮不能简单重复 P29。

P29 主要研究随机等价增强。

P62-A 研究有明确目标函数的结构序列化排序。

P62-B 研究在相同等价数据上修改概率训练目标。

## 2.2 重点复核 P46

已有三 Seed 结果：

- K2 相对等曝光 MLE，C2 合理唯一率提高9.67 pp。
- C0 合理唯一率下降4.20 pp。
- 等活跃训练时间下，C2 合理唯一率提高8.80 pp。

K2 仍然属于重要强基线，但不能描述为已经通过全部生成护栏。

## 2.3 重点复核 P61-C

P61-C 在线等预算实验：

- C2 独立重抽：新增245个训练集外合理唯一结构。
- 简单局部修复：208个。
- 联合约束采样：157个。

不再继续扩展 SCJD。

本阶段转向训练分布与序列表示研究。

输出：

`reports/P62_historical_mechanism_audit.md`

---

# 三、P62-0：已有算法复现与源码审计

必须实际核查论文、源码、许可证、Commit 和核心实现。

不能只阅读摘要。

## 3.1 AutoGraph

论文：

AutoGraph: Flatten Graphs as Sequences。

参考代码入口：

https://github.com/BorgwardtLab/AutoGraph

重点研究：

- 图到序列的可逆转换。
- 图遍历顺序。
- 节点与边事件的生成方式。
- DFS 风格序列化。
- 局部结构信息如何进入 Transformer。
- 序列化顺序对生成效果的影响。
- 原始实验中的排序消融。

## 3.2 G2PT

论文：

Graph Generative Pre-trained Transformer。

参考代码入口：

https://github.com/tufts-ml/G2PT

重点研究：

- 图的自回归表示。
- 节点顺序。
- 边顺序。
- Transformer 训练目标。
- 图生成任务。
- 分子生成中的实际应用。

## 3.3 Order Matters

论文：

Order Matters: Probabilistic Modeling of Node Sequence for Graph Generation。

ICML 2021。

https://proceedings.mlr.press/v139/chen21j.html

参考代码：

https://github.com/tufts-ml/graph-generation-vi

重点研究：

- 生成顺序隐变量。
- 图概率与序列概率的关系。
- 变分推断。
- Importance Sampling。
- 图自同构。
- 节点排列概率。
- 图似然估计。

## 3.4 Graph Generation MLE

论文：

Fitting Autoregressive Graph Generative Models through Maximum Likelihood Estimation。

JMLR 2023。

https://jmlr.org/papers/v24/22-0337.html

参考代码：

https://github.com/tufts-ml/Graph-Generation-MLE

重点研究：

- 自回归图生成最大似然训练。
- 生成顺序推断。
- 边缘似然。
- 变分目标。
- 训练稳定性。
- 概率归一化。
- 多序列表示的训练效率。

## 3.5 其他相关工作

检索并核查：

- GraphRNN。
- GraphGen。
- Graph ordering。
- Graph bandwidth reduction。
- Reverse Cuthill–McKee。
- Canonical graph serialization。
- Learning-based graph ordering。
- CGTransformer。
- Permutation-invariant graph generation。
- Marginal likelihood training。

上述论文与仓库地址是检索入口，必须核实准确性。

不能将代码导入成功描述为原论文性能复现。

如果无法运行完整官方模型，至少复现与当前问题直接相关的排序或概率目标核心模块，并明确标记为机制级复现。

本阶段不要求重新训练完整 AutoGraph、G2PT 或 GraphRNN。

输出：

`reports/P62_source_code_audit.md`

`reports/P62_related_work_novelty_matrix.md`

---

# 四、P62-Data：冻结数据、模型和评价协议

## 4.1 数据

沿用 P26、P29、P43 已审计的数据和结构分组。

优先使用现有监督训练集。

如采用无标签预训练，所有比较臂必须使用完全相同的无标签语料和预训练预算。

本轮禁止为了获得算法收益而重新扩展材料数据库。

所有实际数量和包含关系以冻结 Manifest 为准。

## 4.2 数据隔离

同一个晶体的所有等价表示必须属于同一数据划分。

检查：

- 训练结构。
- 无标签预训练结构。
- 验证结构。
- 测试结构。
- 历史重复结构。
- 不同 SLICES 等价视图。

新颖性参考库必须尽可能包含模型实际接触过的所有训练结构。

考虑到历史验证集和测试集已经在多个研究阶段使用过，本轮只能称为新的请求级确认实验。

不得宣称使用了从未接触过的全新材料测试集。

## 4.3 模型

保留原始 MatterGPT Transformer。

统一：

- Tokenizer。
- Vocabulary。
- Embedding。
- Transformer 层数。
- Hidden Dimension。
- LM Head。
- Property Conditioning。
- 最大上下文长度。

优先复用经过核验的共同初始 Checkpoint。

所有可训练实验臂必须使用同一初始化。

不增加额外网络参数。

## 4.4 解码

所有模型统一使用：

- C0：P28 首 EOS 修复后的原始解码。
- C2：P30 冻结约束解码。

不得修改 C2 以适应某种排序结果。

必须检查：

等价图表示在数学上等价，不代表它一定符合现有 C2 的逐前缀规则。

如果排序方式导致 C2 对该表示的接受情况发生变化，需要单独报告。

不能静默过滤这些结构。

输出：

`reports/P62_dataset_and_model_freeze.md`

---

# 五、P62-A：拓扑感知局部性保持序列化

## 5.1 研究动机

SLICES 将周期图表示为线性 Token 序列。

但具有结构关联的边事件可能在序列中相距很远。

此前 GA-SRM 尝试增加历史节点记忆，未获得独立收益。

本阶段采用另一种思路：

**不增加模型记忆能力，而是通过序列化优化减少相关结构事件之间的距离。**

## 5.2 建立结构事件图

复用 P43 无损回环事件解析器。

设原始周期图包含完整边事件：

\[
E=\{e_1,e_2,\ldots,e_m\}
\]

建立事件依赖图：

\[
G_E=(E,\mathcal A)
\]

当两个边事件共享至少一个节点时，在事件依赖图中建立连接。

第一版仅使用共享节点作为事件关联定义。

不加入形成能、带隙、材料类别或复杂晶体学规则。

保留原始周期图的：

- 元素组成。
- 节点身份。
- 周期边端点。
- 边方向和周期平移标签。
- 多重边。
- 自环等合法结构关系。

不得错误地将周期多重图简化为普通无向简单图。

## 5.3 局部性目标函数

对于事件排列 \(\pi\)，定义：

\[
J(\pi)=
\frac{1}{|\mathcal A|}
\sum_{(e_i,e_j)\in\mathcal A}
|\pi(e_i)-\pi(e_j)|
\]

同时记录：

- 事件间平均距离。
- 事件间最大距离。
- Token 级距离。
- 图排序带宽。
- 同一节点相关边的平均间隔。
- 节点声明到 U/V 引用的距离。

没有依赖边的样本单独记录。

不能因为事件距离缩短就宣称所有长距离节点引用都得到改善。

## 5.4 实验臂

| 编号 | 方法 |
|---|---|
| A0 | 原始 SLICES 排序 + MLE |
| A1 | 随机等价边排序 + MLE |
| A2 | BFS/DFS 图遍历排序 + MLE |
| A3 | 局部性优化排序 TLS + MLE |

P29 完整随机等价增强作为额外历史参考。

如果 P29 同时修改节点编号和边顺序，A1 必须明确标记为 P29 的边排序适配版本，而不是完全相同的复现。

## 5.5 A0：原始排序

保持现有原始 SLICES 表示。

作为共同 MLE 基线。

## 5.6 A1：随机等价排序

在保持节点声明不变的情况下，随机排列完整边事件。

不得打乱单个事件内部 Token。

所有输出必须通过严格结构等价认证。

## 5.7 A2：简单图遍历排序

优先参考 AutoGraph 或 G2PT 的遍历机制。

选择：

- BFS。
- DFS。

使用训练或开发数据比较两种排序的局部性、合法性覆盖和实现成本。

正式训练前冻结其中一种作为 A2。

为了避免节点重编号混杂，本轮主要比较固定节点声明下的完整边事件顺序。

## 5.8 A3：TLS 局部性优化

以 A2 的遍历结果为初始排列。

候选算法：

- 对事件依赖图执行 Reverse Cuthill–McKee。
- 事件图局部贪心排序。
- 有限次数的相邻事件交换。

第一版只选择一种明确实现。

推荐：

以简单图遍历结果为起点，通过有限次数的局部交换降低 \(J(\pi)\)。

每次交换：

1. 保持完整边事件内部内容。
2. 计算局部性目标变化。
3. 仅接受满足冻结优化规则的交换。
4. 不使用模型测试结果决定交换。
5. 不使用属性标签决定排序。

冻结：

- 最大交换次数。
- 搜索预算。
- 随机种子。
- Tie-breaking 规则。
- 停止条件。

如果直接使用标准 RCM，应作为成熟图排序基线，而不是宣称原创。

TLS 的实际研究贡献必须来自针对 SLICES 结构事件的排序目标和生成收益。

## 5.9 避免排序改变结构语义

必须验证：

- SLICES Parser 回环。
- 原子元素一致。
- 节点数量一致。
- 周期边关系一致。
- 周期平移标签一致。
- 结构图等价。
- C2 回放接受情况。
- 首 EOS 行为一致。

仅修改边顺序时，不允许同时修改节点编号和周期标签。

如果后续确实需要节点重新编号，必须作为单独机制研究，并正确同步所有端点引用。

## 5.10 推理限制

训练阶段可以根据完整训练图选择序列化顺序。

推理阶段只能使用模型已经生成的内容。

禁止读取：

- 目标晶体的完整图。
- 尚未生成的边。
- 目标节点排列。
- 测试 CIF。

A3 不允许在推理时通过目标图决定下一步应该生成哪条边。

本轮主要验证优化训练表示后，模型能否自行学习该生成分布。

输出：

`reports/P62A_serialization_algorithm.md`

`reports/P62A_periodic_graph_equivalence.md`

`reports/P62A_locality_analysis.md`

`reports/P62A_c2_compatibility.md`

---

# 六、P62-B：等价表示边缘似然训练

## 6.1 研究动机

同一个晶体结构可以对应多种等价 SLICES 序列。

原始 MatterGPT 的训练目标是：

\[
\mathcal L_{\mathrm{MLE}}
=-\log p_\theta(s\mid c)
\]

其中 \(c\) 为属性条件。

普通数据增强将不同等价表示分别作为训练目标。

但从结构概率建模角度，希望提高的是同一个晶体所对应的等价序列集合的总概率质量。

## 6.2 固定等价视图集合

对于每个晶体 \(G\)，构造：

\[
\mathcal S_K(G)
=
\{s^{(1)},s^{(2)},\ldots,s^{(K)}\}
\]

本轮优先使用：

K=2。

如果实际成本和等价视图覆盖允许，可以在正式训练前统一冻结为 K=4。

所有视图必须：

- 经过结构等价认证。
- 使用相同属性条件。
- 不包含重复字符串。
- 保持相同结构语义。
- 避免跨数据划分泄漏。

对于无法构造足够不同等价视图的结构，使用统一、预先冻结的回退协议。

不得仅删除难以增强的训练结构。

## 6.3 B0：标准 MLE

与 A0 共用训练结果。

不重复训练相同配置。

## 6.4 B1：普通多视图 MLE

使用 A1 的固定等价视图数据。

定义完整序列负对数似然：

\[
\ell_k=
-\sum_{t=1}^{T_k}
\log p_\theta(s_t^{(k)}
\mid s_{<t}^{(k)},c)
\]

普通多视图 MLE：

\[
\mathcal L_{\mathrm{B1}}
=
\frac{1}{K}
\sum_{k=1}^{K}\ell_k
\]

如果 A1 使用完全相同的视图集合、Loss Reduction 和 Batch Schedule，则 B1 直接复用 A1。

否则必须独立标记。

## 6.5 B2：有限视图边缘似然

定义：

\[
\mathcal L_{\mathrm{B2}}
=
-\log\left(
\frac{1}{K}
\sum_{k=1}^{K}
e^{-\ell_k}
\right)
\]

使用数值稳定的 LogSumExp 实现。

重点：

必须使用完整序列 Log Probability。

不能先对每条序列除以长度，再将结果称为结构概率边缘似然。

对于固定 K 且不同视图代表不同字符串的情况：

LogMeanExp 与有限视图概率求和仅相差一个不依赖模型参数的常数。

但是：

这不等于对所有可能的 SLICES 表示进行精确边缘化。

必须准确定位为：

**有限认证等价视图集合上的边缘似然目标。**

不能忽略：

- 视图采样概率。
- 未覆盖的等价排列。
- 图自同构。
- 重复序列。
- 视图集合大小变化。

本轮暂不实现完整变分推断网络。

## 6.6 B3：温度控制的边缘似然

研究：

\[
\mathcal L_\tau
=
-\tau
\log\left(
\frac{1}{K}
\sum_{k=1}^{K}
e^{-\ell_k/\tau}
\right)
\]

对应梯度权重：

\[
w_k=
\frac{e^{-\ell_k/\tau}}
{\sum_j e^{-\ell_j/\tau}}
\]

当温度较低时，模型重点优化当前较容易生成的等价视图。

当温度较高时，逐渐接近普通多视图平均 MLE。

需要解决 B2 可能产生的视图概率过度集中问题。

温度选择只允许使用训练和开发数据。

根据完整序列 NLL 差值、权重分布和实际训练稳定性，冻结一个非1的温度值。

不得直接在正式生成测试上搜索最佳温度。

温度化 LogSumExp 本身不是新数学理论。

本轮需要证明其在 SLICES 等价结构学习中的实际价值。

## 6.7 B2/B3 的视图坍缩诊断

记录：

### 视图权重熵

\[
H(w)=-\sum_kw_k\log w_k
\]

### 有效视图数量

\[
ESS=\frac{1}{\sum_kw_k^2}
\]

### 最大视图权重

\[
w_{\max}=\max_k w_k
\]

同时统计：

- 不同视图的序列 NLL。
- 最高概率视图占比。
- 最低概率视图表现。
- 各视图的梯度权重。
- 训练前后视图概率变化。
- 是否长期退化为只学习一个视图。
- 是否存在序列长度偏置。

视图概率集中不一定等于晶体结构多样性下降。

必须将视图级分布和生成结构级分布分别评价。

## 6.8 数学正确性

训练前验证：

- K=1 时 B2/B3 退化为普通 MLE。
- τ=1 时 B3 等价于 B2。
- 大温度时接近平均 MLE。
- LogSumExp 数值稳定。
- 自动微分与解析梯度一致。
- Padding 不参与序列概率。
- EOS 被正确计入。
- 相同视图重复时不制造额外概率收益。
- 梯度累积结果与完整 Group Batch 一致。

不要为了使用 LogSumExp 而破坏原始 MatterGPT 的 Token Loss Normalization。

所有方法应采用一致的组间加权和有效 Token 归一化。

输出：

`reports/P62B_marginal_likelihood_math.md`

`reports/P62B_loss_implementation.md`

`reports/P62B_gradient_equivalence.md`

`reports/P62B_view_collapse_analysis.md`

---

# 七、统一实验矩阵

优先将相同配置共享，减少不必要的重复训练。

| 编号 | 方法 | 作用 |
|---|---|---|
| A0/B0 | 原始排序 + MLE | 共同基线 |
| A1/B1 | 随机等价多视图 MLE | 数据增强基线 |
| A2 | 简单图遍历排序 + MLE | 图排序基线 |
| A3 | TLS 局部性优化 + MLE | 第一候选 |
| B2 | 有限视图边缘似然 | 第二候选 |
| B3 | 温度控制边缘似然 | 第二候选改进 |

预计六个独立训练臂。

额外冻结参考：

- P29 原始完整等价增强。
- P46 标准 K2。
- P48 W3。
- 原始冻结 MatterGPT。

参考模型如果与本轮训练配置不一致，只能作为外部强基线。

不能冒充严格等训练预算对照。

## 7.1 最重要的比较

TLS：

- A3 vs A2：优化排序是否优于简单图遍历？
- A3 vs A1：是否优于普通随机等价增强？
- A3 vs A0：是否改善原始生成？

EML：

- B2 vs B1：修改概率目标是否优于普通多视图 MLE？
- B3 vs B2：温度控制是否缓解视图坍缩并提高生成收益？
- B3 vs B1：是否优于普通数据增强？

两条路线均与 K2/W3 进行最终生成性能参考比较。

---

# 八、公平训练预算

## 8.1 共同初始化

使用同一个预先核验的 MatterGPT 初始化 Checkpoint。

使用单训练 Seed。

优先选择一个尚未参与对应开发比较的新训练 Seed。

具体 Seed 在正式训练前冻结。

不启动三 Seed 正式实验。

## 8.2 数据曝光匹配

所有实验臂匹配：

- 原始晶体曝光次数。
- 有效 Token 曝光。
- Optimizer Updates。
- 有效 Batch Size。
- 数据组顺序。
- 学习率。
- Optimizer。
- Gradient Accumulation。
- Precision。
- Gradient Clipping。

对于 B1/B2/B3：

必须使用完全相同的等价视图集合。

同一个训练 Batch 中包含相同结构组和相同视图。

唯一改变训练 Loss。

A0 在必要时重复原始表示以匹配计算预算，但必须说明重复数据的控制意义。

不能把重复原始表示当作新增独立样本。

A2/A3 使用匹配的遍历起点、随机种子和视图数量。

A3 从 A2 的对应排序出发执行优化，便于归因。

## 8.3 计算成本

主要报告：

- Equal Token Exposure。
- Equal Optimizer Updates。
- Equal Active GPU Time。

保存中间 Checkpoint，以便进行近似等训练时间比较。

不能只匹配训练步数而忽略额外视图计算成本。

## 8.4 第一轮不加入 K2

P62-A/P62-B 首先在普通 MLE 框架下独立验证。

避免同时改变：

- 序列化顺序。
- 边缘似然。
- MTP Loss。

只有 TLS 或 EML 独立出现明确收益，后续才研究与 K2 的组合。

---

# 九、训练与收敛监控

## 9.1 冒烟实验

每个实现先完成必要的短时训练测试。

验证：

- Loss 正常下降。
- 梯度有限。
- 模型参数实际更新。
- Checkpoint 正确保存与恢复。
- Batch 结构正确。
- 结构视图分组正确。
- 不存在未来 Token 泄漏。
- Causal Attention 未被破坏。

## 9.2 正式训练

优先沿用 P46 已验证的小规模训练协议。

根据实际 Benchmark 冻结：

- 模型规模。
- 总更新次数。
- 总 Token 曝光。
- 学习率。
- Batch Size。
- Warmup。
- Checkpoint 选择规则。
- 最大 GPU 预算。

工程正确性通过后必须实际训练。

不要因为 CPU 局部性指标提升不够明显，就直接否定真实生成实验。

## 9.3 Checkpoint

统一保存：

- 0%。
- 25%。
- 50%。
- 75%。
- 100%。

优先使用预注册的统一训练终点作为主要生成比较。

如果需要选择最优 Checkpoint，只能使用相同的验证规则。

不得因为不同模型 Loss 数学含义不同，就直接比较其 Loss 数值并选择最优模型。

## 9.4 共同验证指标

所有模型使用同一个冻结验证视图集合评价：

- Next-token NLL。
- Token Top-1。
- U/V 端点准确率。
- 完整边事件准确率。
- 长距离引用准确率。
- EOS 准确率。
- 多视图平均 NLL。
- 有限视图集合概率。

避免只用各自训练排序上的 NLL 宣称模型更好。

输出：

`reports/P62_training_configuration.md`

`reports/P62_training_curves.md`

`reports/P62_equal_exposure_comparison.md`

`reports/P62_equal_training_time.md`

---

# 十、端到端生成实验

这是本阶段最重要的正式评价。

不能仅凭局部性距离、NLL 或视图概率改善判定算法成功。

## 10.1 生成规模

每个主要训练臂：

- C0：500条。
- C2：500条。

六个训练臂预计共6,000条生成请求。

冻结 K2/W3 参考模型尽量使用相同请求清单补充评价。

如果资源不足，允许在正式结果揭盲前统一降低到每臂每种解码300条。

不得根据实验结果选择性增加某个方法的请求数量。

## 10.2 生成配置

统一：

- 属性目标。
- Request ID。
- Sampling Seed。
- Temperature。
- Top-k。
- Top-p。
- 最大序列长度。
- C0。
- C2。
- CIF 重构后端。
- StructureMatcher。
- CPU Worker 数量。

所有失败请求进入分母。

## 10.3 生成结果分析

统计：

- Syntax Validity。
- Parser Success。
- C2 Replay Success。
- CIF Reconstruction Success。
- Reasonable Structure Rate。
- Reasonable Unique Structures。
- Training-set-excluded Reasonable Unique Structures。
- 形成能代理 MAE。
- 目标属性有效命中率。
- 几何多样性。
- 端到端吞吐。

## 10.4 TLS 特有诊断

检查：

- 模型生成的事件顺序是否具有更强局部性。
- 训练阶段的局部性改善是否迁移到自由生成。
- 是否减少远距离结构引用错误。
- 是否降低 EOS 或闭合失败。
- 是否只是产生更容易通过 C2 的序列化形式。
- 是否改变图结构分布。
- 是否降低几何多样性。

## 10.5 EML 特有诊断

检查：

- 模型是否集中学习少数等价视图。
- 结构级概率质量是否提高。
- 同一晶体的重复生成率是否提高。
- 是否更容易复现训练结构。
- 是否改善 C0 自由生成。
- 是否改善 C2 实际结构产出。
- 是否提高训练集外合理唯一结构。
- 温度控制是否具有独立收益。

输出：

`reports/P62_generation_results.md`

`reports/P62A_generation_order_analysis.md`

`reports/P62B_generation_distribution_analysis.md`

---

# 十一、结构多样性和属性护栏

## 11.1 新颖性

使用冻结 StructureMatcher。

区分：

- 字符串不同。
- 节点重新编号。
- 边顺序不同。
- 等价周期图。
- 实际不同晶体结构。

不能将等价表示数量增长计为新颖性增长。

## 11.2 多样性

沿用 P30 几何评价：

- 平均两两几何距离。
- 平均最近邻距离。
- 独立角度指纹。
- 结构簇数量。
- 元素组成分布。

使用等样本数量抽样。

额外分析相同组成下的结构多样性，避免元素组成变化掩盖拓扑多样性变化。

## 11.3 属性控制

使用冻结 P0 形成能代理。

报告：

- 有效代理覆盖率。
- 代理 MAE。
- 目标窗口命中率。
- 全部请求有效命中率。
- 共同请求组上的误差比较。

不将代理结果称为真实 DFT。

## 11.4 计算效率

报告：

- 训练 GPU Hours。
- 推理 GPU 时间。
- Token/s。
- CIF 重构 CPU 时间。
- StructureMatcher 时间。
- 每分钟合理唯一结构。
- 每单位计算预算训练集外合理唯一结构。

不得使用事后挑选成功候选的预算截断结果宣称实际在线收益。

---

# 十二、预注册与 GO/STOP 判定

正式生成测试前生成：

`reports/P62_preregistered_analysis.md`

保存 SHA256。

## 12.1 主要研究终点

以 C2 下：

**训练集外合理唯一结构数 / 全部生成请求数**

作为主要终点。

C0 作为重要次要终点。

同时报告合理唯一结构率、属性控制、几何多样性和计算成本。

## 12.2 TLS 放行条件

A3 相对 A2/A1：

- 有独立的局部性改善证据。
- 训练集外合理唯一率具有实际增益。
- 不只是改善 NLL。
- 不只是改变序列化顺序。
- 合理性和多样性护栏通过。

建议主要实际意义门槛：

相比验证集预先确定的最强简单排序对照，训练集外合理唯一率提高至少3个百分点，且配对95% CI 下界大于零。

必须完整报告 A3 对所有主要对照的结果。

## 12.3 EML 放行条件

B2 或 B3 相对 B1：

- 使用完全相同的等价数据。
- 训练计算预算可比。
- 训练目标具有独立生成收益。
- 训练集外合理唯一率提高。
- 没有明显增加训练结构复现。
- 几何多样性通过护栏。

建议主要实际意义门槛：

训练集外合理唯一率提高至少3个百分点，且配对95% CI 下界大于零。

如果 B2 已经有效但 B3 没有额外收益，保留 B2，不强行推广温度控制改进。

## 12.4 合理率护栏

建议：

合理结构率下降不超过2个百分点。

## 12.5 多样性护栏

主要几何距离至少保留对应强基线的90%。

必须同时报告相同组成分层及独立角度指标。

## 12.6 属性护栏

形成能代理 MAE 恶化原则上不超过0.05 eV/atom。

同时检查全部请求有效命中率。

## 12.7 C0 退化处理

必须完整报告 C0 结果。

如果方法只改善 C2、但显著损害 C0：

只能定位为 C2 部署条件下的特定训练方法。

不得宣称全面改善 MatterGPT。

## 12.8 统计协议

使用 Request Group 配对 Bootstrap。

每次重抽样重新计算集合级结构去重、新颖性和多样性。

不能直接对最终唯一结构数量进行普通独立样本统计。

预先确定 TLS 和 EML 两组主要比较，并处理多重比较问题。

本轮只有一个训练 Seed。

所有区间仅反映固定模型下的请求级不确定性。

不能描述为跨训练 Seed 稳定性。

## 12.9 最终分类

### GO

至少一条路线：

- 通过工程正确性。
- 优于对应简单强基线。
- 达到实际生成收益门槛。
- 通过主要质量护栏。
- 有明确的计算机算法机制。

允许进入下一阶段独立三 Seed 验证。

### CONDITIONAL GO

存在正向生成信号，但统计区间不足、预算不足或仅有部分终点通过。

允许一次针对明确根因的有限复核。

不直接宣布创新成立。

### STOP

出现以下情况：

- TLS 不优于普通 BFS/DFS 或随机排序。
- EML 不优于相同数据的普通多视图 MLE。
- 只改善训练 Loss，没有实际生成收益。
- 收益主要来自额外计算或数据曝光。
- 新颖性下降。
- 几何多样性严重退化。
- 无法建立公平对照。

只否定当前实现和配置。

不扩大为对整个图排序或边缘似然算法家族的否定。

---

# 十三、资源配置

服务器：

`compute-2`

允许使用物理 GPU：

**GPU 0、GPU 5。**

允许与其他任务共享。

禁止：

- 独占 GPU。
- 终止其他任务。
- 修改其他任务配置。
- 使用未授权的其他物理 GPU。

## 13.1 启动检查

```bash
nvidia-smi
nvidia-smi -L
nvidia-smi pmon -c 1
lscpu
free -h
df -h
```

记录实际设备映射、已有进程、可用显存和 CPU 负载。

## 13.2 调度

资源允许时：

- GPU0：P62-A 图排序实验。
- GPU5：P62-B 边缘似然实验。

共同 MLE 和多视图 MLE 基线只训练一次。

如果两张卡负载差异较大：

- 允许顺序训练。
- 允许动态调整任务队列。
- 必须记录实际物理设备。
- 不能将共享负载差异解释为算法加速。

在不影响其他任务的前提下，尽可能保持指定 GPU 有任务运行。

## 13.3 总预算

建议上限：

**4 GPU·h。**

包括：

- 训练冒烟。
- 六个主要训练臂。
- 必要验证。
- C0/C2 生成。
- 强基线复评。

先 Benchmark，再冻结正式规模。

如果预算不足，优先保证：

1. 公平的共同基线。
2. A2/A3 完整比较。
3. B1/B2/B3 完整比较。
4. 端到端生成评价。

不得通过严重欠训练制造 STOP 结论。

如果无法在预算内完成有意义的训练，标记资源限制或 INCONCLUSIVE。

## 13.4 CPU 重构超时处理

吸取 P61-C 单个 CPU 重构任务长时间阻塞的教训。

必须：

- 设置统一的单任务超时。
- 使用独立可回收 Worker。
- 记录超时样本。
- 定期保存队列进度。
- 支持断点恢复。
- 保留失败请求分母。

超时阈值以历史实际重构时间分布和正式评价协议为依据，在实验前冻结。

不能因为单个重构任务卡住而直接丢弃剩余整个正式队列。

不得只对某个方法使用不同超时标准。

---

# 十四、正式执行顺序

1. 核查 P29、P43、P46、P48 历史源码。
2. 复现 AutoGraph/G2PT 的相关图排序机制。
3. 复现 Order Matters/Graph Generation MLE 的概率建模核心。
4. 冻结共同数据集和初始化。
5. 构建认证等价视图集合。
6. 实现 BFS/DFS 和 TLS。
7. 验证周期图等价与 C2 兼容性。
8. 实现普通多视图 MLE、B2 和 B3。
9. 完成概率目标和梯度正确性测试。
10. 测量训练速度与显存。
11. 冻结实验矩阵、预算和预注册门槛。
12. 训练共同基线。
13. 并行训练 TLS 和 EML 实验臂。
14. 完成统一验证。
15. 完成 C0/C2 正式生成。
16. 完成 CIF 重构和结构去重。
17. 完成新颖性、多样性和属性评价。
18. 完成等训练预算比较。
19. 分别给出 P62-A 和 P62-B 的 GO/STOP。
20. 根据结果提出下一阶段计划。

不要只输出研究计划。

只要基本工程正确性、数据隔离和资源门槛通过，就实际完成训练与端到端生成。

---

# 十五、交付物

新建：

`experiments/P62_serialization_marginal_likelihood/`

注意：

原 P62-SCJD 三 Seed 计划仍然关闭。

本目录属于独立研究方向，不覆盖任何历史实验。

建议目录：

```text
P62_serialization_marginal_likelihood/
├── README.md
├── literature/
├── official_repositories/
├── src/
├── configs/
├── manifests/
├── equivalent_views/
├── serialization/
├── checkpoints/
├── generation/
├── reconstruction/
├── metrics/
├── logs/
├── figures/
├── reports/
└── SHA256SUMS
```

核心报告：

1. `P62_historical_mechanism_audit.md`
2. `P62_source_code_audit.md`
3. `P62_related_work_novelty_matrix.md`
4. `P62_dataset_and_model_freeze.md`
5. `P62A_serialization_algorithm.md`
6. `P62A_periodic_graph_equivalence.md`
7. `P62A_locality_analysis.md`
8. `P62A_c2_compatibility.md`
9. `P62B_marginal_likelihood_math.md`
10. `P62B_loss_implementation.md`
11. `P62B_gradient_equivalence.md`
12. `P62B_view_collapse_analysis.md`
13. `P62_training_configuration.md`
14. `P62_training_curves.md`
15. `P62_equal_exposure_comparison.md`
16. `P62_equal_training_time.md`
17. `P62_generation_results.md`
18. `P62A_generation_order_analysis.md`
19. `P62B_generation_distribution_analysis.md`
20. `P62_diversity_novelty_analysis.md`
21. `P62_property_control.md`
22. `P62_compute_efficiency.md`
23. `P62_preregistered_analysis.md`
24. `P62A_decision.md`
25. `P62B_decision.md`
26. `P62_final_decision.md`
27. `P62_experiment_summary.csv`

保存全部：

- 官方源码 Commit。
- 原始训练数据 Manifest。
- 等价视图 Manifest。
- 图等价证明记录。
- 排序前后 Token。
- 局部性目标值。
- Batch Manifest。
- 初始化 Checkpoint。
- 训练 Checkpoint。
- 训练日志。
- 梯度诊断。
- 视图权重。
- 生成请求。
- 生成 Token。
- CIF。
- StructureMatcher 结果。
- 几何指纹。
- 属性代理。
- GPU/CPU 资源记录。
- 失败和超时日志。
- 统计脚本。
- 输入输出 SHA256。

---

# 十六、最终必须回答的问题

1. AutoGraph 和 G2PT 的哪些机制能够迁移到 SLICES？
2. 原始 SLICES 序列是否存在明显的结构局部性问题？
3. 简单 BFS/DFS 是否能够改善局部性？
4. TLS 是否优于简单图遍历排序？
5. 局部性改善是否能够降低 Transformer 的预测难度？
6. 排序是否改善自由生成，而不只是 Teacher Forcing？
7. TLS 是否优于随机等价增强？
8. 是否存在排序导致 C2 接受情况变化的现象？
9. EML 是否正确实现有限视图边缘似然？
10. EML 是否优于使用相同数据的普通多视图 MLE？
11. 是否存在视图概率坍缩？
12. 温度控制能否缓解视图坍缩？
13. 温度控制是否具有独立生成收益？
14. TLS 和 EML 是否改善训练集外合理唯一结构？
15. 是否保持几何多样性？
16. 是否保持属性控制能力？
17. 是否改善 C0？
18. 是否改善 C2？
19. 是否优于 K2/W3 强基线？
20. 实际训练和推理成本是多少？
21. 哪个方向值得进入三 Seed 验证？
22. 哪个方向具有更明确的计算机算法贡献？
23. 是否具备成为硕士论文第二个算法创新点的潜力？

---

# 十七、后续研究路线

## 情况一：TLS 通过

下一阶段研究：

- 三 Seed 独立确认。
- BFS/DFS/RCM 消融。
- 不同排序目标消融。
- TLS 与 K2 组合。
- 局部性与生成收益的机制分析。

## 情况二：EML 通过

下一阶段研究：

- 三 Seed 独立确认。
- K=2/4/8 等价视图规模。
- 视图采样策略。
- Importance Sampling。
- 变分生成顺序推断。
- EML 与 K2 组合。

## 情况三：两者均通过

再考虑：

**Topology-aware Equivalence-Marginalized Training。**

将结构局部性排序与等价表示边缘似然结合。

必须保留独立消融，证明联合方法是否具有互补收益。

## 情况四：两者均 STOP

不继续反复搜索排序参数和温度参数。

保留完整阴性结果。

下一独立研究方向：

**Conditional Transformer VAE for SLICES。**

参考成熟的 Transformer VAE 和条件潜变量生成工作。

使用已有 SLICES 数据训练：

- Bidirectional Encoder。
- Conditional Latent Prior。
- MatterGPT Decoder。
- Posterior Collapse 防护。
- C2 解码。

本阶段不提前启动 VAE 训练。

---

# 十八、严格执行纪律

1. P14—P61-C 历史文件全部只读。
2. 不覆盖历史 Checkpoint。
3. 不修改原始 MatterGPT 架构。
4. 不修改 C0/C2。
5. 不修改 Tokenizer。
6. 不新增材料数据库。
7. 不开展 DFT。
8. 不重复训练 GA-SRM。
9. 不重新训练 MDLM。
10. 不重新启动 SCJD。
11. 不将图重排序错误解释为等价变换。
12. 不丢失周期平移标签。
13. 不使用目标完整图辅助自由生成。
14. 不将不同字符串计为不同晶体。
15. 不将普通 DFS 或 RCM 宣称为原创算法。
16. 不将有限视图 LogSumExp 称为完整图精确边缘似然。
17. 不将长度归一化概率冒充完整序列概率。
18. 不允许 B1/B2/B3 使用不同视图数据。
19. 不使用正式测试结果选择排序策略。
20. 不使用正式测试结果选择温度。
21. 不将 NLL 改善等同于生成收益。
22. 不只与弱基线比较。
23. 不隐瞒额外训练计算。
24. 不删除失败请求。
25. 不将请求级区间当作训练 Seed 统计。
26. 不超过冻结 GPU 预算。
27. 不终止其他任务。
28. 不为了获得 GO 修改预注册门槛。
29. 不将代理属性结果称为 DFT。
30. 所有成功、失败和阴性结果完整归档。

---

# 十九、最终执行指令

现在开始执行 P62。

本轮在 compute-2 物理 GPU 0、5 共享模式下，分别探索：

**P62-A：拓扑感知的局部性保持序列化。**

**P62-B：等价表示边缘似然训练。**

优先复现成熟开源算法，再进行小而明确的 SLICES 专用改进。

尽可能共享共同基线，减少重复训练。

完成必要的数学、结构等价和数据隔离验证后，直接开展预算内单 Seed 训练及端到端生成实验。

最终必须以合理唯一结构、训练集外新颖性、几何多样性、属性控制和计算成本判断算法价值。

不要为了获得一个新算法名称而增加复杂度。

不要仅完成 CPU 探针后停止。

真正的目标是找到具有可重复实际收益、能够成为计算机硕士论文第二个核心算法贡献的方法。