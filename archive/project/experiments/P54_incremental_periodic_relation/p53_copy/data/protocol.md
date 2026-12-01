# P53：Periodic Graph Relation Joint Prediction
# 面向 SLICES 结构化生成的周期图关系联合预测研究

## 一、研究目标

项目目录：

`@PROJECT_ROOT@`

毕业论文：

《基于深度学习的材料逆向生成》

研究方向：

- Transformer。
- Multi-Token Prediction。
- Structured Sequence Modeling。
- Periodic Graph Representation。
- Auxiliary Graph Prediction。
- Equivariant Learning。
- Multi-task Learning。
- Autoregressive Generation。

本阶段研究一个新的 MTP 改进方向：

**Periodic Graph Relation Joint Prediction（PGRJP，周期图关系联合预测）。**

核心思想：

标准 MTP 主要学习未来 Token 的预测。

PGRJP 尝试让模型在预测 Token 的同时，学习 SLICES 序列背后的周期图关系。

希望利用周期图关系作为辅助监督，改善模型对结构化序列的理解能力。

本阶段不训练完整 Transformer，不使用 GPU。

先通过 CPU 实验证明：

1. 周期图关系能否从现有 SLICES 和 CIF 中可靠提取？
2. 同一个晶体的不同等价序列化是否具有一致的周期图关系表示？
3. 关系表示是否能够正确处理节点重编号、边顺序变化、边方向反转和周期基变换？
4. 仅使用当前 Prefix 能否获得有效的图关系预测信号？
5. 图关系特征是否提供超越元素组成、节点数、边数、晶系和序列长度的独立信息？
6. 该方法是否与 P18、P19、P20、P35、P41 已有方法存在实质区别？
7. 是否值得进入下一阶段 GPU Pilot？

**本阶段不要求证明生成收益，但必须证明关系目标具有可靠性、因果性和独立信息量。**

---

# 二、历史研究背景与机制去重

首先读取以下历史实验：

`experiments/P18_graph_attention_cpu/`

`experiments/P19_legal_endpoint_loss/`

`experiments/P20_multiview_contrastive_cpu/`

`experiments/P26_dataset_reconstruction/`

`experiments/P30_constrained_curriculum/`

`experiments/P35_factorized_structured_head/`

`experiments/P41_coarse_to_fine_generation/`

`experiments/P43_structured_sequence_research/`

`experiments/P50_mtp_future_supervision_research/`

`experiments/P51_mtp_forensic_audit/`

`experiments/P52_top_fp32_precision/`

重点研究以下历史结论。

### 2.1 P18：Graph-aware Attention

历史结论：

Graph Bias 的端点预测没有达到预注册概率质量门。

Top-1 虽有小幅改善，但交叉熵恶化。

不能简单重新增加图注意力偏置。

### 2.2 P19：Legal Endpoint Loss

历史结论：

合法集合归一化损失没有可靠改善端点排名。

不能重新设计一个形式相似的合法端点分类 Loss。

### 2.3 P20：多视图对比学习

历史结论：

等价 SLICES 多视图能够稳定构造。

但冻结表示上的检索收益主要来自元素组成等简单信息。

不能简单通过增加对比学习 Loss 声称学习到了周期图结构。

### 2.4 P35：Factorized Structured Head

历史结论：

Pointer 输出头明显低于原始词表分类头。

不能重新设计一个简单的 U/V/周期标签分类头。

### 2.5 P41：Coarse-to-Fine Generation

历史结论：

节点数、边密度等粗结构计划无法提供控制组成后的可靠增量。

不能将节点数、边数、晶系等统计量包装成新的图关系预测。

### 2.6 P50—P52：MTP

TOP、MuToR、LightMTP、FP32 TOP 均未通过完整生成放行。

标准 K=2 MTP 保留为有效训练方法。

PGRJP 不应只是再次增加一个未来 Token 预测头。

### 2.7 机制去重要求

建立机制对照表：

| 历史方法 | 已有机制 | PGRJP 必须体现的区别 |
|---|---|---|
| P18 Graph Bias | 图关系修改 Attention | 不只是增加 Attention Bias |
| P19 Legal Loss | 合法端点集合归一化 | 不只是重新定义端点概率 |
| P20 Contrastive | 等价序列化表示检索 | 不只是全局结构向量对比 |
| P35 Pointer | U/V/周期标签分类 | 不只是替换输出 Head |
| P41 Coarse Plan | 节点数、边密度预测 | 不只是预测结构统计量 |
| P49 Sequential MTP | 未来 Token 条件预测 | 不只是改变预测顺序 |
| P52 TOP | 未来 Token 排序 | 不再使用 Token 排序目标 |

**PGRJP 的潜在区别是：以周期图关系集合为联合监督目标，并要求其在不同等价序列化下保持一致。**

必须通过数学定义和实验确定该机制是否真的独立。

如果与已有工作高度重复，应明确 STOP，不要为了论文创新而更换名称。

输出：

`reports/P53_historical_mechanism_audit.md`

---

# 三、P53-A：核查 SLICES 的真实周期图表示

首先检查官方 SLICES 项目源码：

https://github.com/xiaohang007/SLICES

以及 MatterGPT：

https://github.com/YuanNang/MatterGPT

SLICES-PLUS：

https://github.com/wbnbb/SLICES-PLUS

必须实际查看：

- SLICES 编码器。
- SLICES 解码器。
- CIF 到 SLICES 的转换。
- SLICES 到结构的重构。
- 节点声明规则。
- 边记录规则。
- 周期平移标签。
- 节点编号规则。
- 边方向规则。
- 晶胞基底的定义。
- 对称性处理。
- 原始结构和序列化结构之间的映射。

不能仅根据论文文字自行推断 SLICES 的 Token 含义。

## A1. 周期图数学表示

候选表示：

\[
G=(V,E)
\]

其中：

\[
E=\{(u,v,\mathbf n)\}
\]

- \(V\)：周期图节点。
- \(u\)：边起点。
- \(v\)：边终点。
- \(\mathbf n\in\mathbb Z^3\)：周期平移向量。

必须根据 SLICES 官方实现确认该表示是否与实际编码一致。

如果实际内部表示不同，以官方实现为准。

## A2. 周期图关系的组成

研究以下关系：

1. Node Identity：节点身份。
2. Edge Connectivity：节点连接关系。
3. Edge Direction：边方向。
4. Periodic Translation：周期平移。
5. Multi-edge Relation：节点之间的多重连接。
6. Cycle Relation：周期图中的闭合路径。
7. Node Neighborhood：节点邻居关系。

其中前四项为核心。

后面三项只有在现有图数据能够可靠构造时才纳入。

不需要为了增加复杂度而全部实现。

## A3. 重要约束

必须区分：

- 原始 SLICES 字符串。
- 解析后的周期图。
- CIF 重构得到的晶体结构。
- 经过晶体对称性标准化的结构。

这四者不能直接混为一谈。

特别是：

相同晶体结构不一定具有相同的原始节点编号和边顺序。

输出：

`reports/P53_periodic_graph_representation.md`

---

# 四、P53-B：建立等价序列化与周期图规范化机制

这是本阶段最重要的工作。

我们希望：

**同一个周期图即使采用不同的 SLICES 序列化形式，也能够得到一致的关系监督目标。**

## B1. 复用历史多视图数据

优先读取：

P20：

`experiments/P20_multiview_contrastive_cpu/`

P29：

`experiments/P29_serialization_cfg/`

重点复用已经通过 CIF 重构和 StructureMatcher 验证的等价视图。

历史数据审计显示：

- 1,847 个训练晶体中，1,734 个具备可用替代视图。
- 平均每个晶体有约4.695个有效视图。
- 95.10% 的晶体至少有两个有效视图。
- 曾有11对视图各自匹配源 CIF，但彼此没有匹配。

必须读取原始验证清单。

不能直接将所有候选序列都认定为等价。

隔离：

- 未通过源 CIF 匹配的视图。
- 互相不匹配的视图。
- 存在歧义的节点映射。
- 结构重构失败的视图。

不得重新修改历史等价判断阈值。

## B2. 节点重编号

给定节点置换：

\[
\pi:V\rightarrow V
\]

原始关系：

\[
(u,v,\mathbf n)
\]

映射为：

\[
(\pi(u),\pi(v),\mathbf n)
\]

验证：

- 节点身份映射正确。
- 边关系保持。
- 多重边数量保持。
- 周期平移保持。
- 关系集合一致。

不能直接比较原始节点 ID。

必须使用明确的节点映射或图同构算法。

## B3. 边顺序变化

对同一个图随机改变边记录顺序。

验证：

\[
E_{\mathrm{original}}
=
E_{\mathrm{permuted}}
\]

比较规范化关系集合。

## B4. 边方向反转

周期图边方向反转应遵守：

\[
(u,v,\mathbf n)
\equiv
(v,u,-\mathbf n)
\]

必须先通过官方解码器验证这一规则。

如果 SLICES 内部对方向有额外约定，遵守实际约定。

验证：

- 单条边反转。
- 多条边反转。
- 全部边反转。
- 反转后周期平移是否正确。
- CIF 重构结果是否保持等价。

不能只比较端点，忽略平移向量的符号。

## B5. 晶胞基底变化

必须研究周期平移坐标是否会因为晶胞基底变换而变化。

若晶格基底满足：

\[
A'=AU
\]

其中 \(U\) 是整数可逆变换矩阵，则周期坐标应满足保持相同物理平移的关系。

在列向量约定下，候选变换为：

\[
\mathbf n'=U^{-1}\mathbf n
\]

但必须根据官方 SLICES 的实际坐标约定推导，不能直接假定公式适用。

同时检查原子分数坐标和晶胞基底的共同变换。

所有变换必须保持物理位移一致。

## B6. 原子坐标周期包裹

如果节点分数坐标发生整数晶格平移：

\[
\mathbf x'_i=\mathbf x_i+\mathbf k_i
\]

则对应边平移标签也需要同步变化。

在上述坐标约定下，候选关系为：

\[
\mathbf n'=
\mathbf n-\mathbf k_v+\mathbf k_u
\]

必须通过真实 CIF 和解码器验证。

## B7. 规范化关系集合

研究是否能够构建：

\[
\mathcal R(G)
=
\operatorname{Canonicalize}(G)
\]

使以下变换下保持一致：

- 节点重编号。
- 边顺序变化。
- 边方向反转。
- 周期基底变换。
- 原子周期包裹。

如果某种变换无法可靠实现，明确记录。

不能通过简单排序 Token 字符串实现周期图规范化。

输出：

`reports/P53_equivalent_serialization_audit.md`

`reports/P53_periodic_graph_canonicalization.md`

`reports/P53_equivalence_statistics.csv`

---

# 五、P53-C：设计周期图关系联合预测目标

本阶段不训练模型，但必须给出能够实际实现的数学定义。

核心是区别普通 Token 预测和周期图关系联合预测。

## C1. 原始自回归目标

\[
L_{\mathrm{NTP}}
=
-\sum_t
\log P_\theta(s_{t+1}|S_{\leq t},c)
\]

这是原始 MatterGPT 主任务。

不修改。

## C2. 周期图关系目标

候选定义：

\[
\mathcal R(G)
=
\{
(u,v,\mathbf n)
\}
\]

关系集合包含周期图中的边及其平移关系。

对于一个当前 Prefix：

\[
P_t=S_{\leq t}
\]

通过增量解析器得到：

\[
G_t=\operatorname{Parse}(P_t)
\]

其中 \(G_t\) 只能包含前缀中已经完整提交的节点和边。

定义剩余关系集合：

\[
\mathcal R_t^{\mathrm{future}}
=
\mathcal R(G)
\setminus
\mathcal R(G_t)
\]

这里：

- 完整晶体的周期图关系只作为训练监督标签。
- 当前 Prefix 解析出的图状态才允许作为模型输入。
- 未来边关系不能输入当前编码器。
- 未提交完整的边不能提前进入当前图状态。

注意：

\(\mathcal R_t^{\mathrm{future}}\) 是训练标签，不是模型输入。

必须确保两者严格分离。

## C3. 联合关系预测

研究预测未来关系集合：

\[
\hat{\mathcal R}_t
=
f_\phi(h_t,G_t)
\]

其中：

- \(h_t\)：当前 Transformer 隐藏状态。
- \(G_t\)：当前因果前缀已经提交的图状态。
- \(\hat{\mathcal R}_t\)：未来周期图关系预测。

候选目标：

\[
L_{\mathrm{relation}}
=
D(
\hat{\mathcal R}_t,
\mathcal R_t^{\mathrm{future}}
)
\]

这里的距离函数不能直接随意定义。

必须研究：

- Set Prediction。
- Multi-label Prediction。
- Bipartite Matching。
- Permutation-invariant Loss。
- Multi-relational Graph Prediction。

优先使用能够处理节点置换不变性的关系集合损失。

不能简单使用一个 U/V 分类头替代原始 LM Head。

## C4. 候选联合目标

如果上述关系目标通过可行性检查，未来可考虑：

\[
\boxed{
L=
L_{\mathrm{NTP}}
+
\lambda_{\mathrm{rel}}L_{\mathrm{relation}}
}
\]

本阶段不确定 \(\lambda_{\mathrm{rel}}\)。

不进行 Loss 权重调参。

只证明：

- 关系目标可构造。
- 关系目标可靠。
- 关系目标具有独立信息量。
- 关系目标具有等价序列化一致性。

## C5. 关系目标的三个版本

为了防止目标过于复杂，先比较三个候选：

### R1：Periodic Edge Set

预测未来完整周期边集合。

核心关系：

\[
(u,v,\mathbf n)
\]

### R2：Node-pair Relation

预测节点对之间的关系类型及周期平移类别。

核心研究：

同一节点对是否存在多个不同周期连接。

### R3：Cycle/Connectivity Relation

预测多个边共同构成的图结构关系。

例如：

- 连通分量。
- 周期路径。
- 闭合路径。
- 节点邻域关系。

R3 只有在关系标签可以可靠提取时才保留。

不要将所有关系任务同时加入模型。

## C6. 与 P35 的差异

P35 预测的是当前边的 U/V/周期标签。

PGRJP 的候选目标是：

**在当前 Prefix 条件下，对未来多个周期图关系进行置换不变的联合集合预测。**

但必须确认这种联合集合预测并未被现有 Pointer、Graph Completion 或 Graph-to-Sequence 工作完整覆盖。

如果只是将 P35 的分类头扩大成多标签输出，不能认定为新的算法创新。

输出：

`reports/P53_relation_prediction_objective.md`

`reports/P53_relation_loss_design.md`

`reports/P53_mechanism_novelty_analysis.md`

---

# 六、P53-D：因果性与未来信息泄漏验证

这是本阶段必须通过的门槛。

## D1. 当前前缀解析

使用 P18 已验证的增量解析和 P30 的 C2 Prefix Parser。

当前状态：

\[
G_t=\operatorname{Parse}(S_{\leq t})
\]

只允许使用：

- 已经声明的节点。
- 已经完整提交的边。
- 已经确定的周期标签。
- 当前合法 Token 集合。
- 当前可计算的闭合状态。

禁止使用：

- 未来边端点。
- 未来周期标签。
- 最终节点总数。
- 最终边总数。
- 最终晶体的完整周期图作为输入。
- 完整 CIF 的最终结构信息。

## D2. 后缀扰动

固定当前前缀：

\[
P_t=S_{\leq t}
\]

构造多个不同后缀：

\[
S_{>t}^{(1)},
S_{>t}^{(2)},
\ldots
\]

分别替换、截断或随机化后缀。

验证当前输入特征：

\[
q_t^{(1)}
=
q_t^{(2)}
\]

必须保证：

- Prefix Token ID 完全一致。
- Parser State 完全一致。
- 已提交图状态一致。
- 当前合法集合一致。
- 当前关系输入特征一致。

如果使用缓存的模型隐藏状态，还必须验证其一致性。

## D3. 标签与输入分离

允许未来关系集合：

\[
\mathcal R_t^{\mathrm{future}}
\]

作为训练标签。

但禁止将其任何组成部分放入：

- 当前 Prefix Encoder。
- 当前 Attention Key/Value。
- 当前 Node Memory。
- 当前图关系特征。
- 当前权重计算输入。

未来关系标签变化时，当前输入表示必须保持不变。

## D4. 特殊情况

必须检查：

1. 未完成的边三元组。
2. 首端点已生成但第二端点未生成。
3. 第二端点已生成但周期标签未生成。
4. 周期标签完整提交。
5. 节点尚未完全覆盖。
6. 合法 EOS 前缀。
7. EOS 后缀。
8. Padding。
9. 不完整序列。
10. 非法前缀。

不能把部分边记录误认为完整周期图关系。

## D5. 因果性验收

所有历史图状态和当前输入特征必须在后缀替换、截断和扰动下保持一致。

输出：

`reports/P53_causal_prefix_audit.md`

`reports/P53_future_information_leakage.md`

---

# 七、P53-E：不同等价序列化下的预测一致性

这是本阶段最重要的独立性实验。

## E1. 同晶体不同 SLICES

使用已经认证的等价序列化视图。

对同一个晶体：

\[
G(S^{(1)})\cong G(S^{(2)})
\]

检查规范化周期图关系：

\[
\mathcal R(G(S^{(1)}))
=
\mathcal R(G(S^{(2)}))
\]

这里必须使用节点映射。

不能直接比较不同序列化中的节点编号。

## E2. 前缀对齐

不同序列化形式的 Prefix 长度可能不同。

不能直接按照相同 Token 位置对齐。

需要建立图事件进度对齐：

- 已声明节点数量。
- 已提交完整边数量。
- 已覆盖节点数量。
- 已提交周期关系数量。

使用这些可观测的前缀事件建立对应关系。

## E3. 关系预测一致性

如果同一个晶体有两个等价序列化：

分别构造：

\[
P_t^{(1)},P_u^{(2)}
\]

将预测的关系映射到统一规范节点 ID。

比较：

- 关系集合 Jaccard。
- Edge Set Exact Match。
- 周期标签一致率。
- 关系排序一致性。
- 多边关系一致性。

注意：

本阶段如果没有训练好的 PGRJP 模型，不得伪造模型预测一致性。

可以先验证：

1. 监督目标一致性。
2. 前缀特征一致性。
3. 规范化关系标签一致性。
4. 简单 CPU 探针的预测一致性。

这些结果必须分别报告。

## E4. 不同变换下的测试

至少测试：

- 节点重编号。
- 边顺序随机化。
- 边方向反转。
- 等价 SLICES 替代序列。
- 周期基底变化。
- 原子周期包裹。

对无法从历史数据构造的变换，明确标记未测试。

输出：

`reports/P53_serialization_invariance.md`

---

# 八、P53-F：关系预测是否具有独立信息量？

不能只证明标签可以生成。

必须证明周期图关系具有超越简单统计特征的独立信息。

## F1. 数据规模

优先使用 P26 已审计数据：

- 1,903 个训练晶体。
- 238 个验证晶体。
- 238 个测试晶体。

但具体划分以当前正式 Manifest 为准。

不能擅自将不同版本数据混合。

本阶段不使用测试集选择方法。

所有模型和特征选择只能使用训练与验证部分。

## F2. 基础特征对照

建立：

B0：简单统计特征。

包括：

- 元素组成。
- 节点数量。
- 边数量。
- 序列长度。
- 晶系。
- 形成能条件。
- 带隙条件（仅使用该任务已有的合法训练标签）。

B1：Prefix 可观测图特征。

包括：

- 已声明节点数。
- 已提交边数。
- 当前度数分布。
- 已提交连通关系。
- 已提交周期平移统计。
- 已知局部邻域。

B2：完整周期图关系特征。

仅作为分析上限，不允许输入因果模型。

B3：等价序列化规范化关系特征。

使用统一规范节点 ID 和周期图关系集合。

## F3. 预测任务

优先研究：

1. 未来周期边集合。
2. 未来节点对连接关系。
3. 未来周期平移关系。
4. 多边关系。
5. 周期路径和连通关系。

不同目标分别评价。

不要把所有关系压缩成一个准确率。

## F4. CPU Probe

只允许轻量 CPU 模型：

- Logistic Regression。
- Ridge Regression。
- 小型 MLP。
- 简单 Multi-label Classifier。

不能训练完整 MatterGPT Transformer。

如果已有冻结隐藏状态缓存，可以使用，但必须核对其模型版本和数据来源。

如果没有缓存，不要为了获取隐藏状态而在 CPU 上运行完整大模型。

优先使用可解释的 Prefix 特征完成第一轮验证。

## F5. 统计方法

使用 Crystal Group 隔离。

同一晶体的所有等价 SLICES 视图必须在同一个数据划分。

不能将同一晶体不同序列化形式分散到训练和验证集。

额外控制：

- 组成。
- 晶系。
- 节点数。
- 边数。
- 序列长度。

采用：

- Grouped Cross-validation。
- Crystal-level Bootstrap。
- Permutation Test。
- Partial R²。
- PR-AUC。
- Macro F1。
- Micro F1。
- Exact Set Match。
- Calibration。

重点比较：

\[
\Delta R^2
=
R^2(B1)-R^2(B0)
\]

以及在相同分组验证下的预测损失变化。

如果周期图关系不能超越简单组成和长度特征，则不进入 GPU Pilot。

## F6. 标签基准线

建立：

- Random Predictor。
- Majority Predictor。
- Composition-only Predictor。
- Prefix-count Predictor。
- Prefix-graph Predictor。

只有 Prefix-graph 相对基础对照提供可靠增量，才能证明当前前缀中的图关系有独立信息。

完整图关系预测器只作为 Oracle 上限。

不能将 Oracle 性能作为真实模型能力。

输出：

`reports/P53_relation_information_value.md`

`reports/P53_cpu_probe_results.md`

---

# 九、P53-G：检查与已有算法的真正区别

必须进行专门的新颖性审计。

重点检索：

- Graph-aware Language Modeling。
- Graph-to-Sequence Auxiliary Prediction。
- Periodic Graph Neural Networks。
- Periodic Graph Representation Learning。
- Equivariant Graph Prediction。
- Molecular Graph Completion。
- Joint Edge Prediction。
- Set Prediction for Graph Generation。
- Multi-task Learning for Structured Generation。
- Serialization-invariant Graph Learning。

重点检查：

1. 是否已有方法预测未来完整边集合？
2. 是否已有周期图关系联合预测？
3. 是否已有等价序列化不变的图辅助监督？
4. 是否已有节点重编号不变的集合损失？
5. 是否已有在自回归序列生成中联合预测周期平移关系的方法？

必须给出：

- 论文名称。
- 作者。
- 年份。
- 会议或期刊。
- arXiv 或正式论文链接。
- GitHub。
- 是否有真实训练代码。
- 是否有预训练权重。
- 原方法解决什么问题。
- 与 PGRJP 的差异。
- 可以复用的代码。

不能编造论文或 GitHub。

如果某项来源无法访问，标记未核实。

特别要求：

**不要将普通图结构预测直接包装成全新的算法。**

如果 PGRJP 只是已有 Graph Completion 在 SLICES 上的迁移，应准确定位为领域算法适配。

输出：

`reports/P53_literature_audit.md`

`reports/P53_novelty_audit.md`

---

# 十、P53-H：PGRJP 候选网络架构设计

只有前三个阶段通过，才提出下一阶段的网络结构。

本阶段不实现完整 GPU 模型。

候选架构：

```text
                 SLICES Tokens
                       |
                       v
              MatterGPT Transformer
                       |
                       v
                 Hidden State h_t
                       |
             +---------+---------+
             |                   |
             v                   v
       Original LM Head     Periodic Relation Head
             |                   |
             v                   v
       Next Token Loss     Future Relation Set Loss
             |                   |
             +---------+---------+
                       |
                       v
                   Joint Loss
```

候选目标：

\[
L=
L_{\mathrm{NTP}}
+
\lambda_{\mathrm{rel}}L_{\mathrm{relation}}
\]

## H1. Relation Head

优先研究置换不变的周期边集合预测。

不能直接使用固定节点编号分类。

必须解决：

- 不同序列化下节点编号不同。
- 边顺序不同。
- 边方向可能反转。
- 周期标签需要规范化。
- 多重边。
- 周期关系的多样性。

## H2. Set Prediction

考虑：

\[
L_{\mathrm{set}}
=
\min_{\pi}
\sum_i
\ell(
\hat r_i,r_{\pi(i)}
)
\]

但需要注意：

- 直接 Hungarian Matching 的计算成本。
- 空关系槽位。
- 多重边。
- 不同关系数量。
- 周期平移类别。
- 节点映射。

不能直接假定 Hungarian Loss 就能解决全部周期图等价问题。

## H3. Serialization Consistency

研究同一晶体的不同等价序列化是否能够得到一致的规范化关系预测：

\[
L_{\mathrm{inv}}
=
D(
\hat{\mathcal R}^{(1)},
\hat{\mathcal R}^{(2)}
)
\]

但是 P20 的对比学习已经失败。

因此不能只增加一个普通全局向量对比 Loss。

必须对齐具体周期图关系，并使用正确的节点映射和周期平移等价关系。

## H4. 推理路径

第一版优先保持：

- 原始 MatterGPT Backbone。
- 原始 Next Token Head。
- 原始 C0/C2 解码。
- Relation Head 只在训练时使用。

不增加推理阶段的结构预测网络。

这样可以将研究重点集中在辅助关系监督是否改善共享 Transformer 表示。

输出：

`reports/P53_candidate_architecture.md`

---

# 十一、P53-I：GO / STOP 判定

本轮必须给出明确的 CPU 准入判定。

## GO：允许进入小规模 GPU Pilot

需要同时满足：

1. 周期图关系可以从现有 SLICES/CIF 可靠提取。
2. 等价序列化下关系目标具有较高一致性。
3. 节点重编号、边方向和周期变换处理正确。
4. 当前 Prefix 关系状态通过因果性检查。
5. 不存在未来信息泄漏。
6. Prefix 图关系特征提供超越组成、节点数、边数、晶系和长度的独立信息。
7. 与 P18、P19、P35 有明确的机制差异。
8. 具有可以实际实现的联合关系损失。
9. 计算成本具有可行性。

GO 只代表允许进行小规模 GPU Pilot，不代表算法创新成立。

## CONDITIONAL GO

如果：

- 周期图关系能够可靠提取。
- 等价序列化一致性通过。
- 因果性通过。
- 但独立预测信息量有限或数据覆盖不足。

允许进一步完善标签和关系目标，不允许直接进入完整模型训练。

## STOP

出现以下情况：

- 周期图关系无法可靠规范化。
- 不同等价序列化的关系目标经常冲突。
- 主要信号可以被组成和节点数量解释。
- Prefix 关系特征没有独立增量。
- 与 P35 或其他已有方法高度重复。
- 无法定义合理的置换不变损失。
- 发现未来信息泄漏且无法修复。

必须如实 STOP。

不能为了寻找第二创新点而强行放行。

---

# 十二、P53-J：资源与执行纪律

服务器：

compute-2。

本轮严格 CPU Only。

GPU 使用：

**0 GPU·h。**

不得调用：

- CUDA。
- GPU Forward。
- GPU Backward。
- GPU Inference。
- 新模型训练。
- 新结构生成。

允许使用：

- Python。
- PyTorch CPU。
- NumPy。
- SciPy。
- Pandas。
- NetworkX。
- pymatgen。
- 官方 SLICES Parser。
- StructureMatcher。
- CPU 轻量预测器。

开始前检查：

```bash
nvidia-smi
lscpu
free -h
df -h
```

不得影响其他任务。

P14—P52 全部历史文件只读。

不覆盖历史 Checkpoint。

不修改历史数据划分。

不使用未经认证的旧 Alex 数据。

---

# 十三、P53-K：交付物

建立：

`experiments/P53_periodic_graph_relation_prediction/`

生成：

1. `reports/P53_historical_mechanism_audit.md`
2. `reports/P53_periodic_graph_representation.md`
3. `reports/P53_equivalent_serialization_audit.md`
4. `reports/P53_periodic_graph_canonicalization.md`
5. `reports/P53_equivalence_statistics.csv`
6. `reports/P53_relation_prediction_objective.md`
7. `reports/P53_relation_loss_design.md`
8. `reports/P53_causal_prefix_audit.md`
9. `reports/P53_future_information_leakage.md`
10. `reports/P53_serialization_invariance.md`
11. `reports/P53_relation_information_value.md`
12. `reports/P53_cpu_probe_results.md`
13. `reports/P53_literature_audit.md`
14. `reports/P53_novelty_audit.md`
15. `reports/P53_candidate_architecture.md`
16. `reports/P53_decision.md`
17. `reports/P53_experiment_summary.csv`

保存：

- SLICES Parser 版本。
- CIF 输入清单。
- 等价视图 Manifest。
- 节点映射。
- 周期边三元组。
- 规范化关系集合。
- 基底变换记录。
- 原子周期包裹记录。
- Prefix State Manifest。
- Future Relation Target Manifest。
- 因果性测试结果。
- 预测探针结果。
- 分组验证结果。
- 统计脚本。
- 输入 SHA256。
- 输出 SHA256。

---

# 十四、最终必须回答的问题

1. SLICES 的真实周期图关系如何表示？
2. 如何从 CIF 和 SLICES 得到一致的周期图？
3. 不同等价序列化是否能够恢复相同关系集合？
4. 节点重编号是否保持关系一致？
5. 边顺序变化是否保持关系一致？
6. 边方向反转是否正确处理周期平移符号？
7. 晶胞基底变化是否正确处理周期坐标？
8. 原子周期包裹是否正确调整边平移标签？
9. 当前 Prefix 是否可以无损恢复已提交图关系？
10. 是否存在未来信息泄漏？
11. 未来周期图关系能否作为合法辅助监督？
12. Prefix 图关系是否具有独立信息量？
13. 是否超越组成、节点数、边数和晶系等简单特征？
14. 是否超越 P20 普通对比学习的能力？
15. 是否与 P35 Pointer Head 有实质区别？
16. 是否存在合理的置换不变联合关系损失？
17. 是否值得进入 GPU Pilot？
18. 是否具有计算机算法创新潜力？
19. 如果通过，下一阶段最小可行网络是什么？
20. 如果失败，MTP 下一步应研究什么？

---

# 十五、严格执行纪律

1. P14—P52 历史文件全部只读。
2. 不覆盖历史 Checkpoint。
3. 不修改 C0。
4. 不修改 C2。
5. 不修改 Tokenizer。
6. 不启动 GPU。
7. 不启动完整 Transformer 训练。
8. 不生成新 SLICES。
9. 不开展 DFT。
10. 不扩大材料数据库。
11. 不使用未经认证的旧 Alex 数据。
12. 不使用测试集设计算法。
13. 不将完整 CIF 信息作为 Prefix 输入。
14. 不将未来周期图关系标签作为当前输入。
15. 不将未来标签监督错误认定为信息泄漏。
16. 不直接复用 P35 Pointer Head 作为新算法。
17. 不直接复用 P18 Graph Bias。
18. 不直接复用 P20 普通对比学习。
19. 不将组成统计预测称为图关系预测。
20. 不将序列化字符串一致性等同于晶体图一致性。
21. 不将周期平移标签的原始整数直接用于跨基底比较。
22. 不编造周期图关系。
23. 不将 CPU Probe 冒充完整模型训练。
24. 不将关系预测准确率等同于生成收益。
25. 不为了获得 GO 而降低门槛。
26. 所有失败视图和歧义样本完整保留。
27. 所有历史数据和新增结果记录 SHA256。
28. 不强行把 PGRJP 定位为原创算法。

---

# 十六、最终研究目标

当前毕业论文第一核心算法候选仍然是：

**SLICES 动态端点引用与闭合预算约束解码。**

标准 K=2 MTP 保留为已经取得三 Seed 局部生成收益的训练方法。

本阶段希望找到第二个独立计算机算法贡献。

PGRJP 的研究目标：

**从单纯预测未来 Token，转向预测和学习未来周期图关系，并通过等价序列化一致性和因果约束保证辅助监督的可靠性。**

本阶段不追求复杂网络。

先证明：

- 关系标签可靠。
- 关系目标一致。
- 因果边界正确。
- 结构信息具有独立预测价值。
- 与已有方法有明确技术区别。

只有这些条件通过，才进入下一阶段 GPU Pilot。

如果失败，明确停止当前方案，不强行创造算法。

现在开始执行 P53，首先审计 SLICES 官方源码和 P20/P29 已认证等价序列化数据，然后完成周期图规范化、因果性和 CPU 信息量验证。