# P69：CADD 约束感知的结构多样性解码
# Constraint-Aware Diverse Decoding for MatterGPT-SLICES

## 一、研究目标

项目目录：

`@PROJECT_ROOT@`

毕业论文：

《基于深度学习的材料逆向生成》

当前研究状态：

第一核心算法候选：

**C2：动态端点引用与闭合预算约束解码。**

强模型基线：

- Frozen MatterGPT。
- Frozen MatterGPT + Temperature 1.08。
- K2 Parallel MTP。
- W3。

历史研究：

- P66 TLS：STOP。
- P67 NRLS：STOP。
- P68 Conditional Transformer VAE：STOP。
- P63 EML：STOP。
- P64 WiSE-FT：CONDITIONAL GO，但不具备独立算法贡献证据。

目前最值得研究的问题：

C2 能显著提高 SLICES 合法结构产出，但存在几何多样性下降。

P30 历史结果：

| 指标 | C0 | C2 |
|---|---:|---:|
| 合理结构 | 101/300 | 244/300 |
| 合理率 | 33.7% | 81.3% |
| 平均几何距离 | 0.4512 | 0.3508 |

C2 提高了结构合理率，但几何多样性下降约22.3%。

P68 也表明，单纯引入全局随机潜变量，并没有带来可确认的几何多样性收益。

本阶段研究：

**在完全保留 C2 合法集合和结构闭合规则的情况下，通过结构感知的候选选择和在线解码，增加同一目标条件下真正不同的晶体结构。**

暂定算法名称：

CADD：

Constraint-Aware Diverse Decoding。

本阶段不预先认定 CADD 有效。

必须证明：

1. 多样性提高不是字符串变化。
2. 多样性提高不是简单增加生成请求。
3. 多样性提高不是降低合理率换来的。
4. 多样性提高不是单纯改变 Temperature。
5. 新颖性在扩展参考库下仍然成立。
6. 实际端到端计算成本可以接受。
7. C2 的原始合法性约束没有被破坏。

本轮禁止：

- 重新训练 MatterGPT。
- 修改 Transformer。
- 修改 Tokenizer。
- 修改 C2。
- 修改 K2。
- 修改 StructureMatcher 阈值。
- 开展 DFT。
- 使用 P0 代理作为主要放行指标。

本轮只研究解码算法和结构选择策略。

---

# 二、历史结果审计

首先读取：

- P30：C2 动态端点与闭合预算。
- P39：EOS 双分支。
- P60：离散扩散。
- P61-C：结构约束联合去噪。
- P64：Temperature 1.08。
- P65：评价可靠性。
- P68：Conditional VAE。

重点文件：

`experiments/P30*`

`experiments/P39_eos_boundary_branching/`

`experiments/P61C_structure_constrained_joint_denoising/`

`experiments/P64_distribution_preserving_finetuning/`

`experiments/P65_evaluation_reliability_audit/`

`experiments/P68_conditional_transformer_vae/`

实际路径以文件系统为准。

## 2.1 P30 C2

复核：

- C2 合法 Token 集合。
- 动态端点引用。
- 闭合预算。
- 首 EOS。
- CIF 重构。
- 几何指纹。
- 原始生成 Token。

确认 C2 在不同目标条件下的合法性和多样性表现。

## 2.2 P39 EOS 双分支

P39 已证明局部停止/继续分支能够降低同前缀重复，但未胜过独立完整 C2 请求。

本轮不重新研究 EOS 双分支。

只将其作为历史局部多样性机制的参考。

## 2.3 P61-C 联合约束采样

A5 联合采样只在9/480条请求中触发联合因子。

不再重复该机制。

## 2.4 P64 Temperature 1.08

P65 已确认：

在固定模型下，Temperature 1.08 相对原始温度提高约2.53 pp的扩展库新颖唯一率。

因此：

**Frozen MatterGPT + C2 + Temperature 1.08 必须作为本轮最重要的推理强基线之一。**

不能只和原始 Temperature 比较。

## 2.5 P68 CVAE

P68：

- KL最终为0.01165 nat/sequence。
- Active Units为0/32。
- 同条件、同组成几何距离仅提高0.17%。

不重新启动CVAE。

将其作为当前全局潜变量路线的阴性参考。

输出：

`reports/P69_historical_mechanism_audit.md`

---

# 三、P69-A：成熟多样性算法复现

首先复现成熟算法，建立可靠基线。

## A1. Diverse Beam Search

论文：

Diverse Beam Search: Decoding Diverse Solutions from Neural Sequence Models。

AAAI 2018。

研究：

- Beam Group。
- Diversity Penalty。
- 分组搜索。
- 生成候选覆盖。

参考实现：

https://github.com/andreamad8/DiverseBeamSearch

注意：

Diverse Beam Search 本身不是原创算法。

本轮重点研究如何适配 C2 的动态合法集合。

不能允许 Beam Search 产生非法 Token。

## A2. Maximal Marginal Relevance

MMR：

Maximal Marginal Relevance。

核心目标：

同时考虑候选质量与候选之间的差异。

定义：

\[
MMR(x)=
\lambda_q R(x)
-
(1-\lambda_q)
\max_{y\in S}
Sim(x,y)
\]

其中：

- R(x)：模型生成质量。
- Sim(x,y)：结构相似性。
- S：已选择的结构集合。

参考经典信息检索算法：

Carbonell and Goldstein, 1998。

本轮将其改造为晶体结构选择基线。

## A3. Determinantal Point Process

DPP：

Determinantal Point Processes for Machine Learning。

参考：

Kulesza and Taskar, 2012。

https://arxiv.org/abs/1207.6083

建立：

\[
L_{ij}=q_i\,Sim(i,j)\,q_j
\]

其中：

- q_i：结构质量分数。
- Sim(i,j)：结构相似性核。

通过最大化：

\[
\det(L_S)
\]

选择具有较低相互冗余的候选集合。

注意：

DPP需要构造合理的正半定相似度核。

必须检查数值稳定性。

如果矩阵存在负特征值或数值病态，不能静默修复后继续宣称原始 DPP 正确运行。

## A4. Farthest Point Sampling

FPS：

从候选池中迭代选择距离当前集合最远的候选。

定义：

\[
x^*
=
\arg\max_{x\in C}
\min_{y\in S}D(x,y)
\]

第一轮可以从质量最高的候选开始。

之后逐步选择几何距离最远的结构。

FPS作为简单强基线。

## A5. 相似性与距离定义

优先使用实际 CIF 结构指纹。

必须区分：

- 字符串相似性。
- SLICES 序列事件相似性。
- 周期图相似性。
- 几何结构相似性。

正式最终多样性评价使用冻结的三维几何指标。

后处理阶段可以使用已重构 CIF 计算几何相似性。

不能将 Token Edit Distance 直接称为晶体结构距离。

输出：

`reports/P69_related_work.md`

`reports/P69_algorithm_reproduction.md`

`reports/P69_similarity_kernel.md`

---

# 四、P69-B：实验分成两个独立 Track

本轮必须区分：

**Track 1：候选池后处理选择。**

**Track 2：在线结构感知解码。**

二者的算法性质和计算成本不同。

不能将后处理选择收益直接归因于在线解码。

## Track 1：Candidate Pool Reranking

目标：

研究在相同候选池中，MMR、DPP、FPS是否能够选出更多真正不同的合理晶体。

### B1. 候选池生成

采用：

Frozen MatterGPT + C2 + Temperature 1.08。

建立500个最终输出槽位。

每个槽位生成4个候选。

总候选池：

2,000条请求。

同一个输出槽位内的4个候选必须使用相同目标条件。

保存全部原始候选。

所有候选进入统一 CIF 重构与质量评价。

### B2. 候选选择方法

对同一个冻结候选池执行：

| 编号 | 方法 |
|---|---|
| R0 | Random Selection |
| R1 | Highest Model Likelihood |
| R2 | MMR |
| R3 | DPP |
| R4 | Farthest Point Sampling |

每种方法最终选择500个结构。

同一个候选池可以复用。

但必须明确候选池生成成本是所有方法共同承担的成本。

不能把同一候选池的生成时间重复计算成每个方法独立的生成收益。

### B3. 质量限制

候选选择必须满足：

- 统一合理性标准。
- 统一 C2 回放。
- 统一 CIF 重构。
- 统一结构匹配。
- 统一目标条件分组。

如果某个槽位没有足够合理候选：

记录实际缺失。

不得偷偷从其他目标条件中补充。

每种选择方法都必须输出固定数量或明确报告不足数量。

### B4. 后处理主要结论

回答：

1. 候选池是否包含足够多的不同晶体？
2. 原始最高似然选择是否存在明显结构重复？
3. MMR能否提高多样性？
4. DPP是否优于MMR？
5. FPS是否足够简单且有效？
6. 结构多样性提高是否伴随代理质量下降？
7. 后处理成本是否可以接受？

这一 Track 主要用于建立成熟强基线。

后处理 MMR/DPP/FPS 本身不能直接作为原创算法。

---

## Track 2：Online CADD

目标：

研究生成过程中如何利用已经接受的结构，动态调整后续合法边事件的概率。

与普通后处理不同：

CADD 在当前生成过程中，根据历史已接受结构调整当前合法候选的评分。

### B5. 历史结构集合

为每个目标条件组维护：

\[
\mathcal H_g=
\{G_1,G_2,\ldots,G_n\}
\]

其中：

- g：预先冻结的目标条件组。
- G_i：之前已经生成并接受的完整晶体结构。

不能跨不同目标条件组直接惩罚结构相似性。

如果目标属性是连续值：

使用训练数据预先定义目标区间或目标窗口。

不能根据正式测试生成结果临时调整分组。

### B6. 在线部分结构

当前生成到第 t 个完整边事件时，得到部分周期图：

\[
G_t
\]

它只包含当前前缀中已经声明的节点和已经提交的边。

禁止读取：

- 未生成的边。
- 目标 CIF。
- 真实完整周期图。
- 未来结构事件。
- 测试样本的完整结构。

### B7. 部分结构指纹

建立周期图感知的部分结构表示：

\[
\Phi(G_t)
\]

必须保留：

- 元素节点属性。
- 节点映射。
- 有向边。
- 周期平移标签。
- 多重边。
- 自环。

同一周期图的节点重编号不应被错误识别为不同结构。

优先测试：

- Canonical Partial Graph Fingerprint。
- WL Graph Hash。
- 周期边多重集特征。
- 节点度数分布。
- 周期平移分布。

不能仅使用字符串前缀作为部分结构指纹。

### B8. 匹配生成进度

不同结构的生成长度可能不同。

因此比较当前部分图与历史结构时，必须对齐：

- 已声明节点数。
- 已提交边数。
- 当前生成阶段。

优先使用相同已提交边数的历史前缀快照。

如果无法精确匹配，则使用预先冻结的归一化进度分桶。

不能直接拿一个刚生成1条边的部分图，与另一个已经完成全部边的完整图计算普通相似度。

### B9. 部分图相似性

定义：

\[
Sim_t(G,H)
=
Sim(\Phi(G_t),\Phi(H_t))
\]

优先使用经过CPU验证的周期图感知相似性。

计算当前结构与历史同条件结构的最大相似度：

\[
D_{\mathrm{rep}}(G_t,\mathcal H_g)
=
\max_{H\in\mathcal H_g}
Sim_t(G,H)
\]

如果历史集合为空，则惩罚为0。

如果没有相同进度的历史快照，使用明确的回退规则。

不能随意将不匹配的部分图视为相似度0。

### B10. CADD 候选评分

在 C2 当前合法集合内，定义：

\[
Score(a)
=
\log p_\theta(a\mid s_{<t},c)
-
\lambda D_{\mathrm{rep}}(G_t\oplus a,\mathcal H_g)
\]

其中：

- a：当前合法候选边事件或完整事件候选。
- G_t：当前部分周期图。
- G_t⊕a：加入该事件后的新部分图。
- λ：多样性惩罚强度。

重要要求：

候选a必须属于原始C2合法集合。

即：

\[
a\in\mathcal A_t^{C2}
\]

CADD不得通过扩大或修改合法Token集合获取多样性。

### B11. Token级与事件级适配

优先在完整边事件层面计算多样性惩罚。

如果原始 MatterGPT 通过多个Token逐步生成一个边事件：

必须正确计算完整事件的原始联合对数概率。

不能把U、V和周期标签错误地当作独立事件。

如果事件级候选枚举会造成过大开销：

可以采用有界候选扩展。

但必须：

- 使用当前已计算Logits。
- 不读取未来Token。
- 不修改原始C2。
- 不引入隐式额外完整模型前向。
- 记录候选截断。
- 记录额外计算成本。

如果无法可靠实现事件级打分，停止在线CADD，不要用不正确的Token近似替代。

### B12. CADD 更新

一个结构完成后：

1. 执行C2回放。
2. 进行SLICES解析。
3. 重构CIF。
4. 执行合理性检查。
5. 通过冻结StructureMatcher去重。
6. 满足预注册接受条件后加入历史集合。
7. 保存该结构各阶段的部分图快照。

失败结构不能被错误加入已接受结构集合。

历史集合只包含当前已完成并通过预注册接受标准的结构。

### B13. λ选择

开发阶段使用少量候选：

\[
\lambda\in\{0,0.25,0.5,1.0\}
\]

具体取值必须根据候选评分的实际尺度调整。

优先将相似度归一化到[0,1]。

开发阶段选择一个λ。

正式测试前冻结。

不能使用正式生成测试选择λ。

不能无限扩大λ网格。

输出：

`reports/P69_online_cadd_algorithm.md`

`reports/P69_partial_graph_fingerprint.md`

`reports/P69_online_history_protocol.md`

---

# 五、P69-C：CPU机制准入

GPU正式生成前必须完成CPU审计。

本阶段首先使用历史数据，验证部分图相似度是否具有意义。

## C1. 部分图与最终结构的关系

使用P43、P66、P67已有结构。

对每个结构构建：

- 25%生成进度。
- 50%生成进度。
- 75%生成进度。
- 100%完整结构。

使用冻结周期图指纹和几何指纹。

检查：

部分周期图相似度能否预测最终三维几何相似性。

报告：

- Spearman。
- Pearson。
- 分组相关。
- 不同组成下相关性。
- 不同晶系下相关性。
- 不同结构规模下相关性。

如果部分图相似度无法预测最终几何相似性：

不能将它直接作为几何多样性奖励。

可以继续研究它是否能预测周期图多样性，但必须重新定位目标。

## C2. 历史前缀回放

使用真实历史生成前缀。

检查：

- 部分图是否无损提取。
- 进度对齐是否正确。
- 历史结构是否正确匹配。
- 后缀扰动是否不影响前缀指纹。
- 未来边是否没有进入当前指纹。
- 节点重编号是否不改变等价图相似度。

## C3. C2兼容性

必须验证：

- 原始C2合法Token集合完全不变。
- 合法边事件全部能够被正确评分。
- CADD不生成非法端点。
- CADD不丢失周期标签。
- CADD不改变闭合预算。
- CADD不改变EOS规则。

## C4. CPU停止门

出现以下任一情况，停止在线CADD GPU实验：

1. 部分图相似度无法稳定计算。
2. 结构重编号导致相似度错误。
3. 进度不匹配导致严重偏差。
4. 部分图相似度与最终结构多样性无可靠联系。
5. CADD需要读取未来图信息。
6. CADD无法保持原始C2合法集合。
7. 事件候选评分无法正确计算原始联合概率。

后处理MMR/DPP/FPS可以作为独立基线继续评价。

输出：

`reports/P69_cpu_mechanism_audit.md`

`reports/P69_partial_graph_predictiveness.md`

`reports/P69_C2_compatibility.md`

`reports/P69_cpu_gate_decision.md`

---

# 六、P69-D：GPU正式生成实验

只有CPU机制门通过，才启动GPU在线CADD。

## D1. 模型

主要模型：

Frozen MatterGPT。

主要解码：

C2。

强推理基线：

Frozen MatterGPT + Temperature 1.08 + C2。

外部训练参考：

K2 + C2。

不重新训练任何模型。

## D2. 实验臂

| 编号 | 方法 | 类型 |
|---|---|---|
| A0 | Frozen C2，原始Temperature | 基础基线 |
| A1 | Frozen C2，T=1.08 | 最强推理基线 |
| A2 | C2 + Diverse Beam Search | 搜索基线 |
| A3 | C2 + MMR | 选择基线 |
| A4 | C2 + DPP | 选择基线 |
| A5 | C2 + FPS | 选择基线 |
| A6 | Online CADD | 新算法候选 |

Track1的A2—A5优先使用共同候选池，不单独重复生成候选。

Track2的A6采用在线历史结构更新。

如果Diverse Beam Search需要额外Beam扩展，记录实际模型前向和计算预算。

## D3. 外部K2

优先使用历史K2 Checkpoint。

如果可用：

在相同请求清单上执行K2+C2评价。

不重新训练K2。

明确标记为外部模型参考。

## D4. 开发阶段

使用独立开发请求。

选择：

- λ。
- MMR权重。
- DPP核参数。
- Beam Group数量。
- 候选池大小。

这些参数只在开发数据上确定。

正式请求揭盲前冻结。

## D5. 正式请求

建议每种主要方法输出500个最终结构。

所有方法使用相同的：

- Target Condition。
- Request Group。
- Sampling Seed。
- Temperature基线。
- Top-k。
- Top-p。
- 最大序列长度。
- C2。
- CIF重构。
- StructureMatcher。

对于Track1：

使用共同2000候选池，每种选择策略最终选择500个结构。

对于Track2：

每个方法执行500次正式生成请求。

如果预算不足，在揭盲前统一降低请求规模。

所有失败请求保留在分母。

---

# 七、P69-E：多样性与新颖性评价

这是本轮最重要的最终评价。

## E1. 第一主要指标

C2合理唯一结构率：

\[
Y_{\mathrm{unique}}
=
\frac{
N_{\mathrm{reasonable,unique}}
}{
N_{\mathrm{requests}}
}
\]

## E2. 第二主要指标

严格训练暴露参考库外合理唯一结构率：

\[
Y_{\mathrm{novel}}
=
\frac{
N_{\mathrm{reasonable,unique,novel}}
}{
N_{\mathrm{requests}}
}
\]

严格新颖性参考库采用P65审计的已知训练暴露结构。

同时报告：

- 1,903个旧参考库口径。
- 23,583个扩展已审计结构口径。
- 严格可确认训练暴露口径。

不能把所有扩展结构自动视为训练数据。

## E3. 第三主要指标

几何多样性。

沿用P30/P66冻结指标：

- 平均两两几何距离。
- 平均最近邻几何距离。
- 独立角度指纹。
- 结构簇数量。
- 周期图多样性。
- 相同组成下几何多样性。

必须等样本数量比较。

重点分析：

同一个目标条件下，不同结构是否真的在三维几何上不同。

不能仅依赖SLICES字符串或Token Edit Distance。

## E4. 同组成评价

这是重要要求。

如果不同方法只是生成不同组成比例，那么整体几何距离可能提高，但不一定代表结构多样性提高。

必须建立相同组成子集：

- 化学式相同。
- 原子数量一致。
- 组成匹配。
- 目标条件相同。

在这些共同覆盖结构上重新计算几何距离。

如果共同组成覆盖不足：

明确报告。

不能通过放宽匹配条件制造更多样本。

## E5. 合理率护栏

报告：

- Parser Success。
- C2 Replay Success。
- CIF Reconstruction Success。
- Reasonable Rate。
- Reasonable Unique Rate。

所有失败保留在分母。

## E6. 结构新颖性

区分：

- 不同字符串。
- 不同边排序。
- 不同节点编号。
- 周期图不同。
- 三维几何不同。
- 训练集外不同晶体。

只有通过冻结结构匹配协议的真实不同结构才能计入新颖唯一产出。

## E7. 属性评价

P0只能作为探索性指标。

报告：

- 代理形成能MAE。
- 代理覆盖率。
- 目标窗口命中率。
- 组成分层命中。
- 不同目标条件下生成分布。

不将代理结果称为真实DFT。

不将代理命中作为本轮唯一放行依据。

## E8. 计算成本

必须记录：

- 原始候选生成Token数。
- 模型Forward次数。
- GPU Active Time。
- 候选池规模。
- CIF重构CPU时间。
- StructureMatcher时间。
- 多样性选择时间。
- 合理唯一结构/分钟。
- 训练集外合理唯一结构/GPU Hour。

MMR/DPP/FPS候选池生成成本必须纳入。

不能只计算最终重排序的几毫秒时间。

---

# 八、P69-F：公平计算预算

本轮必须分别建立两种公平比较。

## F1. 固定生成请求预算

比较每个方法500条最终生成请求下：

- 合理唯一结构。
- 新颖唯一结构。
- 几何多样性。

在线CADD不得通过生成更多完整候选获取收益。

## F2. 固定候选预算

对于后处理方法：

共同生成2000条候选。

每种方法选择500条。

比较：

- Random Selection。
- Highest Likelihood。
- MMR。
- DPP。
- FPS。

所有方法共用相同候选池。

同时报告候选池中原本就存在多少不同晶体。

如果候选池本身没有足够多的不同晶体，后处理算法不能创造新的结构。

## F3. 端到端预算

统一计算：

\[
Cost=
Cost_{\mathrm{Generation}}
+
Cost_{\mathrm{Reconstruction}}
+
Cost_{\mathrm{Matching}}
+
Cost_{\mathrm{Selection}}
\]

最终报告：

每分钟合理唯一结构。

每分钟训练集外合理唯一结构。

不能只比较模型Token生成速度。

---

# 九、P69-G：预注册GO/STOP标准

正式测试前冻结：

`reports/P69_preregistered_analysis.md`

保存SHA256。

## G1. 主要比较

Online CADD vs Frozen MatterGPT + C2 + T1.08。

同时保留：

- 原始C2。
- MMR。
- DPP。
- FPS。

不能只选择最弱对照。

## G2. 实际收益门槛

建议：

1. 同条件几何多样性提高至少5%。
2. 严格库外合理唯一结构率不下降超过2 pp。
3. 合理率不下降超过2 pp。
4. C2合法性保持。
5. 计算成本可接受。
6. 同组成多样性具有正向改善。

如果CADD相对T1.08只有几何多样性改善，但新颖唯一产出明显下降：

不能直接GO。

## G3. 机制门

必须证明：

- 部分图指纹具有可靠意义。
- 在线惩罚确实影响候选结构选择。
- 不是简单提高Temperature。
- 不是增加候选数量。
- 不是依赖未来完整图。
- 不是改变C2合法集合。
- 不是只增加不同SLICES字符串。

## G4. 统计

采用Request Group配对统计。

集合级去重和几何多样性必须在每次Bootstrap中重新计算。

候选池共享的后处理比较必须保留共同候选池结构。

不能把同一个候选池中选择的不同500结构当作完全独立的生成样本。

在线CADD结果属于固定模型下的请求级不确定性。

不将请求级区间解释为跨训练Seed稳定性。

## G5. GO

必须同时满足：

- 相比T1.08强基线存在明确多样性收益。
- 新颖唯一结构产出非劣效。
- 合理率非劣效。
- 同组成几何多样性改善。
- C2合法性通过。
- 在线算法机制正确。
- 端到端成本可接受。

GO只允许进入下一阶段独立确认。

不直接宣称第二创新点成立。

## G6. CONDITIONAL GO

如果：

- 多样性改善。
- 新颖性点估计非劣。
- 但统计区间不足。

允许一次针对明确原因的独立复核。

## G7. STOP

以下情况停止当前CADD：

- MMR/DPP/FPS已经达到相同效果。
- 在线CADD不优于T1.08。
- 多样性提高只是字符串变化。
- 多样性提高但合理率明显下降。
- 新颖唯一结构明显减少。
- 部分图相似性不能预测最终结构相似性。
- 额外计算成本抵消收益。
- C2合法性受到影响。

不能为了获得GO无限增加λ或候选池大小。

---

# 十、P69-H：资源配置

服务器：

`compute-1`

允许使用物理GPU：

**GPU 0、GPU 1、GPU 2、GPU 3。**

允许与其他任务共享。

不得：

- 独占GPU。
- kill其他PID。
- 终止其他任务。
- 修改其他任务配置。
- 占用未授权GPU。

## H1. 启动检查

```bash
nvidia-smi
nvidia-smi -L
nvidia-smi pmon -c 1
lscpu
free -h
df -h
```

核实：

- 物理GPU编号。
- CUDA_VISIBLE_DEVICES映射。
- 当前GPU进程。
- 可用显存。
- GPU负载。
- CPU负载。
- 内存与磁盘。

## H2. 调度

资源允许时：

GPU0：

- 共同候选池生成。

GPU1：

- Online CADD。

GPU2：

- 冻结Temperature对照或K2参考生成。

GPU3：

- 后续候选队列。

实际按照共享负载动态调整。

允许顺序执行。

不得抢占其他进程。

尽可能保持指定GPU有有效任务运行。

## H3. GPU预算

建议总预算上限：

**2 GPU·h。**

只允许推理和生成。

包括：

- 开发候选生成。
- 正式候选池。
- Online CADD。
- 强基线补测。
- 必要Logits诊断。

不允许训练模型。

先Benchmark，再冻结实际请求规模。

如果预算不足：

优先保证：

1. Frozen C2原始温度。
2. Frozen C2 T1.08。
3. Online CADD。
4. MMR/FPS候选池比较。
5. DPP。
6. K2外部参考。

如果无法完成有意义的正式请求，标记INCONCLUSIVE。

不得通过降低某个方法的请求数量制造优势。

## H4. CPU

CIF重构和StructureMatcher使用统一Worker。

每个候选独立执行。

必须设置：

- 单结构超时。
- Worker回收。
- 断点续传。
- 失败日志。
- 进度保存。

超时进入失败分母。

不能让一个重构任务阻塞整个队列。

---

# 十一、P69-I：执行顺序

第一阶段：

复核P30、P39、P61-C、P64、P65、P68。

第二阶段：

复现Diverse Beam Search、MMR、DPP、FPS。

第三阶段：

建立统一周期图和几何相似性接口。

第四阶段：

构建历史结构部分图快照。

第五阶段：

CPU验证部分图相似度与最终结构相似性的关系。

第六阶段：

完成C2合法性和未来信息隔离测试。

第七阶段：

完成候选池生成与后处理算法比较。

第八阶段：

冻结Online CADD的λ和进度对齐规则。

第九阶段：

在compute-1指定GPU上完成Online CADD开发测试。

第十阶段：

冻结正式请求、预算和统计规则。

第十一阶段：

完成正式C0/C2生成。

第十二阶段：

完成CIF重构和结构匹配。

第十三阶段：

完成几何多样性、新颖性和合理率评价。

第十四阶段：

完成固定请求与固定候选预算比较。

第十五阶段：

完成端到端效率分析。

第十六阶段：

给出GO/CONDITIONAL GO/STOP。

不要只输出研究计划。

CPU门通过后必须实际完成GPU推理和生成。

---

# 十二、交付目录

新建：

`experiments/P69_constraint_aware_diverse_decoding/`

P14—P68全部历史文件只读。

目录建议：

```text
P69_constraint_aware_diverse_decoding/
├── README.md
├── literature/
├── source_audit/
├── manifests/
├── candidate_pool/
├── partial_graph/
├── configs/
├── generation/
├── reconstruction/
├── reranking/
├── metrics/
├── figures/
├── logs/
├── reports/
└── SHA256SUMS
```

必须生成：

1. `reports/P69_historical_mechanism_audit.md`
2. `reports/P69_related_work.md`
3. `reports/P69_algorithm_reproduction.md`
4. `reports/P69_similarity_kernel.md`
5. `reports/P69_partial_graph_fingerprint.md`
6. `reports/P69_partial_graph_predictiveness.md`
7. `reports/P69_online_cadd_algorithm.md`
8. `reports/P69_online_history_protocol.md`
9. `reports/P69_cpu_mechanism_audit.md`
10. `reports/P69_C2_compatibility.md`
11. `reports/P69_cpu_gate_decision.md`
12. `reports/P69_candidate_pool_protocol.md`
13. `reports/P69_reranking_results.md`
14. `reports/P69_generation_protocol.md`
15. `reports/P69_generation_results.md`
16. `reports/P69_novelty_analysis.md`
17. `reports/P69_diversity_analysis.md`
18. `reports/P69_same_composition_analysis.md`
19. `reports/P69_property_control.md`
20. `reports/P69_compute_efficiency.md`
21. `reports/P69_preregistered_analysis.md`
22. `reports/P69_novelty_boundary.md`
23. `reports/P69_final_decision.md`
24. `reports/P69_experiment_summary.csv`

保存：

- Frozen Checkpoint SHA256。
- K2 Checkpoint SHA256。
- 生成请求Manifest。
- 目标条件分组。
- 原始生成Token。
- C2合法集合。
- 部分图快照。
- 部分图指纹。
- 历史结构集合。
- MMR分数。
- DPP核矩阵。
- FPS选择记录。
- 候选池Manifest。
- 最终选中结构。
- CIF。
- StructureMatcher。
- 新颖性结果。
- 几何指纹。
- GPU/CPU时间。
- 失败和超时。
- 统计脚本。
- 输入输出SHA256。

---

# 十三、最终必须提供的结果表

## 表一：候选池质量

| 指标 | 结果 |
|---|---:|
| 原始候选总数 | |
| Parser成功 | |
| C2通过 | |
| CIF重构成功 | |
| 合理结构 | |
| 合理唯一结构 | |
| 训练集外合理唯一 | |
| 几何独立结构簇 | |

## 表二：候选后处理选择

| 方法 | 选择数量 | 合理率 | 合理唯一率 | 库外唯一率 | 几何距离 | 选择耗时 |
|---|---:|---:|---:|---:|---:|---:|
| Random | | | | | | |
| Highest Likelihood | | | | | | |
| MMR | | | | | | |
| DPP | | | | | | |
| FPS | | | | | | |

## 表三：在线解码

| 方法 | C2合理率 | C2合理唯一率 | 库外唯一率 | 几何距离 | 同组成距离 | 吞吐 |
|---|---:|---:|---:|---:|---:|---:|
| Frozen C2 | | | | | | |
| Frozen T1.08 C2 | | | | | | |
| Diverse Beam | | | | | | |
| Online CADD | | | | | | |
| K2 C2 | | | | | | |

## 表四：CADD机制

| 指标 | 结果 |
|---|---:|
| 平均历史最大相似度 | |
| CADD平均惩罚 | |
| 实际触发次数 | |
| 触发率 | |
| 事件候选数量 | |
| 额外Logits计算 | |
| 部分图相似度与最终几何距离相关性 | |
| 不同λ下的合理率 | |
| 不同λ下的几何多样性 | |

---

# 十四、最终必须回答的问题

1. C2几何多样性下降是否在相同组成条件下仍然成立？
2. 冻结模型T1.08是否仍是最强推理基线？
3. 候选池本身是否有足够的不同晶体？
4. MMR能否提高真实几何多样性？
5. DPP是否优于MMR？
6. FPS是否已经足够有效？
7. 后处理收益是否值得额外候选生成成本？
8. 部分周期图相似度是否能预测最终三维几何相似性？
9. 不同进度下部分图是否可以可靠比较？
10. CADD是否严格保持C2合法集合？
11. 在线历史结构是否只包含已经完成的结构？
12. 是否存在未来信息泄漏？
13. CADD是否优于Temperature 1.08？
14. CADD是否优于MMR/DPP/FPS？
15. CADD是否提高合理唯一结构产出？
16. 是否提高训练集外合理唯一结构产出？
17. 是否提高同组成几何多样性？
18. 是否降低合理率？
19. 是否改变元素组成分布？
20. 是否只是产生不同字符串？
21. 是否改善真实三维几何结构差异？
22. 额外计算成本是多少？
23. 是否存在与成熟多样性选择算法不同的机制？
24. 是否具备进入下一阶段独立确认的条件？
25. 是否有资格成为硕士论文第二核心算法候选？

---

# 十五、严格执行纪律

1. P14—P68全部历史文件只读。
2. 不修改MatterGPT权重。
3. 不重新训练模型。
4. 不修改Tokenizer。
5. 不修改C0。
6. 不修改C2。
7. 不修改K2。
8. 不修改StructureMatcher阈值。
9. 不新增材料数据库。
10. 不开展DFT。
11. 不读取目标完整图。
12. 不使用未来边构造当前部分图。
13. 不跨不同目标条件随意惩罚结构。
14. 不将字符串差异当作几何多样性。
15. 不将图拓扑差异直接等同于三维几何差异。
16. 不将MMR/DPP/FPS直接宣称为原创。
17. 不忽略候选池生成成本。
18. 不将后处理选择收益冒充在线解码收益。
19. 不扩大C2合法集合。
20. 不删除生成失败请求。
21. 不隐藏CPU重构超时。
22. 不将请求级统计当作训练Seed统计。
23. 不使用P0代理命中作为唯一放行依据。
24. 不超过GPU预算。
25. 不独占compute-1指定GPU。
26. 不终止其他进程。
27. 不修改其他任务配置。
28. 不为了获得GO而修改预注册门槛。
29. 所有成功、失败和阴性结果完整归档。
30. 所有交付文件完成SHA256核验。

---

# 十六、最终研究定位

第一核心算法候选：

**C2：动态端点引用与闭合预算约束解码。**

第二核心算法候选：

**CADD：约束感知的结构多样性解码。**

CADD目前尚未成立。

其潜在研究贡献不是简单应用MMR或DPP，而是：

在周期图结构事件、C2动态合法集合和自回归生成过程中，引入能够利用已生成结构历史的在线多样性控制机制。

必须证明它优于：

- Temperature 1.08。
- Diverse Beam Search。
- MMR。
- DPP。
- FPS。

并且能够在相同计算预算下，提高真正不同的合理晶体结构产出。

现在开始执行P69。

使用compute-1物理GPU 0、1、2、3，共享模式。

先进行历史结构部分图指纹和相似度预测能力的CPU验证。

如果部分图相似度不能可靠反映最终结构差异，停止在线CADD，保留成熟后处理算法的实验结果。

如果CPU机制门通过，完成共同候选池、MMR/DPP/FPS和Online CADD的GPU推理与端到端评价。

不进行任何训练。

最终以真实三维结构多样性、新颖唯一产出、C2合理率和实际计算成本决定是否继续。

不要只输出研究计划。

不要为了得到GO不断增加候选数量或惩罚系数。

真正目标是在不牺牲C2合法性的前提下，找到一种比现有温度调整和成熟多样性选择算法更有效的结构生成方法。