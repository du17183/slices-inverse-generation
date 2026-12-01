# P70：C2 结构多样性损失的根因分析
# Structural Diversity Degradation Audit for MatterGPT-SLICES

## 一、研究目标

项目目录：

`@PROJECT_ROOT@`

毕业论文：

《基于深度学习的材料逆向生成》

当前研究定位：

第一核心算法候选：

**C2：动态端点引用与闭合预算约束解码。**

强训练基线：

- Frozen MatterGPT。
- K2 Parallel MTP。
- W3。
- Standard MLE。

强推理基线：

- Frozen MatterGPT + C2。
- Frozen MatterGPT + Temperature 1.08 + C2。

后处理参考：

- MMR。
- DPP。
- FPS。

历史研究状态：

- P66 TLS：STOP。
- P67 NRLS：STOP。
- P68 Conditional Transformer VAE：STOP。
- P69 Online CADD：STOP。
- P63 EML：STOP。
- P64 WiSE-FT：未形成独立算法贡献。

本轮不再尝试新的生成算法。

不训练模型。

不生成新结构。

不运行 GPU。

不开展 DFT。

本轮只分析历史生成结构、结构指纹、周期图、化学组成和统计结果。

### 核心研究问题

P30 曾观察到：

| 指标 | C0 | C2 |
|---|---:|---:|
| 合理结构 | 101/300 | 244/300 |
| 合理率 | 33.7% | 81.3% |
| 几何距离 | 0.4512 | 0.3508 |

C2 大幅提高了合理结构产出，但几何多样性下降约22.3%。

然而，当前尚不能确定这个下降究竟来自：

1. C2 对合法结构空间的限制。
2. C2 改变了生成的元素组成分布。
3. C2 使同一组成下的结构模式更加集中。
4. C2 更偏向某些常见周期图拓扑。
5. C0 和 C2 的有效样本数量不同。
6. 不同目标条件的分布不同。
7. 几何距离指标受到重复结构、样本规模或 StructureMatcher 的影响。

本轮必须将上述原因分开验证。

最终目标：

**明确 C2 的多样性损失究竟发生在组成层、周期拓扑层还是三维几何层，并据此确定第二个计算机算法创新点应该研究什么。**

---

# 二、历史数据审计

首先只读检查以下实验目录。

### 2.1 P30：C2 动态端点与闭合预算

重点读取：

- C0 原始生成结果。
- C2 生成结果。
- 101/300 与 244/300 的原始统计。
- 几何指纹。
- StructureMatcher。
- CIF。
- 原始请求。
- Sampling Seed。
- 目标属性条件。
- C2 Replay。
- 合理性判断。
- 统计脚本。

实际路径以文件系统为准。

这是本轮最重要的 C0/C2 对照。

必须核实两臂是否共享：

- 相同模型 Checkpoint。
- 相同目标条件。
- 相同 Request Group。
- 相同 Sampling Seed。
- 相同 Temperature。
- 相同 Top-k/Top-p。
- 相同最大生成长度。
- 相同 CIF 重构器。
- 相同 StructureMatcher。

如果不能确认这些条件一致，必须降低因果结论等级。

不能仅根据两个最终比例，就直接断言差异完全由 C2 导致。

### 2.2 P66：TLS 三 Seed

读取：

`experiments/P66_tls_multiseed_replication/`

重点：

- 三 Seed 原始生成结构。
- BFS/TLS 的周期图。
- CIF。
- 几何指纹。
- 新颖性结果。
- C0/C2 对照。
- StructureMatcher。
- 结构等价证书。

P66 用于辅助研究：

周期图局部性与几何多样性之间的关系。

不能把 TLS 与 BFS 的差异当作 C0/C2 的直接因果对照。

### 2.3 P69：多样性选择

读取：

`experiments/P69_constraint_aware_diverse_decoding/`

重点：

- 2,000 条共同候选。
- 1,727 个合理唯一晶体。
- Random Selection。
- Highest Likelihood。
- MMR。
- DPP。
- FPS。
- 最终500个结构。
- 几何指纹。
- 严格库外唯一结构。
- 扩展库外唯一结构。
- 相同组成覆盖。
- 计算成本。

历史结果：

| 方法 | 严格库外唯一/500 | 扩展库外唯一/500 | 几何距离 |
|---|---:|---:|---:|
| Frozen T1.08 单请求 | 433 | 424 | 0.3661 |
| Random | 495 | 490 | 0.3723 |
| Highest Likelihood | 480 | 472 | 0.4136 |
| MMR | 493 | 476 | 0.4389 |
| DPP | 496 | 484 | 0.4448 |
| FPS | 498 | 482 | 0.4333 |

P69 证明了：

- 候选池中存在大量不同晶体。
- 后处理选择能够改变几何多样性。
- MMR 相对最高似然有明确几何多样性改善。
- DPP 的点估计更高，但尚未证明优于 MMR。
- 严格同组成样本覆盖不足。
- 四倍候选成本使后处理吞吐明显下降。

本轮必须将 P69 作为独立候选选择实验分析。

不能将 P69 的500个筛选结果与 P30 的 C0/C2 生成结果混合成一个统计样本。

### 2.4 P65：新颖性参考库

读取：

`experiments/P65_evaluation_reliability_audit/`

重点：

- `reports/P65_reference_library_audit.md`
- `reports/P65_training_exposure_coverage.md`
- `reports/P65_novelty_recalculation.md`

必须区分：

1. 明确训练暴露结构。
2. 其他已核实数据谱系结构。
3. 1,903个旧参考结构。
4. 23,583个扩展已审计结构。
5. 无法确认是否被 MatterGPT 预训练使用的结构。

不能把23,583个结构全部称为训练集。

### 2.5 P68：CVAE 阴性结果

读取：

- P68 同条件生成结果。
- 同组成几何距离。
- 潜变量分析。
- CIF。
- StructureMatcher。
- 生成失败记录。

用于辅助判断：

全局潜变量改变生成结果，为什么没有带来可确认的同组成几何多样性收益。

不重新分析模型训练 Loss。

不重新训练。

输出：

`reports/P70_historical_data_audit.md`

`reports/P70_protocol_compatibility.md`

`reports/P70_evidence_boundary.md`

---

# 三、P70-A：样本数量与统计偏差分析

这是第一项必须完成的实验。

P30 的 C0 与 C2 合理结构数量分别为101和244。

如果直接对两个不同大小的结构集合计算平均两两几何距离，可能受到样本规模、重复结构和抽样波动影响。

必须先解决这个问题。

## A1. 样本定义

每个实验臂分别建立以下集合：

- All Generated。
- Syntax Valid。
- C2 Passed。
- CIF Reconstructed。
- Reasonable。
- Reasonable Unique。
- Training-excluded Reasonable Unique。

几何多样性的主要统计集合：

**Reasonable Unique Structures。**

同时对全部合理结构计算一份辅助结果。

必须保留每层过滤后的原始分母。

## A2. 等样本量重采样

对于 C0 和 C2，采用相同样本量比较。

定义：

\[
N_{\mathrm{common}}
=
\min(N_{\mathrm{C0}},N_{\mathrm{C2}})
\]

如果 P30 的合理唯一结构数量分别为101和244，则每次从 C2 中无放回抽取101个结构，与 C0 的101个结构进行比较。

如果原始请求能够配对，则优先保留 Request Group 的配对关系。

执行至少2,000次确定性重复重采样；如 CPU 预算不足，至少1,000次并说明。

每次重新计算：

- 平均两两几何距离。
- 平均最近邻距离。
- 几何距离中位数。
- P10/P90。
- 独立角度指纹数量。
- 周期图多样性。
- 新颖唯一结构数量。

## A3. 样本数量敏感性

测试：

- 25个结构。
- 50个结构。
- 75个结构。
- 100个结构。
- 150个结构。
- 200个结构。

只使用两臂均可提供的样本范围。

绘制：

样本量—几何多样性曲线。

观察：

1. C0 与 C2 的差异是否随着样本量增加而变化？
2. 原始22.3%的下降是否在等样本量下仍然成立？
3. 差异是否主要来自 C2 产生了更多结构？
4. 是否存在某些小样本区间内结果不稳定？

## A4. 统计方法

优先使用 Request Group 配对 Bootstrap。

每次重抽样：

1. 抽取 Request Group。
2. 重新构建对应结构集合。
3. 重新执行结构去重。
4. 进行等样本量采样。
5. 计算几何多样性。

至少报告95%区间。

不能将所有结构对当作独立样本进行普通 Bootstrap。

结构两两距离存在共享结构的依赖关系。

如果 C0/C2 请求无法配对：

改为非配对的请求组重抽样，并明确降低结论等级。

输出：

`reports/P70_equal_sample_analysis.md`

`reports/P70_sample_size_sensitivity.md`

`reports/P70_geometry_statistical_analysis.md`

---

# 四、P70-B：组成分布与几何多样性分解

这是本轮最重要的分析之一。

要判断 C2 的多样性损失是否主要来自元素组成分布变化。

例如：

C0 可能生成了大量不同化学式，而 C2 可能集中于少数常见化学式。

这种情况下，整体几何距离下降不一定意味着相同组成下的晶体结构多样性下降。

## B1. 组成标准化

对每个 CIF 提取：

- 元素种类。
- 原子数量。
- 化学式。
- 约分化学计量比。
- 原子比例。
- 总原子数。
- 结构晶胞大小。

主要组成分组使用约分后的化学式。

例如：

Si2O4 和 SiO2 应归为相同的约分组成。

但不同总原子数仍需单独保留，因为超胞规模可能影响几何距离和匹配结果。

## B2. 组成分布比较

分别对 C0 和 C2 计算：

- Unique Composition Count。
- Composition Entropy。
- Effective Number of Compositions。
- Top-10 Composition Share。
- Top-20 Composition Share。
- Composition Herfindahl Index。
- Rare Composition Coverage。
- 组成重复率。

有效组成数量：

\[
N_{\mathrm{eff}}
=
\exp\left(
-\sum_i p_i\log p_i
\right)
\]

其中 \(p_i\) 是第 i 种组成在结构集合中的比例。

## B3. 组成匹配

建立严格相同组成的 C0/C2 对照。

优先使用：

1. 完全相同约分化学式。
2. 相同目标条件组。
3. 相同总原子数或可比晶胞规模。

对每种组成统计：

- C0 合理唯一结构数。
- C2 合理唯一结构数。
- C0 几何距离。
- C2 几何距离。
- 周期图数量。
- 同组成训练集外唯一结构数。

主要分析仅使用两臂均有足够结构的组成组。

如果每组只有一个结构：

不能计算组内几何多样性。

## B4. 同组成多样性

对每种组成 G，计算：

\[
D_{\mathrm{within}}(G)
=
\frac{2}{n_G(n_G-1)}
\sum_{i<j}D(S_i,S_j)
\]

分别计算 C0 和 C2。

然后对共同覆盖的组成进行加权汇总。

至少提供两种口径：

- 每个组成等权。
- 按共同组成结构数量加权。

必须报告：

- 共同组成数量。
- 共同组成覆盖的请求数。
- 每个组成的结构数量。
- 组内距离分布。
- 置信区间。

如果严格同组成覆盖不足：

明确标记 INCONCLUSIVE。

不能用整体组成变化代替同组成结构多样性。

## B5. 整体距离分解

将结构对分为：

- 相同组成结构对。
- 不同组成结构对。

计算：

\[
D_{\mathrm{all}}
=
P_{\mathrm{same}}D_{\mathrm{same}}
+
P_{\mathrm{different}}D_{\mathrm{different}}
\]

其中：

- \(D_{\mathrm{same}}\)：相同组成结构对的平均距离。
- \(D_{\mathrm{different}}\)：不同组成结构对的平均距离。

分别计算 C0 和 C2。

分析：

整体几何距离下降究竟来自：

1. 同组成结构之间更相似。
2. 不同组成结构之间的比例减少。
3. 两者同时发生。

## B6. 组成分层敏感性

对结构数量足够的组成：

分别报告 C0/C2 的组内差值。

不能只给出一个总体均值。

使用组成组作为统计分层单位，防止高频组成主导结果。

输出：

`reports/P70_composition_distribution.md`

`reports/P70_same_composition_diversity.md`

`reports/P70_composition_matched_comparison.md`

`reports/P70_composition_decomposition.md`

---

# 五、P70-C：周期图拓扑与三维几何分解

这是第三项核心研究。

需要区分：

**晶体拓扑多样性**与**相同拓扑下的三维几何多样性**。

一个周期图可以对应不同的晶格参数、原子坐标和几何构型。

反过来，不同字符串也可能表示同一个周期图。

## C1. 周期图规范化

复用 P53/P54/P66/P67 已验证的周期图规范化和等价映射。

必须保留：

- 元素节点标签。
- 有向边。
- 周期平移标签。
- 多重边。
- 自环。
- 节点映射。
- 晶胞基底变换。
- 对称等价关系。

不得使用简单字符串哈希代替周期图等价判断。

## C2. 周期图唯一性

对 C0/C2 分别统计：

- Periodic Graph Unique Count。
- Periodic Graph Entropy。
- Periodic Graph Effective Number。
- Graph Family Concentration。
- Top-10 Graph Family Share。
- Top-20 Graph Family Share。

如果已有周期图规范化算法存在多解：

保留全部合法映射或明确报告歧义。

不能随意选择某个映射制造图唯一性。

## C3. 拓扑与几何配对

对结构进行分类：

A类：

相同组成、相同周期图、不同三维几何。

B类：

相同组成、不同周期图。

C类：

不同组成。

分别统计：

- 结构数量。
- 几何距离。
- 周期图距离。
- 训练集匹配率。
- C0/C2 分布。

其中 A 类最重要。

它直接反映：

**相同拓扑下，模型是否探索了不同的几何构型。**

## C4. 几何多样性分解

分别报告：

1. 周期图不同导致的距离变化。
2. 相同周期图下的几何距离变化。
3. 相同组成、不同周期图的结构差异。
4. 相同组成、相同周期图、不同几何构型的结构差异。

如果现有几何距离不能进行严格可加分解：

采用分层对照，不强行构造线性贡献比例。

## C5. 关键判断

最终必须明确：

C2 的多样性损失主要发生在：

- 组成层？
- 周期图拓扑层？
- 同拓扑几何层？
- 多层同时发生？
- 现有数据无法区分？

输出：

`reports/P70_periodic_graph_diversity.md`

`reports/P70_topology_geometry_decomposition.md`

`reports/P70_same_graph_geometry_variation.md`

`reports/P70_graph_novelty_analysis.md`

---

# 六、P70-D：结构分布集中与模式覆盖

本轮还需要判断：

C2 是否把生成概率集中在少数常见结构模式上。

不能只观察平均几何距离。

## D1. 结构簇

优先复用 P30/P66/P69 已经使用的结构指纹和聚类协议。

如果存在冻结聚类阈值：

必须沿用。

如果没有冻结阈值：

先在不查看 C0/C2 差值的情况下，依据合并结构集合或参考库确定一个统一阈值。

然后进行阈值敏感性分析。

不能针对 C0 和 C2 分别选择最有利的聚类阈值。

分别建立：

- Geometry Clusters。
- Periodic Graph Clusters。
- Composition Groups。

不能将三种簇混为一个概念。

## D2. 聚类指标

分别计算：

- Cluster Count。
- Largest Cluster Share。
- Cluster Occupancy。
- Cluster Entropy。
- Effective Cluster Number。
- Singleton Cluster Share。
- Rare Cluster Coverage。
- Gini Coefficient。
- Herfindahl Index。

有效结构簇数量：

\[
N_{\mathrm{eff,cluster}}
=
\exp\left(
-\sum_jp_j\log p_j
\right)
\]

其中 \(p_j\) 为第 j 个结构簇的占比。

## D3. 结构模式覆盖

使用相同样本量比较：

- C0 覆盖的结构簇。
- C2 覆盖的结构簇。
- C0/C2 共有结构簇。
- C0 独有结构簇。
- C2 独有结构簇。

特别检查：

C2 是否只是提高了某些高频结构簇的生成概率。

## D4. 最近邻距离

分别计算：

- 平均最近邻距离。
- 中位最近邻距离。
- 最近邻距离分位数。
- 近重复结构比例。
- 不同结构簇之间的最近邻。

如果平均两两距离下降，但最近邻距离没有明显变化：

说明问题可能是整体分布变化，而不是大量生成近重复结构。

输出：

`reports/P70_structure_cluster_analysis.md`

`reports/P70_distribution_concentration.md`

`reports/P70_nearest_neighbor_analysis.md`

---

# 七、P70-E：C2 合法性与多样性的关系

本轮需要分析 C2 在不同生成阶段的合法性约束是否造成结构分布变化。

不修改 C2。

## E1. C2 失败位置

读取已有 C0/C2 生成日志。

统计：

- 首个非法 Token 位置。
- U 端点错误。
- V 端点错误。
- 周期标签错误。
- 节点覆盖。
- 闭合预算。
- EOS。
- 首EOS截断。
- CIF 重构失败。

## E2. 约束强度代理

根据已有日志，计算：

- 每个生成请求的合法候选集合大小。
- 平均合法候选比例。
- 不同阶段合法集合大小。
- 不同阶段候选熵。
- U/V 端点选择的候选数量。
- 闭合预算剩余量。

如果历史日志没有保存这些信息：

标记 NOT AVAILABLE。

不重新运行模型补齐。

## E3. 合法集合与结构多样性

研究：

- 合法集合越小的请求是否生成更相似结构？
- 哪些结构事件阶段对最终拓扑覆盖影响更大？
- C2 约束是否在特定位置显著压缩候选空间？
- 结构闭合阶段是否导致模式集中？

只有当现有数据包含完整、可配对的候选信息时，才能开展对应分析。

不能仅凭最终结构反推每个 Token 位置的候选空间。

## E4. 约束和多样性的关系

将 C2 机制分成：

- 节点引用合法性。
- 周期边合法性。
- 闭合预算。
- EOS 合法性。

分别分析它们可能产生的影响。

如果无法独立识别各模块作用：

明确标记混杂。

不能将整体 C2 效果分配给某个单独约束模块。

输出：

`reports/P70_constraint_activation_analysis.md`

`reports/P70_legality_diversity_relationship.md`

`reports/P70_constraint_stage_attribution.md`

---

# 八、P70-F：P69 后处理结果的独立解释

P69 的结果需要单独分析。

不得与 P30 的 C0/C2 主对照混合。

## F1. 共同候选池

P69：

2,000 条候选，产生1,727个合理唯一晶体。

各方法选择500个结构。

分析：

- 候选池原始几何多样性。
- 候选池严格新颖性。
- 候选池扩展新颖性。
- 各策略选择集合。
- 选择集合之间的交集。
- 被排除结构的分布。
- MMR/DPP/FPS 的结构偏好。

## F2. 选择策略差异

比较：

- Random。
- Highest Likelihood。
- MMR。
- DPP。
- FPS。

回答：

1. MMR 是否主要选择低似然但高差异结构？
2. DPP 是否偏向少数特定结构簇？
3. FPS 是否优先选择几何边界结构？
4. Random 为什么扩展库外唯一结构最多？
5. 最高似然是否偏向常见结构模式？
6. 不同策略是否具有不同的组成分布？

## F3. 同组成覆盖

重新统计 P69 的严格同组成样本数。

原先只有27对，低于30对的预注册门槛。

本轮可以增加描述性统计，但不能将不足的样本量包装成确认性结论。

必须报告：

- 严格同组成对数。
- 不同目标条件的覆盖。
- 每个组成的结构数量。
- 共同支持比例。
- 不同策略的选择交集。

如果样本量仍不足：

继续标记 INCONCLUSIVE。

## F4. 计算成本

比较：

- 单请求 Frozen T1.08。
- 共同候选池。
- MMR。
- DPP。
- FPS。

统一核算：

候选生成、CIF重构、StructureMatcher、选择算法。

明确说明：

P69 后处理方法是在共同候选池上选择500个结果，不等于独立生成500次结构。

不能将其结构多样性收益直接解释为生成模型能力提高。

输出：

`reports/P70_P69_selection_attribution.md`

`reports/P70_selection_composition_analysis.md`

`reports/P70_selection_efficiency_analysis.md`

---

# 九、P70-G：统一统计分析

本轮为历史数据回溯性审计。

不得称为新的前瞻性预注册实验。

但必须在正式重新计算差异前冻结本轮统计代码和分析协议。

## G1. 统计单位

优先：

Request Group。

其次：

Crystal Group。

不能把：

- 每一对结构距离。
- 每一个Token。
- 每一条等价SLICES。
- 每一个周期边。

当作完全独立样本。

## G2. Bootstrap

建议至少2,000次。

如果CPU预算不足，至少1,000次。

每次重新执行：

- 请求组抽样。
- 结构去重。
- 等样本量匹配。
- 组成分层。
- 周期图分层。
- 几何多样性计算。
- 聚类统计。

不能只对最终平均几何距离进行普通Bootstrap。

## G3. 多重比较

本轮主问题为：

C0 与 C2 的几何多样性差异是否在等样本量和组成匹配后仍然存在？

其他分析：

- 图拓扑。
- 结构簇。
- 最近邻。
- P69策略差异。

均作为机制解释或探索性分析。

不要从大量分层结果中只选择有利结论。

## G4. 缺失数据

对缺失CIF、失败重构和StructureMatcher超时：

- 保留原始请求分母。
- 报告缺失数量。
- 记录失败原因。
- 不静默删除。
- 不使用另一方法的结构补齐。

几何多样性只能在成功得到可比三维结构的子集上计算。

必须同时报告该子集占全部请求的比例。

## G5. 因果边界

只有满足以下条件的历史比较，才能讨论解码方法的影响：

- 相同Checkpoint。
- 相同请求组。
- 相同条件。
- 相同采样参数。
- 相同评价协议。

否则只能报告描述性关联。

不得将P30、P66和P69的不同实验结果拼接成一个C2因果实验。

输出：

`reports/P70_statistical_protocol.md`

`reports/P70_equal_sample_bootstrap.md`

`reports/P70_missing_data_analysis.md`

`reports/P70_causal_evidence_boundary.md`

---

# 十、P70-H：最终根因分类

完成所有分析后，必须将结果归入以下情况。

## H1. 样本数量效应

如果：

等样本量后C0/C2几何距离差异基本消失。

结论：

原始22.3%的多样性下降部分或主要由样本规模和抽样方式造成。

不需要针对几何多样性开发新算法。

## H2. 组成分布效应

如果：

- C2 生成的组成种类减少。
- 高频组成占比提高。
- 同组成几何距离基本不变。
- 组成匹配后总体多样性差异消失。

结论：

主要问题是组成分布集中。

下一步应研究条件组成覆盖、Composition-aware Generation 或组成分层采样。

不能把它称为同组成几何模式坍缩。

## H3. 周期图拓扑效应

如果：

- C2 的周期图簇数量减少。
- 图熵下降。
- 同组成下周期图多样性下降。
- 相同拓扑下的几何距离没有明显下降。

结论：

主要问题发生在拓扑结构分布。

后续优先研究周期图条件生成、图潜变量或结构模式覆盖。

## H4. 同拓扑几何效应

如果：

- 相同组成下周期图分布接近。
- 相同周期图下三维几何距离明显下降。
- 最近邻距离也下降。

结论：

C2 主要损失的是相同拓扑下的几何构型多样性。

后续应考虑几何潜变量、连续坐标生成、晶格参数与原子位置建模。

但必须先确认现有数据是否足够支持这种研究。

## H5. 多层共同效应

如果组成、拓扑、几何三层均有明显变化：

分别报告各层贡献和统计不确定性。

不能简单将它们相加为一个因果百分比。

## H6. 无法识别

如果：

- 同组成覆盖不足。
- CIF匹配存在系统性失败。
- 请求不可配对。
- 参考库覆盖不足。
- 历史数据不完整。

结论：

INCONCLUSIVE。

不得为了给出明确答案而强行选择某个根因。

---

# 十一、P70-I：下一步算法研究方向排序

只有根因分析完成后，才能推荐新的算法。

根据结果选择：

| 发现的根因 | 优先研究方向 | 成熟算法参考 |
|---|---|---|
| 样本数量效应 | 不继续开发算法 | 统计校正 |
| 组成分布集中 | 组成条件生成 | Conditional Generation |
| 拓扑模式集中 | 周期图分布学习 | Graph VAE、Graph Diffusion |
| 同拓扑几何集中 | 连续几何建模 | Equivariant Models、Geometry Diffusion |
| 结构模式覆盖不足 | 质量多样性优化 | MAP-Elites、Novelty Search |
| 候选池足够但选择不足 | 结构级重排序 | MMR、DPP、FPS |

特别要求：

### I1. MAP-Elites

研究是否适合建立周期图、组成和几何描述符构成的结构质量多样性档案。

不能只把已有候选放进MAP-Elites后就称为生成算法。

需要区分：

- 离线候选选择。
- 在线候选生成。
- 结构档案更新。
- 真实生成预算。

### I2. Graph Latent Generation

如果拓扑多样性损失明显：

优先研究图级潜变量，而不是再次尝试普通序列VAE。

### I3. Equivariant Geometry Generation

如果同一周期图下几何多样性明显下降：

优先考虑具有平移、旋转和晶胞变换适应性的几何生成模型。

必须检查与当前SLICES重构流程的接口。

### I4. 不预先启动训练

本轮只提出下一步建议。

不训练任何候选模型。

输出：

`reports/P70_next_research_ranking.md`

`reports/P70_second_innovation_recommendation.md`

---

# 十二、执行环境与资源

服务器：

`compute-1`

本轮严格CPU Only。

GPU使用：

**0 GPU·h。**

允许：

- 历史CSV/JSON读取。
- CIF读取。
- 周期图规范化。
- StructureMatcher。
- 几何指纹计算。
- 组成统计。
- 结构簇统计。
- Bootstrap。
- 历史结果复算。
- SHA256校验。

禁止：

- CUDA。
- GPU Forward。
- GPU Backward。
- MatterGPT训练。
- 新结构生成。
- 新的CIF优化任务。
- DFT。
- 修改历史Checkpoint。
- 修改历史结果。

可以在CPU上对已有CIF和已有结构进行确定性的结构匹配。

如果必须重新运行昂贵几何优化才能获得结果：

优先使用历史保存的优化结构。

缺失时标记NOT AVAILABLE。

不得为了补齐数据偷偷改变原始几何优化协议。

## 12.1 启动检查

```bash
hostname
lscpu
free -h
df -h
nproc
```

检查：

- 实际CPU核心数。
- 内存。
- 磁盘空间。
- 当前CPU负载。
- 共享文件系统。
- 历史实验数据可访问性。

允许与其他CPU进程共享。

不得终止其他任务。

动态限制Worker数量，避免影响其他实验。

## 12.2 CPU预算

建议：

- 先完成Manifest与SHA审计。
- 先运行少量样本验证统计代码。
- 再进行完整结构去重。
- 最后执行Bootstrap。

如CPU成本过高：

优先保证A1、A2、A3。

不能只完成容易得到正面结果的分组。

所有跳过项目明确报告原因。

---

# 十三、交付目录

新建：

`experiments/P70_structural_diversity_root_cause/`

P14—P69全部历史文件只读。

目录：

```text
P70_structural_diversity_root_cause/
├── README.md
├── manifests/
├── source_audit/
├── structures/
├── composition/
├── periodic_graph/
├── geometry/
├── clustering/
├── statistics/
├── figures/
├── logs/
├── reports/
└── SHA256SUMS
```

必须生成：

1. `reports/P70_historical_data_audit.md`
2. `reports/P70_protocol_compatibility.md`
3. `reports/P70_evidence_boundary.md`
4. `reports/P70_equal_sample_analysis.md`
5. `reports/P70_sample_size_sensitivity.md`
6. `reports/P70_geometry_statistical_analysis.md`
7. `reports/P70_composition_distribution.md`
8. `reports/P70_same_composition_diversity.md`
9. `reports/P70_composition_matched_comparison.md`
10. `reports/P70_composition_decomposition.md`
11. `reports/P70_periodic_graph_diversity.md`
12. `reports/P70_topology_geometry_decomposition.md`
13. `reports/P70_same_graph_geometry_variation.md`
14. `reports/P70_graph_novelty_analysis.md`
15. `reports/P70_structure_cluster_analysis.md`
16. `reports/P70_distribution_concentration.md`
17. `reports/P70_nearest_neighbor_analysis.md`
18. `reports/P70_constraint_activation_analysis.md`
19. `reports/P70_legality_diversity_relationship.md`
20. `reports/P70_constraint_stage_attribution.md`
21. `reports/P70_P69_selection_attribution.md`
22. `reports/P70_selection_composition_analysis.md`
23. `reports/P70_selection_efficiency_analysis.md`
24. `reports/P70_statistical_protocol.md`
25. `reports/P70_equal_sample_bootstrap.md`
26. `reports/P70_missing_data_analysis.md`
27. `reports/P70_causal_evidence_boundary.md`
28. `reports/P70_next_research_ranking.md`
29. `reports/P70_second_innovation_recommendation.md`
30. `reports/P70_final_decision.md`
31. `reports/P70_experiment_summary.csv`

保存：

- 全部输入Manifest。
- 原始C0/C2请求。
- 原始CIF。
- 原始结构指纹。
- 周期图规范化结果。
- 元素组成。
- StructureMatcher结果。
- 几何距离矩阵或可重建数据。
- 结构簇分配。
- 训练库匹配结果。
- 参考库Manifest。
- 等样本量重采样结果。
- Bootstrap分布。
- 缺失数据记录。
- 分析代码。
- CPU资源记录。
- 输入输出SHA256。

所有派生文件必须能够从冻结输入和分析脚本重新生成。

---

# 十四、最终必须提供的核心结果表

## 表一：样本数量校正

| 指标 | C0 | C2 | 原始差值 | 等样本量差值 | 95% CI |
|---|---:|---:|---:|---:|---:|
| 平均两两几何距离 | | | | | |
| 最近邻距离 | | | | | |
| 角度指纹数量 | | | | | |
| 周期图唯一数量 | | | | | |
| 有效结构簇数量 | | | | | |

## 表二：组成分布

| 指标 | C0 | C2 | 差值 |
|---|---:|---:|---:|
| 约分组成数量 | | | |
| Composition Entropy | | | |
| Effective Composition Count | | | |
| Top-10 Composition Share | | | |
| Top-20 Composition Share | | | |
| Composition HHI | | | |
| Rare Composition Coverage | | | |

## 表三：同组成几何多样性

| 组成 | C0结构数 | C2结构数 | C0距离 | C2距离 | 差值 | 是否有足够覆盖 |
|---|---:|---:|---:|---:|---:|---|
| Composition A | | | | | | |
| Composition B | | | | | | |
| Composition C | | | | | | |

## 表四：拓扑与几何分解

| 类别 | C0数量 | C2数量 | C0平均距离 | C2平均距离 |
|---|---:|---:|---:|---:|
| 相同组成、相同周期图 | | | | |
| 相同组成、不同周期图 | | | | |
| 不同组成 | | | | |

## 表五：结构分布集中程度

| 指标 | C0 | C2 |
|---|---:|---:|
| Geometry Cluster Count | | |
| Graph Cluster Count | | |
| Largest Cluster Share | | |
| Cluster Entropy | | |
| Effective Cluster Number | | |
| Singleton Share | | |
| Nearest Neighbor Distance | | |
| Duplicate Structure Rate | | |

## 表六：最终根因判定

| 候选根因 | 证据 | 是否支持 | 证据等级 |
|---|---|---|---|
| 样本数量效应 | | | |
| 组成分布集中 | | | |
| 周期图拓扑集中 | | | |
| 同拓扑几何集中 | | | |
| 结构簇集中 | | | |
| C2特定阶段限制 | | | |
| 统计口径影响 | | | |

---

# 十五、最终必须回答的问题

1. P30的C0/C2是否真正使用相同请求和相同模型？
2. 101与244的样本规模差异是否影响几何距离？
3. 等样本量之后，22.3%的差距是否仍然存在？
4. C2是否降低了不同化学组成的覆盖？
5. 相同组成下C2是否仍然降低几何多样性？
6. C2是否集中于少数高频组成？
7. C2是否集中于少数周期图拓扑？
8. 相同周期图下的几何多样性是否下降？
9. C0与C2的结构簇分布是否不同？
10. C2是否增加近重复晶体？
11. 周期图唯一数量是否下降？
12. C2的多样性损失是否发生在特定生成阶段？
13. 是否存在足够数据证明某个约束模块是主要原因？
14. P69的MMR/DPP/FPS是否只是改变候选选择？
15. MMR的几何多样性收益能否在同组成下复现？
16. DPP是否真正优于MMR？
17. 随机选择为什么获得较高的扩展库外唯一数量？
18. 几何多样性和新颖性是否存在明显冲突？
19. 现有结构数据是否足够区分拓扑与几何效应？
20. 是否存在可明确量化的C2多样性损失根因？
21. 下一步应该研究组成、拓扑还是几何生成？
22. 是否有足够证据启动Graph Latent Diffusion？
23. 是否有足够证据启动MAP-Elites？
24. 是否有足够证据启动Equivariant Geometry Generation？
25. 第二个核心算法最值得选择哪一个方向？

---

# 十六、最终研究决策标准

## 情况一：样本数量导致假象

如果等样本量后差异消失：

停止以C2多样性下降作为主要研究问题。

保留原始结果及校正结果。

不启动新的多样性算法。

## 情况二：组成分布集中

如果同组成几何多样性没有下降，但组成覆盖减少：

下一步研究组成条件生成和组成分布控制。

优先复现Conditional Generation相关成熟算法。

## 情况三：周期图拓扑集中

如果同组成下周期图多样性显著下降：

优先研究周期图生成分布和结构模式覆盖。

考虑Graph VAE、Graph Diffusion和MAP-Elites。

## 情况四：同拓扑几何集中

如果相同组成、相同周期图下的三维几何多样性明显下降：

优先研究几何潜变量和等变几何生成模型。

不再重复全局SLICES序列VAE。

## 情况五：多层共同退化

分别研究：

- 组成选择。
- 周期图拓扑。
- 同拓扑几何变化。

不能将它们包装成一个未经验证的统一根因。

## 情况六：数据不足

如果严格同组成结构数量不足、几何匹配失败或请求不可配对：

标记INCONCLUSIVE。

不得强行选择某个算法方向。

---

# 十七、严格执行纪律

1. P14—P69历史文件全部只读。
2. 不覆盖原始CIF。
3. 不修改历史结构。
4. 不重新生成结构。
5. 不训练MatterGPT。
6. 不运行GPU Forward。
7. 不开展DFT。
8. 不重新训练P0。
9. 不修改StructureMatcher阈值。
10. 不修改历史合理性标准。
11. 不修改历史几何指纹。
12. 不将不同字符串当作不同晶体。
13. 不将不同节点编号当作不同周期图。
14. 不将组成多样性等同于几何多样性。
15. 不将周期图多样性等同于三维几何多样性。
16. 不把样本规模不同的几何距离直接当作严格比较。
17. 不将P69候选池选择与P30生成结果混合。
18. 不将请求级统计当作训练Seed统计。
19. 不将历史关联结果描述为已证明的因果关系。
20. 不使用P0代理命中作为主要根因判断。
21. 不删除失败和超时。
22. 不忽略StructureMatcher未匹配结构。
23. 不为了获得明确结论而放宽同组成标准。
24. 不根据C0/C2差值调整聚类阈值。
25. 不超过0 GPU·h。
26. 不终止其他CPU进程。
27. 不修改其他任务配置。
28. 所有阴性结果完整归档。
29. 所有交付文件完成SHA256核验。

---

# 十八、最终论文定位

第一核心算法候选：

**C2：动态端点引用与闭合预算约束解码。**

强训练基线：

**K2 Parallel MTP。**

强推理基线：

**Frozen MatterGPT + C2 + Temperature 1.08。**

第二核心算法：

**暂不确定。**

P69的MMR、DPP和FPS：

保留为成熟多样性选择基线。

本轮真正要解决的问题：

**C2提高结构合法性的同时，究竟在哪一个结构层次损失了多样性？**

只有确定这个问题，才决定后续研究：

- 组成条件生成。
- 周期图生成。
- 几何结构生成。
- 质量多样性优化。

不能为了凑齐两个创新点而随意选择网络架构。

现在开始执行P70。

使用compute-1，CPU Only，0 GPU·h。

首先复核P30原始C0/C2结构和几何指纹，然后进行等样本量重采样、严格同组成匹配、周期图与三维几何分解、结构簇集中分析。

随后独立分析P69共同候选池的MMR、DPP和FPS结果。

最后给出明确的根因排序、证据等级和下一步算法研究建议。

不要只输出计划。

必须实际读取历史原始结构、复算统计、检查缺失数据并生成完整报告。

如果数据不足，明确给出INCONCLUSIVE。

本轮不以获得GO为目标，而是找到下一项研究真正值得解决的科学问题。