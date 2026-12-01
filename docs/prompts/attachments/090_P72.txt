# P72：固定合理结构预算下的周期图拓扑覆盖效率分析
# Fixed-Budget Periodic Graph Topology Coverage Analysis

## 一、研究目标

项目目录：

`@PROJECT_ROOT@`

毕业论文：

《基于深度学习的材料逆向生成》

当前研究定位：

第一核心算法候选：

**C2：动态端点引用与闭合预算约束解码。**

强推理基线：

- Frozen MatterGPT + C2。
- Frozen MatterGPT + Temperature 1.08 + C2。

强训练基线：

- K2 Parallel MTP。
- W3。

后处理基线：

- MMR。
- DPP。
- FPS。

第二核心算法：

尚未确定。

历史研究状态：

- P66 TLS：STOP。
- P67 NRLS：STOP。
- P68 Conditional Transformer VAE：STOP。
- P69 Online CADD：STOP。
- P70：H6，INCONCLUSIVE。
- P71：INCONCLUSIVE。

本阶段不开发新算法。

不训练模型。

不生成新结构。

不开展几何弛豫。

不开展 DFT。

本轮只复用 P71 的1500条 C0 和1500条 C2 自然生成结果，分析在相同合理结构预算下，两种解码方式的组成、周期图和几何结构覆盖差异。

### 核心科学问题

P71 已经得到：

| 指标 | C0 | C2 |
|---|---:|---:|
| 自然生成请求 | 1500 | 1500 |
| 合理结构 | 500 | 1247 |
| 合理唯一结构 | 492 | 1237 |
| 约分组成数量 | 473 | 1160 |
| E2 | 492 | 1237 |
| 最近邻距离 | 0.09516 | 0.07299 |

C2 在相同1500次请求下产生了更多合理唯一结构。

但这还不能证明 C2 在相同合理结构数量下具有更高的拓扑探索能力。

需要区分：

**实验一：固定请求预算。**

相同1500次请求，比较最终能够得到多少合理唯一结构和周期图。

**实验二：固定合理结构预算。**

两种方法各提供相同数量的合理唯一结构，再比较组成、周期图和几何覆盖。

**实验三：固定实际计算预算。**

比较单位 GPU 时间、CPU 重构时间和端到端服务时间内能够获得多少合理唯一结构和不同周期图。

这三个实验分别衡量：

- 生成成功率。
- 每个有效结构的覆盖效率。
- 实际计算资源效率。

不得混为一个指标。

本轮最终必须回答：

**C2 的优势主要来自提高合法结构产出数量，还是在每个合理结构上也具有更高的组成与周期图探索效率？**

---

# 二、历史数据审计

首先读取：

`experiments/P71_composition_topology_geometry_diagnosis/`

同时复核：

`experiments/P70_structural_diversity_root_cause/`

`experiments/P69_constraint_aware_diverse_decoding/`

`experiments/P65_evaluation_reliability_audit/`

实际路径以服务器文件系统为准。

## 2.1 P71 自然生成数据

必须恢复：

- C0 的1500条原始请求。
- C2 的1500条原始请求。
- C0 的500个合理结构。
- C2 的1247个合理结构。
- C0 的492个合理唯一结构。
- C2 的1237个合理唯一结构。
- 全部 CIF。
- Request ID。
- Sampling Seed。
- Target Condition。
- C2 Replay。
- StructureMatcher。
- 约分化学式。
- 原胞节点数量。
- 周期图规范化结果。
- E2 认证证书。
- E3 认证证书。
- 几何指纹。
- 重构失败记录。

逐条检查：

1. 请求是否能够追溯。
2. 结构是否能够追溯到请求。
3. 不同 SLICES 是否可能对应同一个晶体。
4. 同一个周期图是否存在多个几何表示。
5. 是否有超胞、基底变换和节点重编号造成的重复计数。
6. 失败请求是否完整保留。
7. StructureMatcher 超时是否进入原始失败统计。

## 2.2 P71 关键分类复核

历史结果：

| C2 新增 E3 分类 | 对全部 C0 | 对严格匹配 C0 |
|---|---:|---:|
| C0 未见约分组成 | 709 | 738 |
| 已见组成、未见 E2 | 38 | 9 |
| 已见 E2、不同 E3 | 0 | 0 |
| 已有等效 E3 | 0 | 0 |

必须恢复这张表的准确分母和分类定义。

不能直接将709、738和38相加后当成同一统计口径。

必须说明：

- 第一列相对哪个 C0 集合。
- 第二列相对哪个严格匹配集合。
- E2 和 E3 的准确语义。
- 是否存在跨请求的结构别名。
- 是否存在同一结构在多个 Request Group 出现。

## 2.3 E2/E3 定义审计

从 P71 原始源码和认证文件中读取 E2、E3 的实际定义。

不得自行重新定义。

至少明确：

- E2 是否代表认证周期图等价类。
- E3 是否代表认证三维结构等价类。
- 节点重编号是否被规范化。
- 边重排序是否被规范化。
- 周期平移是否保留。
- 超胞和晶胞基底变化如何处理。
- 几何匹配阈值是什么。
- 未决映射如何处理。

本轮必须沿用 P71 已冻结的主要 E2/E3 认证协议。

如果发现历史实现存在错误，必须先独立审计和记录，不能直接修改阈值。

输出：

`reports/P72_historical_data_audit.md`

`reports/P72_E2_E3_definition_audit.md`

`reports/P72_request_traceability.md`

---

# 三、P72-A：固定合理结构预算比较

这是本轮第一核心实验。

## A1. 实验设计

C0 有492个合理唯一结构。

C2 有1237个合理唯一结构。

选择相同数量的合理唯一结构进行比较。

主要预算：

\[
B=492
\]

即：

- C0：从492个合理唯一结构中构建完整集合。
- C2：从1237个合理唯一结构中无放回抽取492个。

同时进行预算敏感性分析：

\[
B\in\{100,200,300,400,492\}
\]

其中100、200、300、400用于观察覆盖增长曲线，492作为最大共同预算。

## A2. C2 重复抽样

对于 C2 的1237个结构：

每次从结构集合中无放回抽取 B 个。

建议：

每个预算至少执行2000次确定性重复抽样。

随机种子固定并保存。

每次重新计算：

- 约分组成数量。
- E2 周期图数量。
- E3 三维结构数量。
- 严格训练暴露库外 E2 数量。
- 严格训练暴露库外 E3 数量。
- 扩展参考库外结构数量。
- Composition Entropy。
- E2 Entropy。
- E3 Entropy。
- Effective Composition Count。
- Effective E2 Count。
- Effective E3 Count。

对于 C0：

主要分析使用完整492个结构。

同时进行 Request Group Bootstrap，估计抽样不确定性。

为了公平比较，C0 与 C2 每次比较使用相同的结构预算。

## A3. 随机抽样与分层抽样

C2 主要分析采用随机无放回抽样。

另增加：

- 按 Request Group 分层。
- 按 Target Condition 分层。
- 按原胞节点数分层。

这些作为敏感性分析。

不能根据 E2/E3 结果选择最有利的抽样方式。

不能为了提高 C0 的覆盖率而事后改变分层权重。

## A4. 核心指标

定义：

\[
Coverage_{\mathrm{composition}}(B)
=
\frac{N_{\mathrm{unique\ composition}}}{B}
\]

\[
Coverage_{\mathrm{E2}}(B)
=
\frac{N_{\mathrm{unique\ E2}}}{B}
\]

\[
Coverage_{\mathrm{E3}}(B)
=
\frac{N_{\mathrm{unique\ E3}}}{B}
\]

同时计算熵和有效数量：

\[
N_{\mathrm{eff}}
=
\exp\left(-\sum_i p_i\log p_i\right)
\]

分别针对组成、E2和E3计算。

需要特别注意：

如果每个合理唯一结构本身对应一个不同 E2，那么：

\[
Coverage_{\mathrm{E2}}(B)=1
\]

这种情况下不能继续把 E2 唯一数量增加解释为单位结构拓扑多样性提高。

必须进一步分析：

- 周期图类别分布。
- 图结构特征。
- 图熵。
- 训练集外拓扑。
- 不同拓扑族的覆盖。

## A5. 主要问题

回答：

1. 相同492个合理唯一结构预算下，C0/C2 的组成覆盖是否不同？
2. E2 认证周期图覆盖是否不同？
3. E3 认证三维结构覆盖是否不同？
4. 有效 E2 数量是否不同？
5. 周期图熵是否不同？
6. 是否存在某一方法更容易覆盖稀有周期图？
7. C2 的额外结构数量是否是其拓扑覆盖优势的唯一来源？

输出：

`reports/P72_fixed_valid_budget_protocol.md`

`reports/P72_fixed_valid_budget_results.md`

`reports/P72_coverage_curves.md`

---

# 四、P72-B：固定请求预算比较

这一部分衡量 C2 的实际部署收益。

## B1. 冻结请求预算

两种方法均使用：

1500条请求。

复用 P71 已有自然生成结果。

不新增请求。

## B2. 统计

分别报告：

- 合理结构数量。
- 合理唯一结构数量。
- 唯一组成数量。
- 唯一 E2 数量。
- 唯一 E3 数量。
- 严格训练暴露库外 E2。
- 严格训练暴露库外 E3。
- 扩展参考库外结构。
- 组成熵。
- E2 熵。
- E3 熵。
- 最近邻距离。

## B3. 主要问题

比较：

\[
Y_{\mathrm{valid}}
=
\frac{N_{\mathrm{reasonable}}}{N_{\mathrm{requests}}}
\]

\[
Y_{\mathrm{unique}}
=
\frac{N_{\mathrm{reasonable,unique}}}{N_{\mathrm{requests}}}
\]

\[
Y_{\mathrm{E2}}
=
\frac{N_{\mathrm{unique,E2}}}{N_{\mathrm{requests}}}
\]

\[
Y_{\mathrm{E3}}
=
\frac{N_{\mathrm{unique,E3}}}{N_{\mathrm{requests}}}
\]

回答：

C2 是否在固定1500次请求下产生更多合理结构和周期图？

如果有，增加量中有多少来自：

- 更高的合法结构成功率。
- 更多不同组成。
- 已见组成中的新 E2。
- 已见 E2 下的新 E3。

不能把结构数量增加直接解释为每个结构的多样性增加。

输出：

`reports/P72_fixed_request_budget_results.md`

---

# 五、P72-C：固定合理结构预算下的拓扑分布

这是本轮第二核心实验。

单纯统计 E2 唯一数量还不够。

需要比较周期图分布是否集中在少数图结构上。

## C1. 图结构特征

使用 P53/P54/P66/P67 已认证的周期图表示。

提取：

- 节点数。
- 元素节点标签。
- 节点度数。
- 度数分布。
- 周期边数量。
- 多重边数量。
- 自环数量。
- 周期平移标签分布。
- 连通性。
- 周期图规范化指纹。

必须保留有向周期多重图语义。

不能把周期图转换成普通无向简单图后直接计算拓扑唯一性。

## C2. 周期图分布熵

分别对 C0 和 C2 计算：

\[
H_{\mathrm{E2}}
=
-\sum_g p(g)\log p(g)
\]

有效周期图数量：

\[
N_{\mathrm{eff,E2}}
=
\exp(H_{\mathrm{E2}})
\]

同时报告：

- Top-10 图族占比。
- Top-20 图族占比。
- 最大图族占比。
- Graph HHI。
- Graph Gini。
- Singleton E2 Share。
- Rare Graph Coverage。

在相同合理结构预算下进行比较。

## C3. 周期图类别

如果 P71 的 E2 是精确等价类，则增加描述性图结构分族：

- 节点数分层。
- 度数分布分层。
- 周期平移类型分层。
- 多重边模式。
- 周期图局部结构指纹。

这些是描述性图族，不得替代 E2 认证等价关系。

必须说明图族定义。

不能将不同描述性图族直接称为不同晶体。

## C4. 拓扑新颖性

使用 P65 的严格训练暴露参考库。

计算：

- 已知训练 E2。
- 新 E2。
- 无法确定是否训练暴露的 E2。

另外报告：

- 1,903旧参考库口径。
- 23,583扩展已审计参考库口径。

不能把23,583个结构全部称为训练数据。

## C5. 主要问题

1. C2 是否具有更高的周期图熵？
2. C2 是否增加有效周期图数量？
3. 相同合理结构预算下，C2 是否覆盖更多稀有图族？
4. C2 是否提高严格训练库外 E2 数量？
5. C2 的周期图分布是否更加集中？
6. 是否存在某些图族在 C2 中占比显著提高？

输出：

`reports/P72_periodic_graph_distribution.md`

`reports/P72_graph_entropy_analysis.md`

`reports/P72_topology_novelty.md`

---

# 六、P72-D：组成与拓扑覆盖效率分解

这是本轮最重要的机制归因。

P71 的新增结构分类：

| 分类 | 对全部 C0 |
|---|---:|
| C0未见组成 | 709 |
| 已见组成、未见E2 | 38 |
| 已见E2、不同E3 | 0 |

这意味着新增结构大部分出现在 C0 未覆盖的组成中。

但不能直接断言这是组成条件学习的优势。

还需要研究固定有效结构预算下的结果。

## D1. 组成覆盖

比较：

- Unique Composition。
- Effective Composition Count。
- Composition Entropy。
- Top-10 Composition Share。
- Composition HHI。
- Rare Composition Coverage。

使用相同492结构预算。

## D2. 组成条件下 E2 覆盖

对每个约分化学式：

统计：

- C0 结构数量。
- C2 结构数量。
- C0 E2 数量。
- C2 E2 数量。
- C0 E2 Entropy。
- C2 E2 Entropy。

只对共同组成进行严格配对。

必须报告：

- 共同组成组数量。
- 每组请求数。
- 每组结构数。
- 达到最小覆盖要求的组数。

P71 组成固定实验有22个有效组成组。

本轮不能把22组扩大解释成全部化学体系。

## D3. 组成内拓扑效率

定义：

\[
Coverage_{\mathrm{E2|composition}}(B)
=
\frac{
N_{\mathrm{unique,E2}}
}{
N_{\mathrm{reasonable,unique}}
}
\]

在每个组成组内分别计算。

重点回答：

C2 是否在相同组成下产生更多不同 E2？

如果没有，说明 C2 的拓扑覆盖收益主要来自组成覆盖增加，而不是同组成下的拓扑探索能力提高。

## D4. 新增结构来源分解

将 C2 的新增 E2/E3 按来源分类：

1. 新组成。
2. 已见组成下的新 E2。
3. 已见 E2 下的新 E3。
4. 已有等价结构。
5. 无法确定。

分别统计：

- 原始请求口径。
- 固定合理结构预算口径。
- 严格共同组成口径。

不能混合不同分母。

输出：

`reports/P72_composition_topology_decomposition.md`

`reports/P72_within_composition_graph_coverage.md`

`reports/P72_incremental_structure_sources.md`

---

# 七、P72-E：E2 与 E3 的层次关系

本轮必须专门分析 E2 和 E3。

P71 中：

- C0：E2 492。
- C2：E2 1237。
- 同一 E2 下新增 E3 为0。

但是自然覆盖不足，不能因此认定同一周期图下不存在不同几何构型。

## E1. 层次统计

建立：

Composition → E2 → E3。

每个结构明确归属：

- 一个约分组成。
- 一个认证 E2 周期图类。
- 一个认证 E3 三维结构类。

如果 E3 认证存在未决：

单独记录。

## E2. 每个 E2 下的 E3 数量

统计：

- E2 总数。
- E2 下只有一个 E3 的数量。
- E2 下存在多个 E3 的数量。
- E2 下 E3 的平均数量。
- E2 下 E3 的最大数量。
- E2 重复率。
- E3 重复率。

分别报告 C0 和 C2。

## E3. 条件几何多样性

仅对两臂均有足够重复的 E2 组计算：

- E3 数量。
- 几何距离。
- 最近邻距离。
- 晶格参数距离。
- 原子位置指纹。

如果两臂没有足够重复 E2：

明确报告不能判断同拓扑几何多样性。

不能把不同 E2 的几何距离当作同拓扑几何多样性。

## E4. 重构器因素

区分：

- 同一 Tape 的重复重构。
- 不同 Tape、同一 E2。
- 不同请求、同一 E2。
- 不同 E2。

沿用 P71 的重构随机性证据。

同一 Tape 的重复重构不能计为模型生成的多个独立结构。

输出：

`reports/P72_E2_E3_hierarchy.md`

`reports/P72_same_topology_geometry.md`

---

# 八、P72-F：固定 GPU 时间与端到端预算分析

本轮不运行 GPU，但必须利用 P71 资源账本进行历史计算成本分析。

P71 已记录：

- 设备0、2。
- 持卡0.3992 GPU·h。
- 1500条 C0。
- 1500条 C2。
- 统一90秒结构重构超时。
- 30个 CPU Worker。

## F1. GPU 成本

分别读取 C0/C2 的实际设备事件时间。

不能直接将总0.3992 GPU·h平均分给两臂，除非原始日志确实支持等分。

计算：

- GPU Active Time。
- 生成Token数。
- GPU推理时间。
- 合理唯一结构/GPU Hour。
- E2唯一结构/GPU Hour。
- E3唯一结构/GPU Hour。

## F2. CPU 成本

读取：

- Parser。
- CIF Reconstruction。
- Geometry Optimization。
- StructureMatcher。
- 周期图规范化。
- 去重。

分别统计 C0/C2。

## F3. 端到端成本

定义：

\[
T_{\mathrm{end-to-end}}
=
T_{\mathrm{GPU}}
+
T_{\mathrm{CPU\ critical\ path}}
\]

如果 CPU 和 GPU 并行执行，不能简单将两者墙钟直接相加。

必须区分：

- GPU Active Time。
- CPU Active Time。
- 总墙钟时间。
- CPU-GPU重叠时间。

## F4. 固定时间效率

分别报告：

- 合理唯一结构/GPU Hour。
- E2唯一结构/GPU Hour。
- E3唯一结构/GPU Hour。
- 合理唯一结构/端到端服务小时。
- E2唯一结构/端到端服务小时。

如果缺少逐臂资源数据：

标记 NOT AVAILABLE。

不能通过平均分配猜测。

## F5. 两种效率的区别

必须分别给出：

**固定请求预算下的覆盖效率。**

**固定合理结构预算下的拓扑覆盖效率。**

C2 可能在固定请求预算下有优势，但在固定合理结构预算下没有优势。

这两种情况都具有科学价值。

输出：

`reports/P72_fixed_compute_budget.md`

`reports/P72_end_to_end_efficiency.md`

---

# 九、P72-G：统计方法

本轮是历史数据的回溯性分析。

不得称为新的前瞻性预注册实验。

但必须在重新计算正式差异前冻结统计代码、抽样规则和随机种子。

## G1. 固定预算抽样

主要预算：

B=492。

敏感性预算：

B=100、200、300、400。

每次无放回抽样重新计算：

- 组成数量。
- E2数量。
- E3数量。
- 熵。
- 有效类别数量。
- 新颖拓扑数量。

## G2. Request Group Bootstrap

建议至少2000次。

每次重新执行：

1. 请求组抽样。
2. 合理结构集合重建。
3. 结构去重。
4. E2/E3分类。
5. 固定预算抽样。
6. 组成与拓扑覆盖计算。

不能把结构对或图边作为独立样本。

## G3. 组成组 Bootstrap

对于同组成比较：

以 Composition Group 为统计单位。

对组成组重抽样。

不能把同一组成下的多个结构当成多个独立化学体系。

## G4. 周期图组 Bootstrap

对于同一 E2 下的 E3 分析：

以 E2 组作为统计单位。

如果共同 E2 组数量不足：

报告样本量和统计功效限制。

## G5. 多重比较

主要比较：

1. 固定合理结构预算下的 E2 覆盖效率。
2. 固定合理结构预算下的组成覆盖效率。

其他指标：

- E3。
- 几何多样性。
- 图族熵。
- GPU时间效率。

作为次要或机制诊断。

不能在大量指标中挑选最有利结果。

## G6. 区间解释

分别报告：

- 请求组95%区间。
- Composition Group区间。
- E2 Group区间。
- 固定预算抽样区间。

不能将请求级区间解释为训练Seed间稳定性。

本轮所有结果仍然来自已有模型权重。

输出：

`reports/P72_statistical_protocol.md`

`reports/P72_fixed_budget_bootstrap.md`

`reports/P72_composition_group_statistics.md`

`reports/P72_E2_group_statistics.md`

---

# 十、P72-H：第二创新点的研究准入

本轮不训练任何新算法。

但必须给出明确的下一步研究方向。

## H1. 组成覆盖优势

如果：

- 固定合理结构预算下 C2 的组成覆盖更高。
- 同组成 E2 覆盖没有明显差异。

结论：

C2 的拓扑覆盖优势主要来自更广的组成覆盖。

后续可以研究 Composition-aware Generation。

但必须与 C2 当前已有的组成分布变化区分。

## H2. 同组成拓扑覆盖优势

如果：

- 固定合理结构预算下 C2 的 E2 覆盖更高。
- 同组成内 E2 有效数量也更高。
- 结果在共同组成组中可复现。

结论：

C2 可能提高同组成拓扑探索效率。

后续可以研究：

- Graph VAE。
- Periodic Graph Diffusion。
- Topology-aware Conditional Generation。
- MAP-Elites。

## H3. 固定预算无拓扑优势

如果：

- C2 固定请求预算下 E2 更多。
- 固定合理结构预算下 E2 覆盖相同。

结论：

C2 的主要价值是提高合法结构产出，而不是提高单个合理结构的拓扑探索效率。

这种情况下，不应再围绕拓扑多样性开发独立算法。

## H4. 同拓扑几何证据仍不足

如果：

- 同一 E2 下重复 E3 不足。
- 两臂共同 E2 组不足。

结论：

不启动 Equivariant Geometry Generation。

先补足相同周期图下的重复结构证据。

## H5. 固定GPU时间优势

如果 C2：

- 每GPU小时合理唯一结构更多。
- 每GPU小时E2更多。
- 端到端服务成本可接受。

则可以将其部署价值与拓扑覆盖效率分开报告。

不能将高成功率自动等同于更高单结构多样性。

## H6. INCONCLUSIVE

如果共同组成或共同 E2 覆盖不足：

明确报告。

不强行确定第二算法方向。

输出：

`reports/P72_next_research_ranking.md`

`reports/P72_second_innovation_decision.md`

---

# 十一、P72-I：资源与执行环境

服务器：

`compute-1`

本阶段：

**CPU Only，0 GPU·h。**

不使用：

- GPU Forward。
- GPU Backward。
- 模型训练。
- 新结构生成。
- CIF几何优化。
- DFT。

允许：

- 历史结构读取。
- Manifest核验。
- CIF读取。
- 周期图规范化。
- E2/E3分类。
- 结构去重。
- 组成统计。
- 熵和覆盖统计。
- Bootstrap。
- 现有几何指纹复算。
- 历史资源账本分析。

## I1. 启动检查

```bash
hostname
lscpu
free -h
df -h
nproc
```

检查：

- CPU核心数。
- 内存。
- 磁盘空间。
- 共享文件系统。
- 当前CPU负载。

允许与其他CPU任务共享。

不得终止其他进程。

## I2. CPU调度

先执行：

1. Manifest审计。
2. E2/E3定义核查。
3. 少量抽样测试。
4. 全量结构分类。
5. 固定预算重复抽样。
6. Bootstrap。
7. 计算成本分析。

先Benchmark。

CPU资源不足时：

优先保证固定预算E2覆盖、组成覆盖和严格新颖性分析。

不得只报告有利结果。

---

# 十二、P72-J：交付目录

新建：

`experiments/P72_fixed_budget_topology_coverage/`

P14—P71全部历史文件只读。

建议目录：

```text
P72_fixed_budget_topology_coverage/
├── README.md
├── manifests/
├── historical_audit/
├── structure_identity/
├── composition/
├── periodic_graph/
├── geometry/
├── fixed_budget/
├── compute_budget/
├── statistics/
├── figures/
├── logs/
├── reports/
└── SHA256SUMS
```

必须生成：

1. `reports/P72_historical_data_audit.md`
2. `reports/P72_E2_E3_definition_audit.md`
3. `reports/P72_request_traceability.md`
4. `reports/P72_fixed_valid_budget_protocol.md`
5. `reports/P72_fixed_valid_budget_results.md`
6. `reports/P72_coverage_curves.md`
7. `reports/P72_fixed_request_budget_results.md`
8. `reports/P72_periodic_graph_distribution.md`
9. `reports/P72_graph_entropy_analysis.md`
10. `reports/P72_topology_novelty.md`
11. `reports/P72_composition_topology_decomposition.md`
12. `reports/P72_within_composition_graph_coverage.md`
13. `reports/P72_incremental_structure_sources.md`
14. `reports/P72_E2_E3_hierarchy.md`
15. `reports/P72_same_topology_geometry.md`
16. `reports/P72_fixed_compute_budget.md`
17. `reports/P72_end_to_end_efficiency.md`
18. `reports/P72_statistical_protocol.md`
19. `reports/P72_fixed_budget_bootstrap.md`
20. `reports/P72_composition_group_statistics.md`
21. `reports/P72_E2_group_statistics.md`
22. `reports/P72_next_research_ranking.md`
23. `reports/P72_second_innovation_decision.md`
24. `reports/P72_final_decision.md`
25. `reports/P72_experiment_summary.csv`

保存：

- P71全部原始请求Manifest。
- P71原始CIF索引。
- C0/C2合理结构集合。
- C0/C2唯一结构集合。
- E2/E3认证结果。
- 结构别名。
- 周期图指纹。
- 约分组成。
- 训练暴露匹配。
- 1,903参考库匹配。
- 23,583扩展库匹配。
- 固定预算抽样结果。
- Bootstrap结果。
- 组成覆盖曲线。
- E2覆盖曲线。
- E3覆盖曲线。
- 计算成本。
- 分析脚本。
- 输入输出SHA256。

所有派生结果必须能够通过冻结输入和脚本重新生成。

---

# 十三、最终必须提供的结果表

## 表一：固定合理结构预算比较

| 预算B | 方法 | 组成唯一数 | E2唯一数 | E3唯一数 | 有效E2数 | E2熵 | 严格库外E2 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 100 | C0 | | | | | | |
| 100 | C2 | | | | | | |
| 200 | C0 | | | | | | |
| 200 | C2 | | | | | | |
| 300 | C0 | | | | | | |
| 300 | C2 | | | | | | |
| 400 | C0 | | | | | | |
| 400 | C2 | | | | | | |
| 492 | C0 | | | | | | |
| 492 | C2 | | | | | | |

## 表二：固定请求预算比较

| 指标 | C0 | C2 | 差值 | 95% CI |
|---|---:|---:|---:|---:|
| 合理结构 | | | | |
| 合理唯一结构 | | | | |
| 组成数量 | | | | |
| E2数量 | | | | |
| E3数量 | | | | |
| 严格库外E2 | | | | |
| 严格库外E3 | | | | |

## 表三：组成内拓扑覆盖

| 组成组 | C0结构数 | C2结构数 | C0 E2数 | C2 E2数 | C0 E2熵 | C2 E2熵 |
|---|---:|---:|---:|---:|---:|---:|
| Composition A | | | | | | |
| Composition B | | | | | | |
| Composition C | | | | | | |

## 表四：E2/E3层次关系

| 指标 | C0 | C2 |
|---|---:|---:|
| E2总数 | | |
| 只有一个E3的E2组 | | |
| 多个E3的E2组 | | |
| 每个E2平均E3数 | | |
| 每个E2最大E3数 | | |
| 同E2几何距离 | | |
| 同E2最近邻距离 | | |

## 表五：固定计算预算

| 方法 | GPU Hour | CPU重构时间 | 合理唯一/GPUh | E2/GPUh | E3/GPUh | 端到端唯一/小时 |
|---|---:|---:|---:|---:|---:|---:|
| C0 | | | | | | |
| C2 | | | | | | |

---

# 十四、最终必须回答的问题

1. P71的C0/C2原始请求和结构是否完全可追溯？
2. E2/E3是否存在重复或定义混淆？
3. 固定492个合理唯一结构预算后，C0/C2的组成覆盖是否不同？
4. 固定合理结构预算后，E2覆盖是否不同？
5. 固定合理结构预算后，E3覆盖是否不同？
6. C2的周期图熵是否更高？
7. C2的有效周期图数量是否更高？
8. C2是否覆盖更多稀有图族？
9. C2的严格训练库外E2是否更多？
10. C2的拓扑覆盖收益是否主要来自新增组成？
11. 相同组成下，C2是否具有更多E2？
12. P71的22个组成组能否提供可靠组内证据？
13. 已见E2下是否存在不同E3？
14. 同一周期图下的几何多样性是否仍然INCONCLUSIVE？
15. 固定1500请求时，C2多获得多少合理唯一结构？
16. 固定492合理唯一结构时，C2是否仍然具有覆盖优势？
17. 固定GPU时间时，C2是否具有更高拓扑覆盖效率？
18. CPU重构是否成为主要端到端瓶颈？
19. MMR/DPP/FPS是否具有固定合理结构预算下的覆盖优势？
20. 是否值得研究MAP-Elites？
21. 是否值得研究Novelty Search？
22. 是否值得研究Graph VAE或Graph Diffusion？
23. 是否值得研究Composition-aware Generation？
24. 第二核心算法最值得选择哪个方向？

---

# 十五、严格执行纪律

1. P14—P71历史文件全部只读。
2. 不修改原始CIF。
3. 不重新生成结构。
4. 不训练模型。
5. 不运行GPU Forward。
6. 不开展几何优化。
7. 不开展DFT。
8. 不修改C0/C2。
9. 不修改Tokenizer。
10. 不修改StructureMatcher阈值。
11. 不修改E2/E3认证协议。
12. 不将不同SLICES字符串当作不同晶体。
13. 不将不同节点编号当作不同周期图。
14. 不将不同超胞直接当作不同晶体。
15. 不将E2唯一数量直接等同于E3几何多样性。
16. 不将组成覆盖等同于拓扑覆盖。
17. 不将固定请求预算结果与固定合理结构预算结果混合。
18. 不将历史GPU时间平均分配到两臂。
19. 不将23,583个结构全部自动视为训练暴露结构。
20. 不删除重构失败和StructureMatcher超时。
21. 不将请求级统计当作训练Seed统计。
22. 不将P69候选池选择结果混入P71自然生成结果。
23. 不为了获得拓扑覆盖优势修改抽样规则。
24. 不根据C0/C2差值调整统计阈值。
25. 不超过0 GPU·h。
26. 不终止其他CPU进程。
27. 不修改其他任务配置。
28. 不为了得到GO而修改分析协议。
29. 所有阴性结果完整归档。
30. 所有交付文件完成SHA256核验。

---

# 十六、最终研究决策

第一核心算法候选：

**C2：动态端点引用与闭合预算约束解码。**

强训练基线：

**K2 Parallel MTP。**

强推理基线：

**Frozen MatterGPT + C2 + Temperature 1.08。**

第二核心算法：

**暂不确定。**

本轮必须区分三个结论：

### 情况一：固定合理结构预算下，C2仍有更高E2覆盖

说明C2可能不仅提高合法结构产出，还提高每个有效结构的拓扑探索效率。

可以进一步研究周期图质量多样性优化。

### 情况二：固定合理结构预算下，C0/C2的E2覆盖相同

说明C2的主要优势是提高合法结构成功率，而不是提高单结构拓扑探索效率。

不应再以拓扑覆盖不足为由开发新算法。

### 情况三：组成覆盖提高，但同组成E2覆盖不变

说明主要收益发生在组成空间。

可以进一步研究组成条件生成，但必须证明其不是单纯利用P0组成捷径。

### 情况四：同E2下仍然没有足够E3重复

继续标记同拓扑几何多样性INCONCLUSIVE。

不启动Equivariant Geometry Generation。

### 情况五：固定预算结果仍不确定

不启动大型模型训练。

保留C2现有成果，继续寻找具有独立证据的第二算法方向。

现在开始执行P72。

使用compute-1，CPU Only，0 GPU·h。

首先恢复P71全部结构、E2/E3证书和原始资源账本。

随后完成固定合理结构预算、固定请求预算、组成内周期图覆盖、E2/E3层次分析和固定计算预算分析。

本轮必须实际复算全部统计，不能只引用P71最终报告。

最终重点回答：

**C2究竟提高了每次请求的合理结构产出，还是也提高了每个合理结构的周期图探索效率？**

只有区分这两个问题，才能决定第二个计算机算法创新点究竟应该研究拓扑生成、组成条件生成，还是根本不需要再开发多样性算法。