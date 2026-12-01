# P66：TLS 拓扑感知局部性保持序列化三 Seed 独立复验
# Topology-aware Locality-preserving Serialization for MatterGPT-SLICES

## 一、研究目标

项目目录：

`@PROJECT_ROOT@`

毕业论文：

《基于深度学习的材料逆向生成》

当前研究定位：

**第一核心算法候选：**

C2：动态端点引用与闭合预算约束解码。

**第二核心算法候选：**

TLS：Topology-aware Locality-preserving Serialization。

**强训练基线：**

标准 K=2 Parallel MTP。

**其他重要参考：**

- W3 固定辅助权重。
- Frozen MatterGPT。
- Frozen MatterGPT + Temperature 1.08。
- BFS 图排序。
- 随机等价序列增强。

P62 已经完成 TLS 单 Seed Pilot。

P65 已完成评价可靠性审计。

本阶段不再搜索新的算法，不修改 TLS 的核心定义，不修改原始 MatterGPT Backbone。

核心研究问题：

**在相同训练数据、模型初始化、训练预算和解码规则下，TLS 能否稳定超过 BFS，改善 Transformer 对 SLICES 周期图结构的学习，并提高训练集外合理唯一结构产出？**

必须分别证明：

1. TLS 确实降低了结构事件之间的序列距离。
2. 局部性改善能够迁移到模型的结构预测能力。
3. 局部性改善能够迁移到自由生成。
4. TLS 的生成收益能够在三个独立训练 Seed 上复现。
5. TLS 能够超过 BFS，而不只是超过原始序列化。
6. 几何多样性、合理率和结构新颖性不发生明显退化。

本阶段只研究 TLS。

不启动 EML。

不启动 EML+K2。

不启动 Conditional Transformer VAE。

不启动 L2-SP。

不重新研究 WiSE-FT。

不重新训练 GA-SRM。

不重新训练 MDLM。

---

# 二、P65 提供的研究依据

首先读取：

`experiments/P65_evaluation_reliability_audit/`

重点文件：

- `reports/P65_research_decision.md`
- `reports/P65_experiment_summary.csv`
- `reports/P65_reference_library_audit.md`
- `reports/P65_training_exposure_coverage.md`
- `reports/P65_novelty_recalculation.md`
- `reports/P65_P0_architecture_audit.md`
- `reports/P65_composition_shortcut_analysis.md`
- `reports/P65_temperature_effect_attribution.md`
- `reports/P65_K2_composition_bias.md`

## 2.1 新颖性参考库

P65 核实：

- 原始1,903个参考结构覆盖 P64 本地监督训练库。
- 扩展后的已核实结构并集为23,583个。
- MatterGPT 公开完整预训练语料仍未知。

本轮必须使用来源明确的参考结构。

主要新颖性指标优先采用：

**相对已审计训练暴露结构库的新颖性。**

必须区分：

1. 明确进入训练的结构。
2. 仅存在于外部参考库的结构。
3. 无法确认是否被模型接触的结构。

只有明确属于模型训练暴露的结构才能作为严格的训练集外新颖性参考库。

如果23,583个结构中包含验证、测试或未进入模型训练的结构：

不得全部称为训练集参考库。

可以另行报告相对完整已审计参考库的新颖性。

保留1,903个旧参考库的敏感性分析，方便和P62历史结果比较。

不能将P62旧口径的392/500直接与新口径的结构产出比较。

所有新旧口径必须重新计算。

## 2.2 P0 属性代理

P65 已确认：

- 本地验证集 MAE：0.18462 eV/atom。
- 本地测试集 MAE：0.18608 eV/atom。
- 外部同组成队列 MAE：0.30661 eV/atom。
- 组成基线 MAE：0.28481 eV/atom。
- 部分同组成结构具有排序信号，但大能差样本不足。

因此本轮：

**形成能代理不作为 TLS 的主要 GO/STOP 指标。**

可以作为探索性评价。

不能依靠P0代理命中证明 TLS 改善了真实形成能控制。

---

# 三、P66-A：P62 TLS 算法与源码冻结

首先读取：

`experiments/P62_serialization_marginal_likelihood/`

重点文件：

- `reports/P62A_serialization_algorithm.md`
- `reports/P62A_periodic_graph_equivalence.md`
- `reports/P62A_locality_analysis.md`
- `reports/P62A_c2_compatibility.md`
- `reports/P62A_generation_order_analysis.md`
- `reports/P62A_decision.md`
- `reports/P62_experiment_summary.csv`

具体路径以实际文件系统为准。

## A1. 恢复 P62 TLS 实现

必须从原始源码恢复：

- Event Parser。
- Event Dependency Graph。
- BFS/DFS 排序。
- TLS 初始排列。
- 局部交换算法。
- 排序代价函数。
- 搜索预算。
- 停止条件。
- 随机种子。
- Tie-breaking。
- 结构等价验证。

本轮优先复用P62已经实际运行的TLS版本。

不得因为想提高P66结果而重新设计排序目标。

## A2. 冻结 TLS 数学定义

P62 的基本目标：

\[
J(\pi)=
\frac{1}{|\mathcal A|}
\sum_{(e_i,e_j)\in\mathcal A}
|\pi(e_i)-\pi(e_j)|
\]

其中：

- \(e_i,e_j\)：完整边事件。
- \(\mathcal A\)：共享至少一个节点的边事件对。
- \(\pi\)：事件排列。

本轮保留原始定义。

同时记录：

- 事件平均距离。
- 事件最大距离。
- Token 平均距离。
- 图排序带宽。
- 节点相关边的平均间隔。
- 节点声明到端点引用的距离。

如果P62实际代码对目标函数有其他归一化或权重处理，以原始源码为准。

不能只保留公式而改变实际算法。

## A3. 排序算法冻结

优先恢复：

- 原始 SLICES 排序。
- 随机等价排序。
- BFS。
- TLS。

如果P62同时实现了DFS，只有在其已经属于正式比较的情况下才保留。

不得临时增加大量排序算法。

本轮必须明确：

**BFS 是 TLS 最重要的简单强基线。**

## A4. 结构等价合同

必须逐结构验证：

- 元素组成一致。
- 节点声明一致。
- 节点身份一致。
- 周期边集合一致。
- 周期平移标签一致。
- 多重边关系一致。
- 自环等合法关系一致。
- SLICES Parser 回环一致。
- 原始 CIF 重构结果不发生结构语义变化。

只允许在冻结协议允许的范围内改变边事件顺序。

不同时改变：

- 节点编号。
- 元素分配。
- 周期平移。
- 晶胞基底。
- 结构组成。

如果实际排序算法会改变上述内容，必须单独分析，不得混入TLS主实验。

输出：

`reports/P66_TLS_source_reconstruction.md`

`reports/P66_TLS_algorithm_freeze.md`

`reports/P66_graph_equivalence_contract.md`

---

# 四、P66-B：三 Seed 实验矩阵

正式实验使用四个主要训练臂。

| 编号 | 方法 | 研究作用 |
|---|---|---|
| A0 | 原始 SLICES + MLE | 原始训练基线 |
| A1 | 随机等价边排序 + MLE | 数据增强对照 |
| A2 | BFS + MLE | 最重要的简单图排序基线 |
| A3 | TLS + MLE | 核心算法候选 |

四个训练臂共享：

- MatterGPT Backbone。
- Tokenizer。
- Vocabulary。
- LM Head。
- Property Conditioning。
- Hidden Dimension。
- Transformer 层数。
- Optimizer。
- Learning Rate。
- Effective Batch Size。
- Token Exposure。
- Optimizer Updates。
- 数据分组。
- 训练预算。

本轮不加入 K2 Loss。

不加入 EML。

不加入额外的网络参数。

## B1. 新训练 Seed

建议：

- Seed 201。
- Seed 202。
- Seed 203。

开始前核查这些 Seed 是否已在其他历史实验中使用。

如果重复，选取三个未使用的 Seed，并在正式训练前冻结。

三个 Seed 使用相同的预训练起始 Checkpoint。

通过不同的数据顺序、Dropout 和训练随机性建立独立训练重复。

同一个 Seed 内：

A0、A1、A2、A3 必须使用相同的初始化权重和训练随机性协议。

## B2. 训练预算

沿用P62：

每个实验臂2,000次 Optimizer Updates。

每个 Seed 保存：

- Step0。
- Step250。
- Step500。
- Step1000。
- Step1500。
- Step2000。

主要正式生成使用Step2000。

如果需要 Early Stopping 诊断，使用开发请求和冻结规则。

不得根据正式测试结果选择 Checkpoint。

## B3. 训练数据

沿用P26冻结数据划分。

同一个晶体的所有等价序列必须进入同一个 Crystal Group。

所有实验臂使用相同的训练 Crystal Group。

不新增材料数据库。

不增加 DFT。

不使用测试结构选择排序。

## B4. 训练曝光匹配

四臂必须匹配：

- 原始晶体曝光次数。
- 原始Token曝光数量。
- 有效监督Token。
- Optimizer Updates。
- Batch Size。
- Gradient Accumulation。
- 学习率。
- Optimizer。
- Precision。
- Gradient Clipping。
- Batch 顺序。

A1随机排序必须避免通过额外视图数量获得额外训练曝光。

如果每个Epoch每个结构只提供一个排序视图，则A0/A1/A2/A3全部采用相同的结构曝光次数。

A3排序产生的Token序列长度应与其他方法一致，或者对差异进行明确统计。

不能让TLS因为序列变短而无意中获得不同的有效Token预算。

## B5. 训练成本

分别记录：

- GPU Active Time。
- 训练墙钟时间。
- Forward Time。
- Backward Time。
- Optimizer Time。
- 数据预处理时间。
- 排序预计算时间。
- 有效Token/s。
- 峰值显存。

排序预处理时间也必须纳入实际方法部署成本。

不能只比较模型训练时间而忽略TLS额外排序开销。

输出：

`reports/P66_training_configuration.md`

`reports/P66_seed_manifest.md`

`reports/P66_equal_exposure_protocol.md`

---

# 五、P66-C：局部性机制验证

这是TLS成立的第一个证据层次。

不能仅仅报告排序目标J下降。

必须验证相关结构事件的实际距离变化。

## C1. 固定验证集

使用P26冻结验证集。

对每个结构执行：

- 原始排序。
- 随机排序。
- BFS排序。
- TLS排序。

使用完全相同的周期图和节点映射。

## C2. 局部性指标

计算：

1. Event Dependency Distance。
2. Mean Event Distance。
3. Median Event Distance。
4. 95th Percentile Event Distance。
5. Maximum Event Distance。
6. Token-level Distance。
7. Node Reference Distance。
8. Graph Bandwidth。
9. Degree-conditioned Distance。

## C3. 长距离引用分布

重点检查：

- 128 Token以上引用比例。
- 256 Token以上引用比例。
- 384 Token以上引用比例。
- 最高引用跨度。
- 不同节点度数下的引用跨度。

本轮不假设TLS一定减少所有长距离引用。

如果边事件之间距离缩短，但节点声明到U/V引用的距离没有改善，应明确区分。

## C4. 局部性与长度混杂

控制：

- 节点数。
- 边数。
- 序列长度。
- 节点度数。
- 组成。
- 晶系。
- 多重边数量。

检查TLS收益是否只是因为某类短序列占比更高。

## C5. 三 Seed 机制复核

结构局部性指标主要由确定性排序决定。

但需要检查训练阶段模型是否真正利用了局部性。

比较：

- 验证NLL。
- 完整边事件准确率。
- U/V端点准确率。
- 长距离引用准确率。
- EOS准确率。
- 结构事件级预测准确率。

统一使用相同的原始验证结构和各自训练排序。

另外使用共同的认证等价视图集合，检查不同排序下的预测分布。

输出：

`reports/P66_locality_mechanism.md`

`reports/P66_reference_distance_analysis.md`

`reports/P66_event_prediction_results.md`

---

# 六、P66-D：C2 兼容性与生成时序审计

这是本轮非常重要的工程问题。

排序改变后，训练序列和生成顺序都发生变化。

必须确认TLS序列能够被原始C2正确生成和评价。

## D1. 原始C2冻结

不修改：

- 动态节点引用。
- 合法端点集合。
- 闭合预算。
- 节点覆盖。
- EOS规则。
- Parser。
- 首EOS截断。
- C2回放。

所有实验臂使用相同C2。

## D2. 训练表示与推理表示

必须明确TLS训练时采用的序列化协议。

推理时模型是否能够自然生成相同协议的序列。

禁止在生成完成后，使用目标晶体完整图重新排列边事件。

禁止使用测试目标图决定生成顺序。

如果TLS排序只在完整真实图上可用，必须在训练时通过合法的自回归表示学习使模型学会该顺序，而不能在测试推理时读取未来结构。

## D3. C2回放

所有生成结果执行冻结C2回放。

记录：

- C2通过率。
- 首个非法位置。
- U端点非法。
- V端点非法。
- 周期标签错误。
- 节点覆盖失败。
- 闭合预算失败。
- EOS失败。

## D4. 排序合法性

特别检查：

同一周期图的不同边顺序是否都符合C2规则。

如果C2只接受某种特定事件顺序，必须明确报告：

- TLS表示覆盖率。
- BFS表示覆盖率。
- 随机排序表示覆盖率。

不能只保留C2通过的排序样本而删除其他样本。

如果TLS必须改变节点编号才能保持合法性，应将节点重编号作为独立适配机制，不能偷偷合并进TLS主实验。

输出：

`reports/P66_C2_compatibility.md`

`reports/P66_generation_order_contract.md`

---

# 七、P66-E：正式端到端生成实验

这是本轮最重要的最终评价。

不能以局部性改善或NLL改善直接宣布TLS成功。

## E1. 训练臂

每个Seed：

- A0：原始排序MLE。
- A1：随机等价排序MLE。
- A2：BFS MLE。
- A3：TLS MLE。

共12个正式训练任务。

## E2. 生成规模

每个训练Seed、每个训练臂：

- C0：500条。
- C2：500条。

正式生成请求总数：

4个训练臂 × 3个Seed × 2种解码 × 500条

即12,000条请求。

如果预算不足：

必须在正式结果揭盲前统一降低至每臂每种解码300条。

不能只降低某个方法的样本量。

优先保证：

A2 BFS和A3 TLS三个完整训练Seed。

## E3. 请求清单

三个Seed可以使用独立的Sampling Seed。

同一个Seed内，四个实验臂共享：

- Request Group。
- 目标属性条件。
- Sampling Seed。
- Temperature。
- Top-k。
- Top-p。
- 最大序列长度。
- C0/C2。
- CIF重构后端。
- CPU Worker数量。

生成前冻结请求Manifest。

## E4. 外部强基线

本轮额外复用已有模型，不重新训练：

1. Frozen MatterGPT + C2。
2. Frozen MatterGPT + Temperature 1.08 + C2。
3. P46 K2 + C2。
4. P48 W3 + C2。

这些是外部训练参考，不是严格等训练预算对照。

优先使用同一请求清单进行重新评价。

如果资源不允许，至少完整保留冻结模型T1.08和K2。

不得将历史不同请求、不同参考库的计数直接与P66新结果作严格统计比较。

## E5. 失败处理

所有失败必须保留：

- 初始生成失败。
- 序列非法。
- C2回放失败。
- CIF重构失败。
- 合理性检查失败。
- StructureMatcher超时。

不得静默删除。

CPU超时使用统一协议。

每个候选独立Worker，允许失败任务回收后继续队列。

---

# 八、P66-F：新颖性参考库与结构去重

沿用P65的来源审计结果。

## F1. 主要参考库

优先构建：

**明确被模型训练或预训练实际接触的结构参考库。**

对每个来源记录：

- 来源数据集。
- Crystal Group。
- 是否进入训练。
- 是否进入验证。
- 是否进入测试。
- 是否进入无标签预训练。
- 是否进入监督微调。
- 是否进入外部参考集合。

不能将所有23,583个结构自动视为训练集结构。

如果部分结构无法确认是否被模型接触：

单独建立完整已审计参考库作为敏感性分析。

## F2. 双参考库评价

同时报告：

1. 相对明确训练暴露参考库的新颖性。
2. 相对完整已审计23,583结构库的新颖性。
3. 相对原1,903结构库的新颖性。

主指标采用严格训练暴露口径。

历史对照使用旧口径仅用于复核。

## F3. 结构等价

使用冻结StructureMatcher和原始周期结构匹配规则。

必须识别：

- 相同SLICES字符串。
- 不同SLICES字符串但周期图等价。
- 节点重新编号。
- 边重排序。
- 周期平移变化。
- 晶胞基底变化。
- 对称等价结构。
- 实际不同晶体结构。

不能把TLS改变边顺序产生的新字符串当成新晶体。

## F4. 去重顺序

所有实验臂统一：

1. 语法解析。
2. C2回放。
3. CIF重构。
4. 合理性过滤。
5. 结构匹配。
6. 训练集匹配。
7. 合理唯一结构统计。
8. 新颖唯一结构统计。

StructureMatcher阈值完全冻结。

不能因为TLS的晶胞或原子排序不同而使用不同的匹配标准。

输出：

`reports/P66_reference_library.md`

`reports/P66_novelty_results.md`

`reports/P66_structure_equivalence.md`

---

# 九、P66-G：主要评价指标

本轮必须将指标分为主要终点、机制指标和护栏。

## G1. 第一主要终点

**C2下训练集外合理唯一结构产出率。**

\[
Y_{\mathrm{novel}}
=
\frac{
N_{\mathrm{reasonable,unique,novel}}
}{
N_{\mathrm{requests}}
}
\]

主要比较：

TLS vs BFS。

这是第二创新点是否成立的核心指标。

## G2. 第二主要终点

C2合理唯一结构产出率：

\[
Y_{\mathrm{unique}}
=
\frac{
N_{\mathrm{reasonable,unique}}
}{
N_{\mathrm{requests}}
}
\]

用于检查新颖性改善是否以合理结构数量下降为代价。

## G3. C0评价

必须报告：

- C0合理率。
- C0合理唯一率。
- C0训练集外合理唯一率。
- C0几何多样性。

C0下降不能隐藏。

如果TLS只改善C2，则准确定位为C2部署条件下的训练表示优化。

## G4. 多样性

复用P30/P62冻结几何指纹：

- 平均两两几何距离。
- 平均最近邻距离。
- 独立角度指纹。
- 结构簇数量。
- 相同组成分层几何多样性。
- 周期图多样性。

必须等样本量比较。

不能将不同请求数量直接计算的平均距离作为主要结论。

## G5. 机制指标

- Event Dependency Distance。
- Node Reference Distance。
- Validation NLL。
- U/V Top-1。
- Complete Edge Exact Match。
- Long-range Reference Accuracy。
- EOS Accuracy。
- C2回放失败率。

这些指标用于解释TLS为何有效或无效。

不能替代端到端生成结果。

## G6. 属性指标

使用P0形成能代理进行探索性评价。

但P65已发现其外部同组成误差较高，因此：

- 不作为主要GO/STOP指标。
- 不将代理命中称为真实形成能命中。
- 报告代理MAE和覆盖率。
- 报告不同组成下的偏差。
- 不依据代理命中单独判断TLS优劣。

本轮不开展DFT。

## G7. 效率

分别报告：

- 排序预处理时间。
- 模型训练时间。
- GPU Active Time。
- Token/s。
- C0/C2推理时间。
- Parser时间。
- CIF重构时间。
- StructureMatcher时间。
- 每分钟合理唯一结构。
- 每GPU小时训练集外合理唯一结构。

TLS排序预处理开销必须纳入端到端成本。

---

# 十、P66-H：统计分析与预注册

正式训练前建立：

`reports/P66_preregistered_analysis.md`

冻结：

- 三个训练Seed。
- 数据Manifest。
- 初始化Checkpoint。
- 排序算法。
- 排序预算。
- 训练更新次数。
- 生成请求。
- Sampling Seed。
- StructureMatcher阈值。
- 新颖性参考库。
- 主要终点。
- 护栏。
- 统计方法。

保存预注册文件SHA256。

## H1. 主要比较

TLS vs BFS。

不能以TLS优于原始排序作为第二创新点成立的充分条件。

## H2. 实际意义门槛

建议：

TLS相对BFS的C2训练集外合理唯一率平均提高至少3个百分点。

同时：

- 三个训练Seed方向一致。
- 请求组配对统计支持正向收益。
- 不出现某个Seed严重退化。
- 合理率下降不超过2个百分点。
- 主要几何多样性至少保留BFS的95%。

正式测试前冻结具体判定规则。

## H3. 统计方法

必须区分：

- 每个Seed独立生成结果。
- Seed内Request Group配对差值。
- 三Seed平均差值。
- Seed间标准差。

每次Bootstrap必须重新执行：

- 请求组抽样。
- 结构集合去重。
- 新颖性判断。
- 合理唯一结构计数。
- 多样性计算。

不能直接对最终唯一结构数量进行普通独立样本Bootstrap。

三Seed数量仍然较少。

应同时提供：

1. 三个Seed各自的结果。
2. 三Seed平均差值。
3. Seed间变异。
4. Seed内请求组区间。
5. 训练Seed层面的保守区间。
6. 无放回子采样敏感性分析。

不能把3×500条请求直接视为1,500个独立训练Seed。

## H4. 多重比较

主要比较只有：

TLS vs BFS。

其他比较：

- TLS vs 随机排序。
- TLS vs 原始排序。
- TLS vs K2。
- TLS vs Frozen T1.08。

属于次要或外部参考比较。

提前确定多重比较处理方法。

不能事后选择最有利的对照。

---

# 十一、P66-I：GO / CONDITIONAL GO / STOP

## GO

必须同时满足：

1. TLS结构等价验证通过。
2. 三个训练Seed完整完成。
3. TLS局部性指标优于BFS。
4. TLS C2新颖唯一产出率平均至少提高3 pp。
5. 三个Seed方向一致。
6. 请求组统计支持正向收益。
7. 合理率护栏通过。
8. 几何多样性护栏通过。
9. C0没有被隐藏的严重退化。
10. 计算成本可接受。
11. 没有依赖目标完整图的信息泄漏。
12. 相对已审计训练暴露库的新颖性仍然成立。

GO只代表允许进入下一阶段更严格的独立确认或论文消融。

不直接代表第二创新点已经成立。

## CONDITIONAL GO

以下情况：

- TLS三Seed方向一致。
- 局部性机制通过。
- C2生成点估计为正。
- 但统计区间跨零或效应低于3 pp。

允许一次明确的独立复核。

不允许继续无期限修改排序算法。

## STOP

以下情况：

- TLS不优于BFS。
- TLS局部性改善没有迁移到模型预测。
- TLS预测改善没有迁移到结构生成。
- 新颖性收益来自字符串差异。
- 几何多样性明显下降。
- C0严重退化。
- 排序开销抵消训练或推理收益。

停止当前TLS配置。

保留完整实验和阴性结果。

---

# 十二、P66-J：资源配置

服务器：

`compute-2`

允许使用：

**物理GPU 0、GPU 5。**

允许共享。

不得：

- 独占GPU。
- 终止其他任务。
- 修改其他任务配置。
- 使用其他物理GPU。

## J1. 启动检查

```bash
nvidia-smi
nvidia-smi -L
nvidia-smi pmon -c 1
lscpu
free -h
df -h
```

记录：

- 物理GPU映射。
- 现有任务。
- 可用显存。
- CPU资源。
- 内存。
- 磁盘空间。

## J2. 调度建议

资源允许时：

GPU0：

- Seed201。
- Seed203。

GPU5：

- Seed202。
- 对应的生成与评价任务。

具体根据实际空闲资源动态排队。

允许顺序执行。

不影响其他任务。

尽可能保持指定GPU有任务运行。

## J3. GPU预算

建议总预算上限：

**4 GPU·h。**

包括：

- 四臂×三Seed训练。
- Checkpoint评价。
- C0/C2生成。
- 外部参考模型补测。
- 必要Logits诊断。

P62历史六臂共消耗0.548 GPU·h，但不能直接据此保证P66也能在相同时间内完成。

先做真实Benchmark。

如果预算不足：

在正式结果揭盲前，将每臂生成规模统一降至300条。

优先保证三个训练Seed和TLS/BFS完整比较。

不能只降低TLS或BFS的请求数量。

如果无法在预算内完成有意义的实验，报告资源限制或INCONCLUSIVE。

## J4. CPU超时

沿用P65/P64已审计的CPU重构超时协议。

必须：

- 单结构独立Worker。
- 固定超时。
- 自动回收。
- 断点续传。
- 超时计入失败分母。
- 所有实验臂使用相同规则。

不能因为单个结构重构阻塞整个实验队列。

---

# 十三、P66-K：正式执行顺序

第一阶段：

读取P62 TLS源代码和P65新颖性参考库。

第二阶段：

冻结TLS、BFS、随机排序和原始排序算法。

第三阶段：

验证所有排序结果的周期图等价。

第四阶段：

冻结三个训练Seed及数据Manifest。

第五阶段：

冻结训练配置、预算和预注册统计规则。

第六阶段：

运行三个Seed的四臂训练。

第七阶段：

完成训练中间Checkpoint诊断。

第八阶段：

冻结Step2000模型。

第九阶段：

执行C0/C2正式生成。

第十阶段：

评价Frozen T1.08和K2强基线。

第十一阶段：

完成CIF重构、结构去重和新颖性分析。

第十二阶段：

完成局部性、结构预测、合理率和多样性分析。

第十三阶段：

完成等训练预算和端到端成本比较。

第十四阶段：

完成三Seed统计分析。

第十五阶段：

完成论文创新性审计。

第十六阶段：

给出GO / CONDITIONAL GO / STOP。

不要只输出计划。

工程正确性通过后必须实际训练和生成。

---

# 十四、交付物

新建：

`experiments/P66_tls_multiseed_replication/`

P14—P65历史文件全部只读。

建议目录：

```text
P66_tls_multiseed_replication/
├── README.md
├── source_audit/
├── manifests/
├── serialization/
├── configs/
├── checkpoints/
├── generation/
├── reconstruction/
├── metrics/
├── figures/
├── logs/
├── reports/
└── SHA256SUMS
```

必须生成：

1. `reports/P66_TLS_source_reconstruction.md`
2. `reports/P66_TLS_algorithm_freeze.md`
3. `reports/P66_graph_equivalence_contract.md`
4. `reports/P66_seed_manifest.md`
5. `reports/P66_training_configuration.md`
6. `reports/P66_equal_exposure_protocol.md`
7. `reports/P66_locality_mechanism.md`
8. `reports/P66_reference_distance_analysis.md`
9. `reports/P66_event_prediction_results.md`
10. `reports/P66_C2_compatibility.md`
11. `reports/P66_generation_order_contract.md`
12. `reports/P66_reference_library.md`
13. `reports/P66_novelty_results.md`
14. `reports/P66_structure_equivalence.md`
15. `reports/P66_training_results.md`
16. `reports/P66_generation_results.md`
17. `reports/P66_per_seed_results.md`
18. `reports/P66_multiseed_summary.md`
19. `reports/P66_diversity_analysis.md`
20. `reports/P66_quality_analysis.md`
21. `reports/P66_property_control.md`
22. `reports/P66_compute_efficiency.md`
23. `reports/P66_preregistered_analysis.md`
24. `reports/P66_novelty_boundary.md`
25. `reports/P66_final_decision.md`
26. `reports/P66_experiment_summary.csv`

保存：

- TLS源码版本。
- BFS源码版本。
- 随机排序配置。
- 排序前后完整Token。
- 周期图等价映射。
- Event Dependency Graph。
- 局部性目标值。
- 三Seed训练配置。
- 初始化Checkpoint SHA256。
- 训练Batch Manifest。
- 三Seed Checkpoint。
- 中间训练日志。
- 生成请求。
- C0/C2 Token。
- CIF。
- C2回放记录。
- StructureMatcher。
- 新颖性参考库Manifest。
- 几何指纹。
- 属性代理结果。
- GPU/CPU时间。
- 所有失败和超时。
- 统计脚本。
- 输入输出SHA256。

---

# 十五、最终必须提供的结果表

## 表一：局部性改善

| 指标 | 原始排序 | 随机排序 | BFS | TLS |
|---|---:|---:|---:|---:|
| 平均事件距离 | | | | |
| 95%事件距离 | | | | |
| 最大事件距离 | | | | |
| Token引用距离 | | | | |
| 图带宽 | | | | |
| 128 Token以上引用比例 | | | | |
| 256 Token以上引用比例 | | | | |

## 表二：三个Seed的主要生成结果

| 方法 | Seed201 | Seed202 | Seed203 | Mean | SD |
|---|---:|---:|---:|---:|---:|
| 原始排序 | | | | | |
| 随机排序 | | | | | |
| BFS | | | | | |
| TLS | | | | | |

指标为C2训练集外合理唯一结构率。

## 表三：TLS相对BFS的核心差异

| 指标 | Seed201 | Seed202 | Seed203 | 平均差值 | 判定 |
|---|---:|---:|---:|---:|---|
| C2库外合理唯一率 | | | | | |
| C2合理唯一率 | | | | | |
| C2合理率 | | | | | |
| 几何多样性 | | | | | |
| C0库外合理唯一率 | | | | | |
| C0合理率 | | | | | |
| C2重构成功率 | | | | | |
| 生成吞吐 | | | | | |

## 表四：外部强基线

| 方法 | C0库外合理唯一率 | C2库外合理唯一率 | 几何距离 | 属性代理MAE | 吞吐 |
|---|---:|---:|---:|---:|---:|
| Frozen | | | | | |
| Frozen T1.08 | | | | | |
| K2 | | | | | |
| W3 | | | | | |
| BFS | | | | | |
| TLS | | | | | |

## 表五：训练和计算成本

| 方法 | Seed | Updates | Token Exposure | GPU Hours | 排序预处理时间 | 生成耗时 |
|---|---|---:|---:|---:|---:|---:|
| 原始排序 | | | | | | |
| 随机排序 | | | | | | |
| BFS | | | | | | |
| TLS | | | | | | |

---

# 十六、最终必须回答的问题

1. P62 TLS源码能否完整复现？
2. P62 TLS的排序目标是否确实降低事件距离？
3. TLS是否优于BFS？
4. TLS是否优于随机等价排序？
5. 是否降低节点引用距离？
6. 是否改善128 Token以上的长距离引用？
7. 局部性改善是否能够迁移到验证NLL？
8. 是否提高完整边事件预测准确率？
9. 是否提高U/V端点预测准确率？
10. 是否改善自由生成？
11. 是否改善C2合理唯一率？
12. 是否提高训练集外合理唯一结构产出？
13. 三个训练Seed是否方向一致？
14. 是否存在某个Seed明显退化？
15. C0是否发生退化？
16. 是否损害几何多样性？
17. 是否只是改变SLICES字符串而没有改变晶体结构？
18. 新颖性在23,583扩展参考库下是否仍然成立？
19. 是否超过Frozen MatterGPT T1.08？
20. 是否超过K2强训练参考？
21. TLS排序预处理是否抵消训练或推理效率？
22. 是否具有独立于普通BFS的算法贡献？
23. 是否值得进入下一阶段正式论文消融？
24. 是否具备成为硕士论文第二核心算法的条件？

---

# 十七、严格执行纪律

1. P14—P65历史文件只读。
2. 不覆盖P62 TLS原始源码。
3. 不修改原始MatterGPT Backbone。
4. 不修改Tokenizer。
5. 不修改C0。
6. 不修改C2。
7. 不修改K2。
8. 不修改W3。
9. 不修改StructureMatcher阈值。
10. 不新增材料数据库。
11. 不开展DFT。
12. 不使用测试CIF决定排序。
13. 不使用目标完整图辅助推理。
14. 不丢失周期平移标签。
15. 不将字符串变化计为结构新颖性。
16. 不将排序目标下降等同于生成收益。
17. 不将NLL改善等同于生成收益。
18. 不只与原始排序比较，必须保留BFS。
19. 不将23,583个结构全部自动视为训练暴露结构。
20. 不将P0代理命中称为真实形成能命中。
21. 不删除失败请求。
22. 不将请求级区间当成训练Seed区间。
23. 不因为某个Seed失败而只报告其他两个。
24. 不超过冻结GPU预算。
25. 不终止其他GPU任务。
26. 不为了获得GO而修改预注册门槛。
27. 所有失败和阴性结果完整归档。
28. 所有交付物完成SHA256核验。

---

# 十八、最终论文定位

第一核心算法候选：

**C2：动态端点引用与闭合预算约束解码。**

主要解决：

- SLICES自回归生成合法性。
- 动态节点引用。
- 结构闭合。
- CIF重构成功率。

第二核心算法候选：

**TLS：拓扑感知局部性保持序列化。**

主要解决：

- 周期图线性化的结构信息分散问题。
- Transformer对相关结构事件的学习难度。
- 长距离节点引用和结构关系建模。

强训练参考：

**K2 Parallel MTP。**

本阶段必须证明TLS在相同训练预算下优于简单BFS，而不仅仅优于原始序列化。

如果TLS通过三个独立训练Seed的验证，就进入下一阶段正式论文消融。

如果TLS不优于BFS，保留其完整阴性结果，不再无限修改局部性目标。

现在开始执行P66。

使用compute-2物理GPU 0、5共享模式。

先恢复P62原始TLS实现和P65新颖性参考库，再冻结三个训练Seed和实验协议。

完成结构等价及工程正确性检查后，直接进行三Seed训练、C0/C2端到端生成和完整结构评价。

不要只输出计划。

不要只做CPU探针。

本轮真正的研究目标是确认TLS能否成为第二个具有独立生成收益、可复现、可解释的计算机算法创新点。