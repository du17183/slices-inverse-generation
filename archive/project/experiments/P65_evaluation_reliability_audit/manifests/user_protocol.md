# P65：属性代理可靠性、新颖性基准覆盖与生成收益归因审计
# Evaluation Reliability and Generation Effect Attribution for MatterGPT-SLICES

## 一、研究目标

项目目录：

`@PROJECT_ROOT@`

毕业论文：

《基于深度学习的材料逆向生成》

当前研究状态：

- 第一核心算法候选：C2 动态端点引用与闭合预算约束解码。
- 强训练基线：K2 Parallel MTP。
- 辅助训练对照：W3。
- 第二核心算法：尚未确定。
- TLS：P62 单 Seed GO，保留独立复验资格。
- EML：P63 STOP。
- WiSE-FT：P64 CONDITIONAL GO，仅允许独立复核评价可靠性和效应。
- 分层权重融合：未获准入。

本阶段不再探索新网络架构。

不启动 L2-SP。

不启动 Conditional VAE。

不启动 TLS 三 Seed 训练。

不启动 EML+K2。

本阶段的任务是独立审计 P64 的评价体系和实验归因，确认目前观察到的生成收益是否具有可靠的科学依据。

核心问题：

**目前评价模型是否能够真正识别目标属性？训练集外合理唯一结构是否真正具有新颖性？微调、权重融合和 Temperature 调整分别改变了什么？**

本轮严格 CPU Only。

不进行神经网络训练。

不进行 GPU Forward。

不开展新结构生成。

不开展 DFT。

不修改 P64 历史结果。

---

# 二、历史实验审计

首先读取：

`experiments/P64_distribution_preserving_finetuning/`

重点文件：

- `reports/P64_final_decision.md`
- `reports/P64_experiment_summary.csv`
- `reports/P64_property_control.md`
- `reports/P64_novelty_diversity_analysis.md`
- `reports/P64_checkpoint_trajectory.md`
- `reports/P64_probability_distribution_shift.md`
- `reports/P64_wiseft_development_results.md`
- `reports/P64_temperature_control.md`
- `reports/P64_pareto_frontier.md`
- `reports/P64_preregistered_analysis.md`

同时复核：

- P26 数据集与标签来源。
- P30 C2 评价协议。
- P42 形成能标签可靠性。
- P46 K2 三 Seed 结果。
- P62 新颖性和结构去重协议。
- P63 1,903 个新颖性参考结构的来源。

## 2.1 P64 正式结果

三个训练 Seed，每臂每种解码各500条请求。

| 方法 | C0 库外合理唯一 | C2 库外合理唯一 | C2 有效命中 | C2 联合产出 |
|---|---:|---:|---:|---:|
| 冻结 MatterGPT | 47.40% | 88.00% | 27.13% | 24.60% |
| 原序 MLE | 39.20% | 73.07% | 38.53% | 23.67% |
| K2 Step2000 | 37.80% | 86.13% | 34.93% | 27.27% |
| K2 Step1000 | 36.27% | 89.20% | 29.67% | 26.00% |
| Frozen T=1.08 | 47.07% | 90.60% | 25.60% | 24.07% |
| WiSE-FT K2 α=0.25 | 45.73% | 88.87% | 28.00% | 24.87% |

必须核实以上数字对应的原始请求、结构文件、属性预测和去重记录。

不能只复用最终 CSV 而不检查底层数据。

## 2.2 本阶段需要特别澄清的结论

P64 目前不能说明：

- 冻结 MatterGPT 的属性条件响应能力一定弱于微调模型。
- K2 一定存在灾难性遗忘。
- Temperature 1.08 真正提高了材料新颖性。
- WiSE-FT 的代理 MAE 改善意味着真实 DFT 能量改善。
- 1,903 个参考结构能够覆盖 MatterGPT 的全部预训练语料。

这些都是本轮需要核实的问题。

输出：

`reports/P65_historical_result_audit.md`

`reports/P65_evidence_boundary.md`

---

# 三、P65-A：P0 形成能代理模型可靠性审计

这是本轮第一优先级。

因为 P64 的目标属性命中率、联合产出率和形成能 MAE 都依赖 P0。

如果 P0 主要依靠元素组成预测形成能，那么所谓逆向生成收益可能只是组成分布发生了变化，而不是模型学会了生成具有目标形成能的结构。

## A1. 核查 P0 模型

从历史源码中找到 P0 的：

- 模型架构。
- Checkpoint。
- 训练数据。
- 验证数据。
- 测试数据。
- 特征构造。
- 形成能标签。
- 归一化方法。
- 原子数处理。
- 元素嵌入。
- 结构图输入。
- 训练损失。
- 模型适用范围。

必须回答：

1. P0 是否真正使用晶体几何信息？
2. 是否主要利用元素组成？
3. 是否使用节点和周期边？
4. 是否使用晶格参数？
5. 是否使用原子坐标？
6. 是否具有空间群或配位信息？
7. 是否能够区分同组成的不同晶体？
8. 是否存在训练和测试结构重叠？
9. 是否存在不同计算口径形成能混用？
10. 是否存在结构快照重复造成的泄漏？

如果 P0 实际只是组成模型，必须明确标记为组成条件代理，不能继续称为完整结构形成能代理。

输出：

`reports/P65_P0_architecture_audit.md`

## A2. 标签来源与计算口径

逐项核查形成能来源：

- 原始数据库。
- 计算任务 ID。
- 计算程序。
- 泛函。
- 赝势。
- 修正项。
- 参考元素能。
- 每原子归一化。
- 晶胞规模。
- 数据快照版本。

不同计算口径的形成能不能直接混合。

对不能核实来源的样本标记为不可靠。

不得将不同结构优化阶段的形成能直接视为可比标签。

结合 P42 的历史结论，重点核查同组成不同结构是否使用一致计算口径。

输出：

`reports/P65_formation_energy_provenance.md`

## A3. 独立留出集性能

在已有真实形成能标签中，寻找与 P0 训练结构严格隔离的留出样本。

必须按 Crystal Group 隔离。

检查：

- 完整结构重复。
- SLICES 等价表示。
- CIF 不同序列化。
- 晶胞基底变化。
- 对称等价结构。
- 相同组成不同结构。

使用冻结 P0 预测。

计算：

- MAE。
- RMSE。
- R²。
- Spearman 相关。
- Pearson 相关。
- 分位数误差。
- 预测偏差。
- 校准误差。

同时报告：

- 全部留出结构。
- 训练集内化学体系。
- 未见化学体系。
- 常见元素。
- 稀有元素。
- 不同晶系。
- 不同结构规模。
- 不同形成能区间。

不能通过随机划分结构制造过于乐观的性能。

## A4. 组成捷径基线

必须构建或复用一个 CPU 可运行的组成基线。

至少比较：

B0：仅元素组成。

B1：元素组成 + 原子比例。

B2：冻结 P0 完整输入特征。

B3：可用的最近邻或训练集同组成均值基线。

优先使用已有冻结模型或轻量 CPU 方法。

不训练新的神经网络代理。

比较：

\[
\Delta_{\mathrm{structure}}
=
MAE_{\mathrm{composition}}
-
MAE_{\mathrm{P0}}
\]

如果 P0 相对组成基线的误差改善非常有限，则不能把 P0 的结构属性预测解释为可靠的几何敏感评价。

特别研究：

在固定组成下，P0 是否能够区分不同结构的形成能排序。

## A5. 同组成结构排序能力

这是 P0 是否真正理解结构信息的关键。

在存在同组成多个结构的组内，计算：

- 成对形成能排序准确率。
- Kendall Tau。
- Spearman。
- 组内 MAE。
- 组内能量差预测。
- 不同结构指纹与预测能量的关系。

如果样本量不足，明确报告统计功效不足。

不能因为组成模型在总体数据上的 R² 较高，就认定它能够识别同组成结构的能量差异。

## A6. 代理误差与目标命中可靠性

P64 使用固定目标形成能窗口。

本轮检查：

1. P0 预测值是否具有足够精度？
2. 目标窗口宽度是否小于或接近代理模型误差？
3. 目标命中是否对阈值变化非常敏感？
4. 预测接近窗口边界的结构是否大量发生分类翻转？
5. 不同化学体系是否具有系统偏差？

计算：

- 预测命中率。
- 真实标签命中率（仅对有独立真实标签的留出结构）。
- Precision。
- Recall。
- F1。
- Brier Score（若具有可定义的概率输出）。
- 阈值敏感性。
- 不同窗口宽度下的命中稳定性。

如果 P0 无法可靠区分窗口内外结构，必须将 P64 的属性收益定位为代理模型上的现象，而不是已证明的真实逆向生成收益。

输出：

`reports/P65_P0_holdout_performance.md`

`reports/P65_composition_shortcut_analysis.md`

`reports/P65_same_composition_ranking.md`

`reports/P65_proxy_target_hit_reliability.md`

---

# 四、P65-B：1,903 个新颖性参考结构覆盖审计

这是第二优先级。

P63/P64 使用1,903个已审计结构作为训练集外参考库。

必须确认：

**模型实际接触过的训练结构，是否都被纳入新颖性参考库？**

## B1. 参考库组成

读取1,903个参考结构的 Manifest。

统计来源：

- MatterGPT 监督训练结构。
- P26 训练结构。
- P27 无标签训练结构。
- P29 等价视图来源。
- P60 MDLM 无标签训练结构。
- P60 条件微调结构。
- P63 各实验训练结构。
- 其他可核实的历史训练结构。

每个来源单独报告数量和交集。

不能简单将各数据集数量相加。

必须进行结构级去重。

## B2. 模型实际接触范围

分别检查：

- 冻结 MatterGPT 的已知训练语料。
- K2 MTP 的训练数据。
- EML 的训练数据。
- MDLM 的训练数据。
- 条件微调数据。
- 其他外部预训练结构。

如果原始 MatterGPT 预训练语料无法获取：

明确标记 UNKNOWN。

不得声称1,903个结构覆盖 MatterGPT 全部预训练语料。

## B3. 参考库覆盖率

计算：

\[
Coverage=
\frac{
N_{\mathrm{audited\ known\ training\ structures}}
}{
N_{\mathrm{all\ recoverable\ training\ structures}}
}
\]

分别对每种模型报告。

如果无法得到分母，报告可核实来源的覆盖率下界，不得伪造完整覆盖率。

## B4. 新颖性定义

重新核查：

- 字符串精确重复。
- SLICES 等价表示。
- 节点重新编号。
- 边重排序。
- 周期平移变化。
- CIF 晶胞基底变化。
- 对称等价结构。
- StructureMatcher 等价结构。

必须使用 P30/P63 已冻结的主要 StructureMatcher 阈值。

不能修改阈值提高某个模型的新颖性。

可以增加阈值敏感性分析，但不改变主指标。

## B5. 新颖性重新计算

对 P64 的全部正式结构重新计算：

- 相对1,903个参考结构的新颖性。
- 相对可恢复完整训练参考库的新颖性。
- 相对监督训练结构的新颖性。
- 相对无标签训练结构的新颖性。
- 相对所有可核实训练结构的新颖性。

明确区分：

- 已知库外。
- 已知训练库外。
- 相对完整训练语料未知。

输出：

`reports/P65_reference_library_audit.md`

`reports/P65_training_exposure_coverage.md`

`reports/P65_novelty_definition_audit.md`

`reports/P65_novelty_recalculation.md`

---

# 五、P65-C：Temperature 1.08 的收益归因

P64 中冻结 MatterGPT + Temperature 1.08 的 C2 库外合理唯一率达到90.60%。

高于：

- 冻结模型原始温度88.00%。
- WiSE-FT 88.87%。
- K2 Step2000 86.13%。

这可能是采样分布变化，而不是模型本身学习能力变化。

必须独立分析。

## C1. 温度变化的概率影响

在相同模型、相同 Prefix 上，检查不同 Temperature：

\[
p_T(x_i|s_{<i})
=
\frac{
p(x_i|s_{<i})^{1/T}
}{
\sum_jp(x_j|s_{<i})^{1/T}
}
\]

分析：

- Token Entropy。
- Top-1 Probability。
- U/V 端点分布。
- 周期标签分布。
- EOS Probability。
- 序列长度。
- Top-k/Top-p 交互。

## C2. 新颖性变化

核查：

Temperature 1.08 是否只是减少高概率重复结构，增加低概率候选覆盖？

分别分析：

- 合理率。
- 合理唯一率。
- 训练集匹配率。
- 训练集外唯一率。
- 组成分布。
- 几何多样性。
- 形成能代理误差。

## C3. Temperature 与 WiSE-FT 的独立效应

建立以下二维对照：

| 模型 | 原始温度 | T=1.08 |
|---|---|---|
| Frozen MatterGPT | 已有 | 已有 |
| K2 | 尽可能复用历史输出 | 条件审计 |
| WiSE-FT | 已有 | 条件审计 |

如果 P64 缺少相应输出：

不得伪造结果。

本轮不进行 GPU 新生成。

只复核现有数据和固定 Prefix 的概率分布。

## C4. 温度与属性控制

研究 Temperature 1.08 是否：

- 提高新颖唯一结构数量。
- 降低目标属性有效命中率。
- 改变组成分布。
- 改变不同目标形成能之间的响应差异。

特别比较：

90.60%的新颖唯一率和24.07%的联合产出。

不能只看新颖性最高就认定 Temperature 1.08 是最好的逆向生成设置。

输出：

`reports/P65_temperature_effect_attribution.md`

---

# 六、P65-D：K2 的组成偏差与属性控制审计

P64 中 K2 的 C2 联合产出为27.27%，高于其他方法。

但需要确认它是否真正学会了形成能条件控制。

## D1. 组成分布

统计各方法生成结构的：

- 元素种类。
- 元素频率。
- 元素数量。
- 化学计量比。
- 化学式分布。
- 常见组成占比。
- 训练集高频组成占比。
- 训练集外组成比例。

按不同目标形成能条件分层。

## D2. 条件响应

对于相同目标请求组，比较：

\[
E_{\mathrm{proxy}}(G)
\quad \text{与} \quad
E_{\mathrm{target}}
\]

计算：

- Spearman 相关。
- Pearson 相关。
- 目标变化的响应斜率。
- 不同目标区间命中率。
- 条件变化后的组成变化。
- 相同组成下的结构变化。

如果模型仅仅通过改变组成来改变代理形成能，必须明确说明。

## D3. 组成捷径排除

比较：

1. 完整 P0。
2. 组成基线。
3. 同组成结构比较。
4. 组成匹配后的目标属性命中。

对不同方法进行组成分层。

在共同组成覆盖范围内重新评价。

如果 K2 的命中优势在组成匹配后消失，说明其收益可能主要来自组成选择，而不是结构级属性控制。

## D4. 训练结构记忆

检查：

- 训练集结构复现。
- 近重复结构。
- 训练集高频组成。
- 特定元素组合集中。
- 相同结构不同序列化。
- 不同结构同组成。

区分：

结构记忆。

组成偏好。

属性条件响应。

不能将三者混为一个结论。

输出：

`reports/P65_K2_composition_bias.md`

`reports/P65_conditional_generation_audit.md`

`reports/P65_composition_matched_analysis.md`

---

# 七、P65-E：WiSE-FT 的独立效应复核

P64 已经证明 WiSE-FT 在工程上能够正确插值，并完成两端 Logits 校验。

本轮不重复验证代码。

重点分析其收益是否真正来自权重融合。

## E1. 主要对照

- Frozen MatterGPT。
- Frozen MatterGPT + Temperature 1.08。
- K2 Step2000。
- K2 Step1000。
- WiSE-FT K2 α=0.25。

## E2. 指标

- C0 库外合理唯一率。
- C2 库外合理唯一率。
- C2 有效属性命中率。
- C2 新颖唯一属性命中产出率。
- 几何距离。
- 代理 MAE。
- 组成匹配后的命中率。
- 训练结构匹配率。

## E3. 关键问题

1. WiSE-FT 是否优于 Frozen + Temperature 1.08？
2. WiSE-FT 是否优于 K2 Early Stopping？
3. WiSE-FT 是否提高属性命中？
4. WiSE-FT 是否只是把微调模型恢复到冻结模型附近？
5. WiSE-FT 是否具有稳定的 Pareto 优势？
6. 是否存在独立于 Temperature 的效果？

如果 P64 现有结果已经足够，不增加新生成。

如果缺少对照，明确标记证据不足。

本轮禁止重新生成结构补齐对照。

输出：

`reports/P65_wiseft_effect_audit.md`

---

# 八、P65-F：统一评价体系与效应归因

重新建立统一的指标字典。

## F1. 结构合理性

- Syntax Validity。
- Parser Success。
- C2 Replay Success。
- CIF Reconstruction Success。
- Reasonable Rate。
- Reasonable Unique Rate。

## F2. 新颖性

- Reference-library Novelty。
- Training-set-excluded Novelty。
- Novel Unique Yield。
- Composition Novelty。
- Periodic Graph Novelty。

必须区分结构新颖性与组成新颖性。

## F3. 多样性

- Geometry Diversity。
- Nearest-neighbor Distance。
- Independent Angular Fingerprint。
- Structure Cluster Count。
- Composition Diversity。

## F4. 逆向生成

- Proxy Target Hit Rate。
- Joint Novel Unique Target-Hit Yield。
- Target Response Correlation。
- Composition-controlled Target Response。

## F5. 效率

- GPU Inference Time。
- CPU Reconstruction Time。
- StructureMatcher Time。
- Reasonable Unique Structures / Minute。
- Novel Unique Structures / GPU Hour。

## F6. 统一主要指标

本轮建议同时保留两个主要指标：

第一：

\[
Y_{\mathrm{novel}}
=
\frac{N_{\mathrm{reasonable,unique,novel}}}
{N_{\mathrm{requests}}}
\]

第二：

\[
Y_{\mathrm{joint}}
=
\frac{
N_{\mathrm{reasonable,unique,novel,target-hit}}
}{
N_{\mathrm{requests}}
}
\]

其中第二项必须注明：

Target Hit 使用 P0 代理评价，不能称为真实 DFT 命中。

如果 P0 可靠性不通过，则第二项只能作为代理条件命中指标。

不得将两个主要指标简单平均成一个未经验证的综合分数。

---

# 九、P65-G：统计可靠性

必须复核 P64 已经完成的统计。

## G1. 配对关系

同一 Seed、同一 Request Group 下进行配对。

检查：

- Request ID。
- Sampling Seed。
- Target Condition。
- 初始模型。
- 结构结果。
- 失败状态。
- 去重关系。

## G2. 集合级去重

重新计算唯一结构数量。

Bootstrap 必须重新执行：

- Request Group 抽样。
- 结构集合构建。
- 结构匹配。
- 合理唯一结构统计。
- 新颖唯一结构统计。
- 联合产出统计。

不能直接对最终计数进行普通 Bootstrap。

## G3. 多重比较

明确 P64 主要终点和次要终点。

不事后选择最有利的比较。

同时报告：

- 原始差值。
- 配对区间。
- 请求组区间。
- Seed 间差异。
- 敏感性分析。

## G4. 效应与不确定性

明确区分：

- 统计显著。
- 实际意义。
- 跨 Seed 稳定性。
- 代理评价可靠性。
- 训练集外新颖性覆盖。

不能将统计显著直接等同于科学贡献。

输出：

`reports/P65_statistical_reaudit.md`

`reports/P65_effect_size_analysis.md`

---

# 十、P65-H：研究路线重新排序

完成前述审计后，再决定后续创新方向。

候选：

## H1. Conditional Transformer VAE

研究条件属性与结构潜变量解耦。

如果 P0 属性代理不可靠，不允许以其代理命中改善作为主要放行依据。

## H2. TLS 三 Seed 复验

P62 已有：

- TLS：392/500。
- BFS：377/500。
- 多视图 MLE：371/500。

TLS 相对 BFS 的区间包含零。

因此必须保留 BFS 作为最重要的专项基线。

如果 P65 发现属性评价可靠性不足，优先将 TLS 作为不依赖属性代理的第二算法候选。

## H3. 分布保持式训练

P64 WiSE-FT 尚未证明独立算法收益。

只有当微调退化的因果机制进一步得到支持，才考虑 L2-SP、Replay 或分层正则化。

## H4. EML

P63 已 STOP。

本轮不重新启动 EML。

不能因为 P64 的其他方法也未通过，就重新包装 EML。

## H5. 最终排序规则

优先选择：

1. 已有真实端到端生成收益。
2. 有成熟开源算法。
3. 与历史失败机制不同。
4. 具有明确计算机算法创新空间。
5. 能够使用现有数据复现。
6. 不依赖不可靠的属性代理。
7. 能够通过公平强基线验证。

输出：

`reports/P65_next_research_ranking.md`

`reports/P65_research_decision.md`

---

# 十一、资源纪律

服务器：

`compute-2`

本阶段严格 CPU Only。

GPU 使用：

**0 GPU·h。**

禁止：

- CUDA。
- GPU Forward。
- GPU Backward。
- 神经网络训练。
- 新结构生成。
- DFT。
- 修改历史 Checkpoint。

允许：

- CPU 读取。
- CSV/JSON 分析。
- 历史结构去重。
- CIF 读取。
- StructureMatcher。
- P0 冻结模型 CPU 推理（如果已有 CPU 接口且不会修改权重）。
- 统计重算。
- 轻量传统基线计算。
- SHA256 核验。

P64 正式请求和历史输出全部只读。

如果某个结论必须通过新 GPU 生成才能验证：

标记为 NOT VERIFIED。

不要擅自扩大实验范围。

---

# 十二、交付目录

新建：

`experiments/P65_evaluation_reliability_audit/`

如果同名目录已经存在，不得覆盖。

建议目录：

```text
P65_evaluation_reliability_audit/
├── README.md
├── manifests/
├── source_audit/
├── p0_validation/
├── reference_library/
├── temperature_analysis/
├── composition_analysis/
├── wiseft_analysis/
├── statistics/
├── logs/
├── figures/
├── reports/
└── SHA256SUMS
```

必须生成：

1. `reports/P65_historical_result_audit.md`
2. `reports/P65_evidence_boundary.md`
3. `reports/P65_P0_architecture_audit.md`
4. `reports/P65_formation_energy_provenance.md`
5. `reports/P65_P0_holdout_performance.md`
6. `reports/P65_composition_shortcut_analysis.md`
7. `reports/P65_same_composition_ranking.md`
8. `reports/P65_proxy_target_hit_reliability.md`
9. `reports/P65_reference_library_audit.md`
10. `reports/P65_training_exposure_coverage.md`
11. `reports/P65_novelty_definition_audit.md`
12. `reports/P65_novelty_recalculation.md`
13. `reports/P65_temperature_effect_attribution.md`
14. `reports/P65_K2_composition_bias.md`
15. `reports/P65_conditional_generation_audit.md`
16. `reports/P65_composition_matched_analysis.md`
17. `reports/P65_wiseft_effect_audit.md`
18. `reports/P65_statistical_reaudit.md`
19. `reports/P65_effect_size_analysis.md`
20. `reports/P65_next_research_ranking.md`
21. `reports/P65_research_decision.md`
22. `reports/P65_experiment_summary.csv`

保存：

- P0 Checkpoint SHA256。
- P0 训练数据 Manifest。
- P0 验证数据 Manifest。
- 形成能标签来源。
- 参考库 Manifest。
- 模型训练数据来源。
- 结构匹配结果。
- P64 原始请求。
- P64 结构结果。
- P64 属性预测。
- 组成统计。
- Temperature 诊断。
- Bootstrap 结果。
- 全部分析脚本。
- 输入和输出 SHA256。

---

# 十三、最终必须回答的问题

1. P0 是否真正具有结构敏感性？
2. P0 是否主要依赖元素组成？
3. P0 是否能够区分同组成不同结构？
4. P0 在严格未见晶体组上的 MAE 是多少？
5. P0 对不同化学体系的误差是否一致？
6. 形成能标签是否具有统一计算口径？
7. 目标属性窗口是否小于代理误差？
8. P0 的目标命中评价是否可靠？
9. 1,903 个参考结构是否覆盖已知训练结构？
10. MatterGPT 完整预训练语料是否可核实？
11. P64 的库外结构是否可能是训练集结构的等价表示？
12. Temperature 1.08 的新颖性收益是否只是采样熵变化？
13. Temperature 1.08 是否损害属性控制？
14. K2 是否存在组成偏好？
15. K2 的属性命中是否主要来自组成变化？
16. WiSE-FT 是否优于冻结模型 Temperature 1.08？
17. WiSE-FT 是否优于 K2 Early Stopping？
18. WiSE-FT 是否有独立的权重融合收益？
19. P64 的统计区间是否可靠？
20. 目前最有依据的第二创新方向是什么？
21. TLS 是否应当优先进入三 Seed 复验？
22. 是否有足够证据启动 Conditional Transformer VAE？
23. 是否应该重新研究条件属性生成机制？
24. 当前哪些指标已经能够用于正式毕业论文？

---

# 十四、最终决策标准

## 情况一：P0 可靠

如果 P0：

- 在严格留出集表现可靠。
- 同组成结构排序具有有效信号。
- 形成能标签来源一致。
- 目标窗口相对于误差具有合理宽度。

则允许将代理属性命中作为后续算法开发的主要辅助指标。

但最终仍需真实计算或独立权威标签验证。

## 情况二：P0 主要依赖组成

如果 P0：

- 组成基线接近完整模型。
- 同组成结构排序接近随机。
- 目标命中主要通过改变元素比例实现。

则必须降低 P64 属性命中结果的证据等级。

后续不能仅依赖 P0 判断条件生成算法是否有效。

## 情况三：参考库覆盖不足

如果1,903个结构无法覆盖主要训练来源：

重新定义指标：

**相对已审计参考库的新颖唯一结构率。**

不得继续称为相对全部训练集的新颖性。

## 情况四：Temperature 收益可靠

如果 Temperature 1.08 的新颖性收益能够在相同模型和独立请求上复现：

保留为成熟推理基线。

但不能直接将 Temperature 调整称为独立原创算法。

## 情况五：K2 具有组成捷径

如果 K2 的属性命中优势在组成匹配后消失：

重新定位 K2 的属性控制结论。

重点研究结构级条件响应，而不是单纯组成选择。

## 情况六：证据仍不足

如果关键标签、参考库或原始生成记录不完整：

明确标记 INCONCLUSIVE。

不启动新的大型模型训练。

---

# 十五、严格执行纪律

1. P14—P64 历史文件只读。
2. 不修改 P0。
3. 不重新训练属性代理。
4. 不修改 C0/C2。
5. 不修改 StructureMatcher 阈值。
6. 不修改历史形成能标签。
7. 不新增材料数据库。
8. 不开展 DFT。
9. 不训练 MatterGPT。
10. 不训练 Conditional VAE。
11. 不训练 L2-SP。
12. 不训练 TLS。
13. 不启动 EML。
14. 不启动 WiSE-FT 新训练。
15. 不开展新结构生成。
16. 不使用未核实训练数据推断新颖性。
17. 不将组成新颖性等同于结构新颖性。
18. 不将代理形成能等同于 DFT。
19. 不将统计显著等同于算法创新。
20. 不将微调退化直接称为灾难性遗忘。
21. 不将温度变化带来的采样差异称为模型学习。
22. 不删除失败请求。
23. 不使用正式测试结果选择新算法。
24. 不为了得到 GO 修改预注册标准。
25. 不超过0 GPU·h。
26. 所有分析保留原始输入与输出。
27. 所有交付文件通过 SHA256 核验。

---

# 十六、最终研究定位

第一核心算法候选：

**C2 动态端点引用与闭合预算约束解码。**

强训练基线：

**K2 Parallel MTP。**

第二核心算法：

**尚未确定。**

P62 TLS：

保留独立三 Seed 复验资格。

P63 EML：

STOP。

P64 WiSE-FT：

仅作为成熟算法适配和受控消融保留。

本轮的真正目标：

**确认目前的评价指标是否能够可靠地区分模型的结构生成能力、属性控制能力和训练集外新颖性。**

完成审计后，必须给出明确建议：

- 是否优先启动 TLS 三 Seed 复验。
- 是否具备研究 Conditional Transformer VAE 的数据条件。
- 是否应该研究新的条件生成架构。
- 当前哪些指标可以正式用于毕业论文。

不要为了继续做实验而继续做实验。

现在开始执行 P65。

先核查 P0 和1,903个参考结构库，再复算 P64 的 Temperature、K2 和 WiSE-FT 结果，最后给出下一阶段创新方向排序。

本轮 CPU Only，0 GPU·h，不训练、不生成、不开展 DFT。