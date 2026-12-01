# P95：晶体重构成功率与属性条件控制双瓶颈归因研究
# Reconstruction Reliability and Property-Conditioning Bottleneck Attribution

## 一、研究目标

项目目录：

`@PROJECT_ROOT@`

毕业论文：

《基于深度学习的材料逆向生成》

当前第一创新点候选：

C2：Dynamic Endpoint Reference and Closure-Budget Constrained Decoding。

当前训练强基线：

K2：Parallel Multi-Token Prediction。

结构生成增强方法：

PRA：Pointer Reference Attention。

PRA-K2：Pointer Reference Attention + K2。

第二创新点：

尚未确定。

本轮不开展新模型训练，不进行新样本生成，不使用 GPU。

**本轮的核心目标是查清楚当前晶体生成流水线究竟受到什么限制，再决定下一步应该改 Transformer、训练目标，还是三维重构后端。**

重点研究两个瓶颈：

### 瓶颈一：SLICES 到 CIF 的重构成功率

P94 已发现 PRA 的主要收益发生在原生周期图通过后的 CIF 重构阶段。

需要进一步判断：

- PRA 是否真的生成了更适合重构的结构序列？
- 是否只是减少了当前后端不支持的结构类型？
- 是否与断连周期图有关？
- 是否与矩阵维度构造有关？
- 是否与几何初始化和数值优化有关？
- 当前重构后端是否对某些合法 SLICES 存在系统性偏差？

### 瓶颈二：属性条件控制能力

需要判断：

- 模型是否真正利用了形成能条件？
- 结构生成能力提高为什么没有同步带来属性命中？
- ALIGNN 与 P0 的分歧是否影响现有结论？
- 属性控制不足来自数据、模型条件注入、训练目标还是评价器？
- 是否值得进一步修改 Transformer 的条件建模机制？

本轮最终必须选出最值得继续研究的一个或两个方向。

不要求获得 GO。

如果现有证据不能确定根因，必须如实报告 INCONCLUSIVE。

---

# 二、历史实验恢复

首先恢复 P14—P94 的相关历史实验。

重点读取以下实验。

## 2.1 P73：C2 失败机制审计

目录：

`experiments/P73_c2_failure_mechanism_audit/`

重点读取：

- `reports/P73_final_decision.md`
- `reports/P73_per_request_failure_attribution.csv`
- `reports/P73_cpu_verifier_results.md`

历史发现：

C2 的253条未通过请求中：

| 首个失败阶段 | 数量 |
|---|---:|
| 415 Token 位置耗尽，未 EOS | 34 |
| 原生周期图检查拒绝 | 44 |
| CIF 重构异常 | 160 |
| 晶胞塌缩 | 11 |
| 几何规则不通过 | 3 |
| CPU 超时 | 1 |

其中145个通过原生图检查的断连商图全部重构失败。

P73 已指出：

当前后端可能存在连通性假设。

## 2.2 P74：断连图重构审计

目录：

`experiments/P74_disconnected_graph_reconstruction_audit/`

重点读取：

- `reports/P74_final_decision.md`
- `connectivity/disconnected_145.csv`
- 矩阵构造源码。
- GFN-FF 数值异常记录。

历史发现：

- 142个矩阵尺寸异常独立复现。
- 其余3个异常来自 GFN-FF 负值开平方。
- 固定整体原点后，断连图仍有 \(3(k-1)\) 个相对平移自由度。
- 137个图的无限周期提升具有可数无限个连通分量。

不能通过简单补足矩阵尺寸就认定已经解决唯一晶体重构问题。

## 2.3 P75：分量感知重构

目录：

`experiments/P75_component_aware_reconstruction/`

重点读取：

- `reports/P75_final_decision.md`
- `src/component_reconstructor.py`
- 34条 EOS 回放结果。
- 多分量结构参数化结果。
- GFN-FF 数值守卫。

历史发现：

- 145个历史断连图均可返回参数化结构族。
- 固定共同晶胞和分量内部形状后，仍有 \(3(k-1)\) 个相对平移自由度。
- 合成测试表明，补足独立几何约束后可以恢复唯一解。
- 34条 EOS 备选虽然通过 EOS、Parser、C2 和原生图检查，但最终唯一 CIF 和合理晶体尚未完成验证。

特别注意：

这些历史结果属于已知后端问题，不代表 P94 的全部重构失败都来自断连图。

必须重新核查 P92/P93 中的具体失败记录。

## 2.4 P92：PRA 初始实验

目录：

`experiments/P92_structured_transformer_architecture/`

重点读取：

- `reports/P92_final_decision.md`
- `reports/P92_generation_results.md`
- `reports/P92_training_results.md`
- PRA 源码。
- Pointer Distribution。
- 每请求 SLICES/CIF。
- 失败归因记录。

PRA 单 Seed 结果：

| 方法 | 合理唯一率 | 库外合理唯一率 | ALIGNN 联合产出 |
|---|---:|---:|---:|
| MLE | 90.00% | 83.67% | 53.67% |
| K2 | 91.00% | 85.67% | 60.67% |
| PRA | 96.00% | 89.67% | 52.33% |

## 2.5 P93：PRA-K2 三 Seed 实验

目录：

`experiments/P93_pra_k2_synergy_validation/`

重点读取：

- `reports/P93_final_decision.md`
- `reports/P93_generation_results.md`
- `reports/P93_structure_property_tradeoff.md`
- `reports/P93_long_range_reference_analysis.md`
- `reports/P93_factorial_interaction_analysis.md`
- `reports/P93_equal_budget_results.md`

P93 正式结果：

| 方法 | 合理唯一率 | 库外合理唯一率 | ALIGNN 联合产出 | P0 联合产出 |
|---|---:|---:|---:|---:|
| MLE | 89.40% | 83.13% | 53.20% | 30.13% |
| K2 | 91.33% | 87.27% | 57.00% | 32.73% |
| PRA-MLE | 92.87% | 87.13% | 55.00% | 32.00% |
| PRA-K2 | 94.53% | 90.87% | 58.93% | 34.87% |

## 2.6 P94：结构与属性归因

目录：

`experiments/P94_pra_structure_property_attribution/`

重点读取全部：

- `reports/P94_data_integrity_audit.md`
- `reports/P94_generation_funnel_analysis.md`
- `reports/P94_structural_diversity_attribution.md`
- `reports/P94_pointer_mechanism_analysis.md`
- `reports/P94_property_control_attribution.md`
- `reports/P94_factorial_effects_reanalysis.md`
- `reports/P94_compute_cost_attribution.md`
- `reports/P94_next_algorithm_recommendation.md`
- `reports/P94_final_decision.md`

P94 的核心发现：

| 比较 | 原生图通过数 | 最终 CIF 数 | 合理唯一数 | 库外合理唯一数 |
|---|---:|---:|---:|---:|
| PRA-MLE − MLE | -1 | +54 | +52 | +60 |
| PRA-K2 − K2 | +20 | +45 | +48 | +54 |

PRA 两路的数组维度不匹配异常分别：

- 98 降至50。
- 34降至12。

属性方面：

PRA-MLE 的库外结构池从1247增至1307，池内 ALIGNN 命中率从63.99%降至63.12%。

PRA-K2 的正式生成 ALIGNN 联合产出相对 K2 平均提高3.93个百分点，但 Seed 级95% CI为[-4.56,+12.43]。

以上均属于历史观察，不能直接推断因果。

---

# 三、P95-A：数据完整性与证据链审计

首先建立统一的历史数据索引。

要求：

1. P92的2100条正式请求全部可追溯。
2. P93的6000条正式请求全部可追溯。
3. P94使用的逐请求数据与P93原始数据一致。
4. 每条请求对应模型、训练Seed和采样Seed。
5. 每条SLICES对应原始生成记录。
6. 每条CIF对应重构器版本、参数和运行结果。
7. 每个结构对应几何检查、去重、参考库匹配。
8. 每个结构对应ALIGNN/P0已有预测记录。
9. 每个失败请求具有明确失败状态或UNKNOWN。
10. 不同实验之间的请求ID不能错误合并。

输出：

`reports/P95_data_integrity_audit.md`

`reports/P95_unified_request_index.csv`

`reports/P95_evidence_provenance.csv`

所有数据以历史封存结果为准。

不重新生成。

不重新推理。

如果历史数据存在字段错误，创建新的修复版本，不覆盖原始记录。

---

# 四、P95-B：CIF 重构失败的根因归因

这是本轮最重要的工作。

重点查明PRA带来的54和45个最终CIF净增究竟来自什么。

## B1. 逐阶段重构漏斗

重新统计：

1. SLICES生成完成。
2. Parser通过。
3. 原生周期图通过。
4. 重构输入构造成功。
5. 线性代数求解成功。
6. 几何初始化成功。
7. CIF写出成功。
8. 几何优化成功。
9. 晶胞没有塌缩。
10. 合理晶体通过。
11. 唯一结构通过。
12. 共同参考库外。

实际阶段必须依据源码和历史日志。

不得将不存在的阶段补造出来。

每个阶段报告：

- 请求数量。
- 失败数量。
- 条件成功率。
- 失败类型。
- 模型臂。
- 训练Seed。
- 节点数量。
- 连通分量数量。
- 周期轴覆盖。
- CIF重构耗时。

## B2. 数组维度不匹配

重点分析P94发现的异常：

- PRA-MLE：98→50。
- PRA-K2：34→12。

必须查明：

1. 这些异常是否全部属于相同矩阵维度错误？
2. 是否属于P74已确认的断连图后端问题？
3. 是否存在其他维度错误？
4. 失败是否与节点数量相关？
5. 失败是否与连通分量数量相关？
6. 失败是否与边数量相关？
7. 是否与周期轴覆盖有关？
8. 是否与具体生成的SLICES序列有关？

对照：

- MLE。
- K2。
- PRA-MLE。
- PRA-K2。

不能仅凭异常数量下降就认定PRA学会了生成更合理的结构。

## B3. 断连周期图

逐请求计算或读取：

- 商图连通分量数量。
- 无限周期提升连通性证书（若已有）。
- 各分量节点数。
- 各分量边数。
- 周期轴覆盖。
- 自环数量。
- 多重边。
- 原生图通过结果。

区分：

1. 原生周期图合法，但重构器不支持。
2. 原生图合法，几何约束不足。
3. 原生图本身不满足冻结规则。
4. 后端数值异常。
5. 真正的几何不合理。

尤其注意：

断连周期图的多个分量可能存在相对平移自由度。

没有独立跨分量几何约束时，不能声称可以唯一恢复三维晶体。

不能通过随意选择分量平移来制造唯一结构。

## B4. GFN-FF和数值异常

读取P74/P75的数值守卫实现。

分析P92/P93是否存在：

- 零电压自环。
- 负值开平方。
- FP32/FP64数值差异。
- 矩阵秩不足。
- 数值条件数过大。
- 优化过程晶胞塌缩。
- 几何初始化失败。

区分：

- 算法定义错误。
- 实现错误。
- 数值精度问题。
- 物理约束不足。
- 后端能力边界。

不得将数值保护补丁视为新的模型算法创新。

## B5. 重构器版本敏感性

读取历史：

- 重构器Git Commit。
- 依赖版本。
- CIF转换方式。
- 矩阵构造方法。
- 优化参数。
- 超时配置。
- 随机初始化Seed。

判断P92/P93的不同实验是否使用完全一致的重构合同。

如果重构器版本不同，必须将版本作为潜在混杂因素。

输出：

`reports/P95_reconstruction_failure_attribution.md`

`reports/P95_reconstruction_error_catalog.csv`

---

# 五、P95-C：相同SLICES的CPU重构敏感性实验

本轮允许使用CPU对已有SLICES进行有限、受控的重构复核。

不进行新模型生成。

不修改历史正式结果。

不使用GPU。

目的：

区分模型生成分布差异和重构器实现敏感性。

## C1. 配对样本选择

从P92/P93历史记录中选取：

1. PRA成功、基线失败。
2. 基线成功、PRA失败。
3. 两者均成功。
4. 两者均失败。

每类优先选取具有代表性的样本。

按以下因素分层：

- 节点数量。
- 边数量。
- 连通分量。
- 周期轴覆盖。
- 原始失败类型。

样本量根据CPU预算确定，建议最多200个SLICES。

在运行前冻结样本清单。

## C2. 同一输入重放

对于完全相同的SLICES：

使用同一版本、同一配置的重构器进行重复运行。

记录：

- 输入SHA256。
- Parser输出SHA256。
- 原生周期图证书。
- 矩阵维度。
- 求解状态。
- 几何初始化。
- CIF输出SHA256。
- 优化结果。
- 最终失败类型。
- CPU时间。

检查确定性。

如果同一输入多次产生不同结果：

分析随机初始化、优化初值和数值精度的影响。

不能将随机波动当作模型生成收益。

## C3. 数值精度敏感性

在安全且有依据的情况下，对相同输入比较：

- FP32。
- FP64。

只比较已知可兼容的矩阵和数值求解步骤。

不得直接改变物理约束或几何合理性阈值。

记录：

- 矩阵残差。
- 条件数。
- 求解成功率。
- 几何结果差异。
- 数值稳定性。

## C4. 后端兼容性诊断

可以在独立诊断分支中测试：

- 旧后端。
- P75组件感知原型。
- 已有数值守卫。

不得直接修改正式重构器。

不得把参数化结构族强行变成唯一CIF。

不得在缺少跨分量几何约束时人为确定相对平移。

如果重构器对某类合法图缺少唯一解：

明确标记UNDERDETERMINED，而不是RECONSTRUCTION SUCCESS。

## C5. 重构敏感性结论

最终回答：

1. PRA新增的CIF中有多少来自可复现的模型分布差异？
2. 有多少依赖特定重构器实现？
3. 有多少来自数值精度？
4. 有多少来自初始化和优化随机性？
5. 有多少来自后端对特定周期图类型的兼容性？
6. 是否存在需要修复的确定性工程缺陷？

输出：

`reports/P95_paired_reconstruction_replay.md`

`reports/P95_reconstruction_replay_results.csv`

---

# 六、P95-D：PRA结构收益与后端敏感性的因果边界

本轮必须区分两种不同的研究结论。

### 情况一：PRA真正改善模型生成分布

如果相同重构合同下，PRA生成的SLICES稳定表现出：

- 更高的几何初始化成功率。
- 更低的数值异常率。
- 更高的最终CIF成功率。

则可以认为PRA改变了生成序列的分布，使其更容易被现有重构器处理。

但仍不能直接证明PRA提高了真实材料物理合理性。

### 情况二：PRA主要避开后端不支持的结构类型

如果PRA减少的失败主要是：

- 后端不支持的断连图。
- 特定矩阵维度构造异常。
- 当前重构器无法唯一确定的结构族。

则应该将其解释为对当前后端的兼容性改善。

不能将后端兼容性等同于晶体生成能力的全面提升。

### 情况三：后端本身存在确定性Bug

如果同一SLICES在相同配置下失败，且有明确代码证据证明是实现错误：

记录为后端工程问题。

不允许将其归因于Transformer。

必须保留修复前后两套独立证据。

输出：

`reports/P95_model_vs_backend_attribution.md`

---

# 七、P95-E：属性条件控制双瓶颈分析

这是第二项核心研究。

重点查明PRA增加库外合理结构后，为什么属性命中率没有同步增加。

## E1. 正确计算属性条件命中率

对每个实验臂分别统计：

\[
P(\mathrm{ALIGNN\ hit}\mid
\mathrm{reasonable,unique,novel})
\]

以及：

\[
P(\mathrm{P0\ hit}\mid
\mathrm{reasonable,unique,novel})
\]

同时报告全请求联合产出率：

\[
Y_{\mathrm{joint}}
=
\frac{
N_{\mathrm{reasonable,unique,novel,proxyhit}}
}{
N_{\mathrm{requests}}
}
\]

三个指标必须同时报告。

不能只报告成功结构内部的属性命中率。

因为按成功结构筛选可能造成选择偏差。

## E2. 属性分布

对：

- MLE。
- K2。
- PRA-MLE。
- PRA-K2。

统计：

- ALIGNN形成能均值。
- 中位数。
- 标准差。
- 分位数。
- 目标窗口命中率。
- 预测误差分布。
- 与目标中心的绝对距离。

P0使用同样口径。

## E3. 属性收益分解

对PRA增加的合理库外结构进行逐请求比较。

将其分为：

1. 新增结构且ALIGNN命中。
2. 新增结构但ALIGNN未命中。
3. 新增结构且P0命中。
4. 新增结构但P0未命中。
5. 两个评价器均命中。
6. 两个评价器结果分歧。

研究新增结构是否集中在某些：

- 组成。
- 节点数量。
- 周期图。
- 几何类型。

注意：

不能仅凭组成差异就认定属性条件失效。

## E4. 属性条件敏感性

读取P82已有四目标实验。

重点恢复：

- 四目标生成结果。
- 条件交换。
- 正确条件NLL。
- 错误条件NLL。
- 属性响应斜率。
- 目标条件宏平均。

判断：

1. K2是否确实比MLE更能利用形成能条件？
2. PRA是否改变了条件敏感性？
3. PRA-K2是否保持K2的属性响应？
4. PRA新增结构是否导致属性分布偏移？

如果P93只有一个正式目标窗口：

不得从P93单目标结果推断多目标条件控制能力。

必须将P82多目标历史结果单独报告，不得与P93请求混合。

## E5. 属性评价器可靠性

必须恢复P76R：

ALIGNN在独立D1评价集上的主窗口精确率为79.78%。

因此：

- ALIGNN是主要代理评价器。
- P0是辅助代理评价器。
- 两者均不能代替真实DFT标签。
- 不得将代理命中称为真实形成能命中。

如果存在历史真实DFT标签：

单独统计这些结构。

不启动新的DFT任务。

输出：

`reports/P95_property_conditioning_attribution.md`

`reports/P95_property_distribution_results.csv`

`reports/P95_evaluator_disagreement.csv`

---

# 八、P95-F：属性条件控制的模型内部诊断

本轮只允许使用已经封存的Hidden States、Logits、Attention和训练日志。

不启动新的GPU Forward。

如果缺少历史记录，标记NOT AVAILABLE。

重点研究：

## F1. 条件信息进入模型的路径

检查：

- 属性条件Embedding。
- 条件向量投影。
- 条件信息注入层。
- 不同Transformer层中的条件表示。
- 最终输出Logits对条件变化的敏感性。

如果模型使用拼接条件、条件Embedding或其他方式：

必须以真实源码为准。

## F2. 条件敏感性

对于历史已有的同一前缀、不同属性条件数据：

统计：

\[
\Delta h_t=
h_t(x_{<t},c_1)-h_t(x_{<t},c_2)
\]

以及：

\[
\Delta p_t=
p_\theta(\cdot\mid x_{<t},c_1)
-
p_\theta(\cdot\mid x_{<t},c_2)
\]

重点检查：

- 条件变化是否传递到中间层。
- 条件变化是否影响节点声明。
- 条件变化是否影响端点预测。
- 条件变化是否影响周期标签。
- 条件变化是否影响最终结构序列。

没有相同前缀的历史样本时，不允许通过不同请求的Logits差异直接认定条件效应。

## F3. PRA与条件信息

检查：

- Pointer Query是否使用属性条件。
- Pointer Gate是否依赖属性条件。
- Pointer Distribution是否随条件变化。
- 条件信息是否被Pointer分支削弱。
- Pointer与原始Vocab Head的融合是否改变条件响应。

重点回答：

PRA是否改善结构生成，却削弱了属性条件在端点预测阶段的影响？

如果没有足够历史Logits：

标记NOT AVAILABLE。

不能推测。

输出：

`reports/P95_internal_condition_path_analysis.md`

---

# 九、P95-G：区分模型瓶颈和评价器瓶颈

这一阶段不做新的评价器训练。

只复核已有评价数据。

分别判断：

### G1. 模型瓶颈

如果模型生成的合理唯一结构增加，但目标条件命中率下降：

可能是属性条件建模问题。

### G2. 评价器瓶颈

如果ALIGNN和P0对新增结构存在较高分歧：

说明代理评价的不确定性可能影响联合产出结论。

### G3. 数据覆盖瓶颈

如果新增结构集中在训练标签覆盖不足的组成：

需要检查：

- 真实形成能标签覆盖。
- 组成频率。
- 参考结构分布。
- 同组成对数量。
- 训练/评价数据暴露。

不能将没有独立标签的结构自动视为属性控制失败。

### G4. 真实属性验证边界

本轮不进行DFT。

不将ALIGNN/P0预测直接当作真实形成能。

如果现有数据不足以判断真实属性控制：

明确标记REAL_PROPERTY_CONTROL_UNRESOLVED。

输出：

`reports/P95_model_evaluator_data_bottleneck.md`

---

# 十、P95-H：三维重构后端是否需要单独修复？

根据P95-B/C的证据，决定是否需要单独建立重构器工程任务。

候选方向：

1. 修复数组维度构造错误。
2. 修复断连图处理。
3. 明确参数化结构族的输出合同。
4. 加强数值异常守卫。
5. 统一重构器版本。
6. 统一几何初始化和超时合同。

但是必须遵守：

**后端修复属于工程正确性工作，不自动算作第二个深度学习算法创新点。**

如果历史结果已经证明某个Bug存在：

允许提出单独的后端修复任务。

本轮不直接修改正式后端。

所有修复只能在独立分支进行。

修复后需要：

- 原始失败样本回放。
- 正常样本回归。
- 逐输入对照。
- SHA256。
- 几何合理性验证。

不能为了提高成功率放宽晶体合理性阈值。

不能将非唯一结构族伪装成唯一CIF。

输出：

`reports/P95_reconstruction_backend_recommendation.md`

---

# 十一、P95-I：下一阶段算法候选

只有完成以上归因后，才选择下一阶段方向。

预先允许四个候选方向。

## I1. Reconstruction-Aware Generation

如果PRA的收益确实来自更适合重构的SLICES生成分布：

可以研究重构感知训练目标。

但必须先回答：

- 哪些重构失败可以作为可靠监督？
- 哪些失败只是后端Bug？
- 哪些结构是数学上欠定？
- 如何避免训练模型只适应某一个重构器的缺陷？

只有可重复、可归因、与真实结构合理性有关的失败才能用于训练。

不能直接把所有CIF重构失败都标记为负样本。

## I2. Property-Conditioned Transformer

如果属性条件信息在中间层或输出层没有被充分利用：

研究条件信息的注入与交互机制。

候选：

- Conditional Attention。
- Conditional FFN。
- Attribute-Adaptive Normalization。
- 条件信息门控。
- 条件与Pointer交互。

必须超过K2和PRA-K2。

不能只改善NLL。

## I3. Structure-Property Joint Representation

如果结构表示与属性条件之间缺乏有效交互：

研究联合表示机制。

重点：

- 结构Token表示。
- 属性条件表示。
- 交叉注意力。
- 条件特征融合。
- 自回归预测。

必须证明新增模块对自由生成具有独立收益。

## I4. Reconstruction Backend Engineering

如果主要问题来自确定性后端Bug：

先修复重构器。

不要通过训练模型回避一个可以直接修复的工程问题。

---

# 十二、P95-J：下一阶段实验准入

P95不启动训练。

根据归因结果，最多推荐两个方向进入P96。

每个候选必须提供：

1. 明确历史证据。
2. 可定位瓶颈。
3. 可验证假设。
4. 独立算法机制。
5. 明确对照方法。
6. 主要生成指标。
7. 计算预算。
8. 可证伪的STOP条件。

建议优先级：

- 如果模型条件路径存在问题：Property-Conditioned Transformer。
- 如果重构失败主要来自后端Bug：独立修复后端。
- 如果PRA的结构分布优势可靠：考虑Reconstruction-Aware Generation。
- 如果无法确定根因：停止PRA路线，回到更广泛的结构化Transformer搜索。

不得为了形成第二创新点强行启动P96。

---

# 十三、P95-K：资源限制

本轮：

**0 GPU·h。**

允许：

- CPU文件读取。
- CSV/Pandas统计。
- CIF已有记录检查。
- 已有结构文件匹配。
- CPU重构器历史输入回放。
- 数值矩阵分析。
- 统计Bootstrap。
- 源码审计。
- 已有Logits/Hidden States分析。

禁止：

- GPU训练。
- GPU推理。
- 新模型生成。
- 新CIF批量重构。
- 新ALIGNN/P0推理。
- 新DFT。
- 修改历史Checkpoint。
- 修改正式C2。
- 修改合理性阈值。

CPU重构复核最多200个历史SLICES。

优先复用已经保存的CIF、矩阵和重构日志。

如果需要重新构建历史重构输入，使用独立诊断目录。

不覆盖原始正式结果。

启动前检查：

```bash
hostname
nvidia-smi
lscpu
free -h
df -h
```

不得终止其他用户进程。

不得独占服务器。

不得超过CPU和内存的共享限制。

---

# 十四、P95-L：交付目录

新建：

`experiments/P95_reconstruction_property_bottleneck_attribution/`

P14—P94全部历史结果只读。

核心报告：

1. `reports/P95_data_integrity_audit.md`
2. `reports/P95_generation_funnel_analysis.md`
3. `reports/P95_reconstruction_failure_attribution.md`
4. `reports/P95_paired_reconstruction_replay.md`
5. `reports/P95_model_vs_backend_attribution.md`
6. `reports/P95_property_conditioning_attribution.md`
7. `reports/P95_internal_condition_path_analysis.md`
8. `reports/P95_model_evaluator_data_bottleneck.md`
9. `reports/P95_reconstruction_backend_recommendation.md`
10. `reports/P95_next_algorithm_recommendation.md`
11. `reports/P95_final_decision.md`

数据文件：

- `reports/P95_unified_request_index.csv`
- `reports/P95_recomputed_funnel.csv`
- `reports/P95_reconstruction_error_catalog.csv`
- `reports/P95_reconstruction_replay_results.csv`
- `reports/P95_property_distribution_results.csv`
- `reports/P95_evaluator_disagreement.csv`

保存：

- 原始输入文件索引。
- 输入SHA256。
- 分析脚本。
- CPU资源账本。
- 所有复核样本。
- 输出SHA256SUMS。

所有报告区分：

- 已直接核查。
- 由数据推断。
- 当前无法识别。
- NOT AVAILABLE。

---

# 十五、最终必须提供的汇总表

## 表一：重构失败归因

| 模型 | 原生图通过 | 矩阵构造成功 | 几何初始化成功 | 最终CIF | 合理唯一 |
|---|---:|---:|---:|---:|---:|
| MLE | | | | | |
| K2 | | | | | |
| PRA-MLE | | | | | |
| PRA-K2 | | | | | |

## 表二：失败原因

| 失败类型 | MLE | K2 | PRA-MLE | PRA-K2 | 是否后端问题 |
|---|---:|---:|---:|---:|---|
| 数组维度错误 | | | | | |
| 断连图欠定 | | | | | |
| 数值异常 | | | | | |
| 初始化失败 | | | | | |
| 晶胞塌缩 | | | | | |
| 几何不合理 | | | | | |
| 超时 | | | | | |

## 表三：PRA结构收益

| 指标 | MLE | PRA-MLE | K2 | PRA-K2 |
|---|---:|---:|---:|---:|
| 合理唯一率 | | | | |
| 库外合理唯一率 | | | | |
| CIF成功率 | | | | |
| E2覆盖 | | | | |
| E3覆盖 | | | | |
| 大节点结构比例 | | | | |

## 表四：属性控制

| 指标 | MLE | K2 | PRA-MLE | PRA-K2 |
|---|---:|---:|---:|---:|
| 合理库外结构数 | | | | |
| ALIGNN条件命中率 | | | | |
| P0条件命中率 | | | | |
| 双代理一致命中率 | | | | |
| ALIGNN联合产出 | | | | |
| P0联合产出 | | | | |

## 表五：重构敏感性

| 样本类别 | 样本数 | 原后端成功 | 重复运行成功 | 数值精度敏感 | 版本敏感 | 结论 |
|---|---:|---:|---:|---:|---:|---|
| PRA成功/基线失败 | | | | | | |
| 基线成功/PRA失败 | | | | | | |
| 双方成功 | | | | | | |
| 双方失败 | | | | | | |

## 表六：下一步研究决策

| 方向 | 历史证据 | 已定位问题 | 独立算法空间 | GPU需求 | 决策 |
|---|---|---|---|---|---|
| Reconstruction-Aware | | | | | |
| Property-Conditioned Transformer | | | | | |
| Structure-Property Joint Representation | | | | | |
| Backend Engineering | | | | | |
| 新结构化Transformer搜索 | | | | | |

---

# 十六、最终必须回答的20个问题

1. PRA的结构收益主要发生在哪个重构阶段？
2. PRA减少的数组维度错误是否与P74后端问题相同？
3. PRA是否减少了断连图或欠定结构？
4. PRA新增CIF是否能够在相同后端配置下稳定复现？
5. 同一SLICES是否存在重构结果随机变化？
6. FP32和FP64是否会影响历史重构失败？
7. PRA的结构收益有多少属于模型分布改善？
8. 有多少可能来自后端兼容性差异？
9. PRA是否提高了真正的三维几何多样性？
10. PRA是否更容易生成某些节点规模的结构？
11. PRA新增库外结构的组成分布如何？
12. PRA为什么没有同步提高属性命中率？
13. K2是否提高了属性条件响应？
14. PRA是否改变了属性条件进入模型的路径？
15. ALIGNN与P0对新增结构的评价是否存在分歧？
16. 当前属性收益结论受评价器误差影响有多大？
17. 是否有充分依据研究Reconstruction-Aware Generation？
18. 是否有充分依据研究Property-Conditioned Transformer？
19. 下一步最值得投入的一个或两个研究方向是什么？
20. 是否应该停止PRA改进，转向新的Transformer结构创新？

---

# 十七、研究纪律

- 不修改P94的STOP裁决。
- 不重新训练PRA。
- 不重新训练PRA-K2。
- 不重新训练K2。
- 不修改C2。
- 不修改Tokenizer。
- 不修改D20000。
- 不修改形成能目标窗口。
- 不修改共同参考库。
- 不修改合理性阈值。
- 不使用伪标签。
- 不使用未来结构信息。
- 不将重构失败全部归因于模型。
- 不将后端兼容性改善等同于真实物理合理性提升。
- 不将参数化结构族伪装成唯一CIF。
- 不随意选择断连分量的相对平移。
- 不将代理属性预测称为真实DFT。
- 不将请求级区间当作训练Seed级区间。
- 不使用不同实验轮次的数据制造新的确认性统计。
- 不启动新的GPU任务。
- 不启动新的DFT。
- 不修改正式后端。
- 不超过0 GPU·h。
- 保留全部失败和阴性结果。
- 所有结论必须能追溯到历史原始记录。

---

# 十八、开始执行

现在正式启动P95。

本轮严格使用CPU，GPU预算0 GPU·h。

首先恢复P92/P93/P94的逐请求数据、重构日志、SLICES、CIF和代理评价结果。

然后依次完成：

### 第一阶段：证据链核查

1. 统一逐请求索引。
2. 复算P93指标。
3. 检查请求与CIF映射。
4. 检查重构器版本。
5. 核对失败记录。

### 第二阶段：重构根因

1. 生成漏斗。
2. 数组维度异常归因。
3. 断连周期图分析。
4. GFN-FF数值异常分析。
5. 几何初始化分析。
6. CPU配对重构复核。

### 第三阶段：属性条件归因

1. ALIGNN/P0预测分布。
2. 条件命中率。
3. 属性响应。
4. 评价器分歧。
5. 条件信息在模型中的传播路径。

### 第四阶段：机制决策

1. 区分模型分布问题和后端问题。
2. 区分结构生成问题和属性控制问题。
3. 评估PRA是否还有独立算法改进空间。
4. 选择最多两个下一阶段方向。
5. 输出P95最终裁决。

不要只输出概念性建议。

必须实际读取历史逐请求数据、完成CPU统计和配对重构复核。

如果某个指标没有历史记录，明确标记NOT AVAILABLE。

如果后端存在确定性Bug，单独提出工程修复建议，不将其伪装成深度学习算法创新。

如果PRA没有明确的独立机制改进空间，正式结束该路线。

**本轮真正的研究目标：查明当前材料生成系统的瓶颈究竟在Transformer生成分布、属性条件控制，还是SLICES到三维晶体的重构后端，并以此决定下一项最值得研究的计算机算法创新。**