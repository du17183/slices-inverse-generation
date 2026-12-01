# P94：PRA 结构生成收益与属性条件控制差异归因审计
# Pointer Reference Attention: Structural Generation and Property Control Attribution

## 一、研究目标

项目目录：

`@PROJECT_ROOT@`

毕业论文：

《基于深度学习的材料逆向生成》。

第一创新点候选：

C2：Dynamic Endpoint Reference and Closure-Budget Constrained Decoding。

当前训练强基线：

K2：Parallel Multi-Token Prediction。

结构生成候选：

PRA：Pointer Reference Attention。

组合候选：

PRA-K2。

本轮目标：

**解释 PRA 为什么能够改善合理唯一晶体和库外晶体产出，却没有明显提高属性联合产出；同时判断 K2 是否能够弥补 PRA 的属性控制不足。**

本轮只进行历史数据归因，不启动新模型训练。

不进行新样本生成。

不进行新的 GPU 推理。

不修改历史模型。

不修改 C2。

不修改评价阈值。

最终需要确定：

1. PRA 的结构收益具体来自哪些请求和结构类型？
2. PRA 的收益是否主要集中在某些节点数量、组成或引用距离？
3. PRA 是否改善了节点引用预测？
4. PRA 为什么没有同步改善 ALIGNN/P0 属性命中？
5. PRA-K2 是否真正改善了 PRA 的属性控制？
6. PRA-K2 的收益是否只是 PRA 与 K2 各自收益的相加？
7. 是否存在值得进一步改进的明确机制？
8. 是否值得开展 P95 针对性算法研究？

本轮最终裁决只能是：

- GO：发现明确、可验证的机制改进方向。
- CONDITIONAL GO：存在局部信号，但证据不完整。
- STOP：无法找到值得继续投入的独立机制。

不能为了确定第二创新点而强行给出 GO。

---

# 二、历史数据恢复

首先恢复以下实验：

### P92

目录：

`experiments/P92_structured_transformer_architecture/`

重点：

- `reports/P92_final_decision.md`
- `reports/P92_training_results.md`
- `reports/P92_generation_results.md`
- `reports/P92_P89_integration.md`
- PRA 原始源码。
- PRA Checkpoint。
- Pointer Candidate Manifest。
- Node Declaration Position。
- Pointer Distribution。
- 长距离引用评价。
- 每请求 SLICES/CIF。
- ALIGNN/P0 预测。
- 逐请求失败记录。

### P93

目录：

`experiments/P93_pra_k2_synergy_validation/`

重点：

- `reports/P93_protocol.md`
- `reports/P93_historical_PRA_attribution.md`
- `reports/P93_architecture_and_causality_validation.md`
- `reports/P93_training_results.md`
- `reports/P93_generation_results.md`
- `reports/P93_equal_budget_results.md`
- `reports/P93_long_range_reference_analysis.md`
- `reports/P93_structure_property_tradeoff.md`
- `reports/P93_factorial_interaction_analysis.md`
- `reports/P93_second_innovation_recommendation.md`
- `reports/P93_final_decision.md`

恢复四个正式实验臂：

- MLE。
- K2。
- PRA-MLE。
- PRA-K2。

三个训练 Seed：

- 9301。
- 9302。
- 9303。

每个训练 Seed、每个实验臂500条正式 C2 请求。

共6000条正式请求。

### 其他历史证据

必要时读取：

- P76R：独立形成能评价器审计。
- P76X：BSP 探索性生成实验。
- P82：多目标条件控制。
- P83：K2 等预算独立验证。
- P87：K2 三 Seed 结果。
- P91：Attention 和专家网络结果。

这些历史结果只用于背景对照。

不能将不同实验的请求直接合并成一个新的确认性数据集。

---

# 三、P94-A：数据完整性与逐请求对齐

本轮首先确认 P92/P93 的原始数据完整性。

要求：

1. 每个正式请求具有唯一 Request ID。
2. 每个训练 Seed 和模型臂能够准确对应。
3. 每条 SLICES 能对应原始 CIF 或明确失败状态。
4. 每条 CIF 能对应几何检查结果。
5. 每个结构能对应 StructureMatcher 结果。
6. 每个结构能对应 ALIGNN/P0 预测。
7. 每个请求能对应最终联合产出判定。
8. 失败、超时和未决记录均保留。

检查：

- 重复 Request ID。
- 缺失记录。
- 训练 Seed 错配。
- 结构指纹错配。
- 代理评价错配。
- 不同模型之间请求配对错误。
- 汇总 CSV 与原始逐请求账本不一致。

重新计算 P93 的主要指标。

要求与历史报告一致。

如果存在差异：

先定位差异来源。

不能静默覆盖历史报告。

所有修复均使用新文件。

输出：

`reports/P94_data_integrity_audit.md`

`reports/P94_recomputed_per_request_results.csv`

---

# 四、P94-B：生成成功漏斗分解

这是本轮第一项核心分析。

对四个模型臂分别建立逐请求生成漏斗：

1. 请求成功启动。
2. SLICES 正常生成。
3. Parser 通过。
4. 原生周期图检查通过。
5. CIF 重构成功。
6. 几何合理。
7. 结构唯一。
8. 共同参考库外。
9. ALIGNN 命中目标窗口。
10. P0 命中目标窗口。

实际阶段必须依据原始流水线顺序确定。

不能将没有实际发生的阶段补造出来。

对每个阶段计算：

- 绝对数量。
- 占全部请求的比例。
- 相对上一阶段的条件成功率。
- 各 Seed 的差值。
- 相对 MLE/K2 的变化。

主要分析：

### B1. PRA 的结构收益来自哪里？

比较：

PRA-MLE vs MLE。

PRA-K2 vs K2。

检查 PRA 是否主要改善：

- Parser 通过率。
- 原生图合法率。
- CIF 重构成功率。
- 几何合理率。
- 合理唯一率。
- 库外合理唯一率。

如果 PRA 主要改善合理唯一率，而其他结构阶段变化很小：

进一步检查去重和结构新颖性机制。

### B2. K2 的收益来自哪里？

比较：

K2 vs MLE。

PRA-K2 vs PRA-MLE。

检查 K2 是否主要改善：

- Token 预测。
- 原生图通过率。
- 属性命中。
- 库外结构产出。
- 结构重复率。

### B3. 失败类型

按四个实验臂统计：

- 无 EOS。
- Parser 失败。
- 原生图拒绝。
- CIF 重构失败。
- 几何不合理。
- 重复结构。
- 参考库命中。
- 属性未命中。
- 超时。
- 未决。

注意：

不能将所有未命中属性窗口的结构都归因于模型的条件控制失败。

代理评价误差、结构组成差异和目标分布都可能影响结果。

输出：

`reports/P94_generation_funnel_analysis.md`

`reports/P94_failure_attribution.csv`

---

# 五、P94-C：PRA 结构收益归因

本轮第二项核心分析。

重点分析 PRA 新增的合理唯一晶体。

## C1. 结构数量和新颖性

对每个 Seed 分别计算：

- MLE 合理唯一结构。
- PRA-MLE 合理唯一结构。
- K2 合理唯一结构。
- PRA-K2 合理唯一结构。

分别识别：

- PRA 独有结构。
- K2 独有结构。
- 两者共有结构。
- PRA-K2 新增结构。

注意：

相同请求下不同模型生成的结构不一定相同。

应以统一的结构匹配和指纹规则进行去重。

不得使用字符串完全相同代替三维结构等价。

## C2. 节点数量分层

根据重构得到的真实结构统计：

- 节点数量。
- 边数量。
- 平均节点度。
- 最大节点度。
- 周期轴覆盖。
- 结构事件数量。

建议分层：

- 小规模结构。
- 中等规模结构。
- 大规模结构。

具体分界根据训练数据和正式请求的真实分布预先确定。

比较 PRA 相对 MLE/K2 在不同结构规模下的收益。

重点回答：

PRA 是否在节点数量更多、引用关系更复杂的晶体上更有效？

## C3. 组成分层

根据实际 CIF 组成统计：

- 二元体系。
- 三元体系。
- 多元体系。
- 不同元素数量。
- 不同组成频率。

比较 PRA 是否更容易生成：

- 常见组成。
- 低频组成。
- 训练库外组成。

同时报告各分层的实际请求数量。

不能因为某个分层收益高，就忽略样本量很小的问题。

## C4. 周期图与三维几何

在现有可靠证书范围内分析：

- 精确周期图 E2。
- 三维几何 E3。
- 周期轴覆盖。
- 节点度分布。
- 图规模。
- 几何指纹。

检查 PRA 新增结构主要属于：

1. 新组成。
2. 新 E2。
3. 已知 E2 下的新 E3。
4. 仅仅是已有结构的不同字符串表示。

这项分析必须使用原始周期图认证和三维结构匹配。

不得将序列字符串差异当作新晶体。

输出：

`reports/P94_structural_diversity_attribution.md`

`reports/P94_structure_stratification.csv`

---

# 六、P94-D：Pointer Attention 机制归因

这是本轮最重要的架构机制分析。

目标：

确认 PRA 是否真正改善历史节点引用。

## D1. Pointer 准确率

按四个模型臂分别统计：

- Pointer Top-1 Accuracy。
- Top-3 Accuracy。
- Top-5 Accuracy。
- Top-k Recall。
- Pointer Distribution Entropy。
- 无效引用率。
- 候选节点数量。

如果某个模型没有 Pointer 模块：

可以统计其原始输出对正确端点 Token 的预测准确率。

但必须明确：

普通语言模型 Token Accuracy 与 Pointer Top-k Accuracy 不是同一指标。

## D2. 引用距离分层

沿用 P93 原始定义：

- 0—32 Token。
- 33—64 Token。
- 65—96 Token。
- 97—128 Token。
- 128 Token 以上。

分别统计：

- 端点预测准确率。
- Pointer Top-1。
- Pointer Top-k。
- 无效引用。
- 样本数量。

重点回答：

PRA 是否主要改善近距离引用？

为什么超过96 Token 后收益不足？

## D3. 候选集合规模

按每个预测位置的历史节点数量分组：

- 少量候选节点。
- 中等数量候选节点。
- 大量候选节点。

检查：

- Pointer Entropy。
- Top-1 概率。
- Top-k Recall。
- 预测错误率。

研究候选节点增加是否造成 Pointer 分布变得不确定。

## D4. 门控机制

如果 P92/P93 保存了 Pointer Gate：

分析：

- Gate 均值。
- Gate 方差。
- 不同引用距离的 Gate。
- 不同节点数量的 Gate。
- 不同结构事件的 Gate。
- 正确引用和错误引用位置的 Gate。

注意：

Gate 与准确率的相关性不能直接证明因果。

不能仅凭门控值较大就认为模型更加依赖 Pointer。

## D5. 节点表示质量

如果历史 Checkpoint 和 Hidden State 日志足以进行 CPU 侧分析：

检查：

- 历史节点 Hidden State 相似度。
- 不同节点表示的可分离性。
- 不同声明位置的表示衰减。
- 节点表示与后续端点查询之间的相似度。

本轮禁止新 GPU 推理。

如果需要额外 Forward 才能得到这些指标：

标记 NOT AVAILABLE。

不能为了补齐指标而偷偷启动 GPU 任务。

输出：

`reports/P94_pointer_mechanism_analysis.md`

`reports/P94_pointer_distance_results.csv`

---

# 七、P94-E：属性条件控制归因

这是本轮第三项核心分析。

重点回答：

**PRA 为什么增加了合理唯一、库外晶体，却没有同步增加 ALIGNN/P0 联合产出？**

## E1. 属性联合漏斗

分别对 ALIGNN 和 P0 统计：

\[
P(\text{property hit}\mid\text{reasonable, unique, novel})
\]

同时报告：

\[
P(\text{joint success})
\]

即全部请求中最终联合成功的比例。

必须分别报告：

- 全请求分母。
- 合理唯一结构分母。
- 共同库外合理唯一结构分母。

不能只报告条件命中率。

因为条件化到成功结构后可能产生选择偏差。

## E2. 代理预测分布

对四个实验臂分析：

- ALIGNN 形成能预测均值。
- 中位数。
- 标准差。
- 分位数。
- 目标窗口内比例。
- 距离目标中心的绝对误差。

P0 做相同分析。

重点检查：

PRA 是否增加了形成能分布偏离目标窗口的结构？

如果是：

继续区分：

- 预测均值偏移。
- 方差增大。
- 低频组成分布改变。
- 高节点数量结构比例改变。

## E3. 两个评价器的分歧

逐结构对齐 ALIGNN 和 P0。

统计：

- 两个评价器都命中。
- 只有 ALIGNN 命中。
- 只有 P0 命中。
- 两者都未命中。

检查 PRA 新增结构是否更容易出现代理评价器分歧。

不能把两个评价器视为真实形成能标签。

## E4. 评价器可靠性边界

必须读取 P76R：

ALIGNN 在独立 D1 评价集上的主窗口精确率为79.78%，低于原定80%门槛。

P76X 的结果属于探索性评价。

因此：

1. ALIGNN/P0 联合产出只能称为代理指标。
2. 不得将代理命中等同于真实 DFT 命中。
3. 不得根据代理预测差异直接认定真实材料性能变化。
4. 应明确哪些结构具有独立 DFT 标签，哪些没有。
5. 不启动新 DFT 计算。

## E5. 属性响应

如果历史数据中存在多个目标窗口，分析：

- 不同目标形成能条件下的响应。
- 条件交换结果。
- 属性响应斜率。
- 各模型的目标条件敏感性。

如果 P93 只有单一目标窗口：

明确标记：

MULTI-TARGET RESPONSE NOT IDENTIFIABLE。

不得通过一个目标窗口推断多目标条件控制能力。

输出：

`reports/P94_property_control_attribution.md`

`reports/P94_proxy_disagreement.csv`

---

# 八、P94-F：PRA 与 K2 的因子交互重新分析

P93 是完整2×2设计。

必须利用三个训练 Seed 重新计算所有指标的主效应和交互效应。

设：

\[
Y_{00}=Y_{\mathrm{MLE}}
\]

\[
Y_{01}=Y_{\mathrm{K2}}
\]

\[
Y_{10}=Y_{\mathrm{PRA-MLE}}
\]

\[
Y_{11}=Y_{\mathrm{PRA-K2}}
\]

## F1. PRA 主效应

\[
E_{\mathrm{PRA}}
=
\frac{(Y_{10}-Y_{00})+(Y_{11}-Y_{01})}{2}
\]

## F2. K2 主效应

\[
E_{\mathrm{K2}}
=
\frac{(Y_{01}-Y_{00})+(Y_{11}-Y_{10})}{2}
\]

## F3. 交互效应

\[
I_{\mathrm{PRA,K2}}
=
Y_{11}-Y_{10}-Y_{01}+Y_{00}
\]

分别对以下指标计算：

- 合理唯一率。
- 共同库外合理唯一率。
- ALIGNN 联合产出。
- P0 联合产出。
- 长距离引用准确率。
- 推理延迟。

必须先在每个 Seed 内计算，再汇总三个 Seed。

请求级 Bootstrap 只作为辅助分析。

不能将6000条请求视为6000个独立训练 Seed。

## F4. 解释组合结果

重点判断：

1. PRA 的结构收益是否在 K2 条件下仍然存在？
2. K2 的属性收益是否在 PRA 条件下仍然存在？
3. PRA-K2 是否仅仅是两者独立收益相加？
4. 是否存在负向交互？
5. 交互效应是否足够稳定？

输出：

`reports/P94_factorial_effects_reanalysis.md`

---

# 九、P94-G：计算成本归因

P93 中 PRA-K2 每请求耗时比 K2 增加约11.8%。

必须查明额外成本来自：

- Pointer Query。
- Pointer Key/Value。
- 历史节点候选检索。
- Pointer Softmax。
- Gate。
- MTP Head。
- Pointer Memory 更新。
- Python 调度。
- GPU Kernel 效率。

使用现有训练日志、Profiler 和推理账本。

不启动新 GPU Profiling。

如果历史记录不足：

明确标记无法进一步拆分。

分别报告：

1. PRA-MLE 相对 MLE 的开销。
2. PRA-K2 相对 K2 的开销。
3. PRA-K2 相对 PRA-MLE 的开销。

计算：

- 参数量。
- 新增参数。
- 理论计算量。
- 已有实测耗时。
- 单请求延迟。
- 每分钟合理唯一结构。
- 每小时属性联合产出。

不要将理论 FLOPs 当作实测硬件效率。

输出：

`reports/P94_compute_cost_attribution.md`

---

# 十、P94-H：候选改进机制判断

只有完成以上归因后，才能选择下一步算法。

预先考虑四种候选，但不得强制选择。

## H1. Long-Range Pointer Enhancement

如果 PRA 的主要问题是长距离节点引用：

研究：

- 多尺度 Pointer Memory。
- 节点声明位置编码。
- 长距离候选分组。
- Pointer Distribution 校准。
- 历史节点表示压缩。

必须超过原始 PRA。

## H2. Property-Conditioned Pointer Attention

如果 PRA 生成了更多结构，但目标属性控制不足：

研究：

\[
q_t'=W_q[h_t;c]
\]

让 Pointer 查询能够利用属性条件。

但必须避免简单拼接条件向量。

需要验证：

- 属性条件是否改变 Pointer 分布。
- 是否提高目标形成能代理命中。
- 是否损害合理唯一率。
- 是否降低库外新颖性。

## H3. Multi-Scale Reference Attention

如果 Pointer 只改善部分引用距离：

研究：

- 近距离局部 Pointer。
- 远距离历史节点 Pointer。
- 多尺度融合。
- 动态检索范围。

需要与普通 PRA、固定窗口 Pointer 和 K2 对照。

## H4. PRA-K2 联合预测机制

只有在 P93 确认存在可解释的交互或明确的联合收益时，才研究：

- Pointer Memory 与 MTP Head 的信息共享。
- 不同预测跨度的 Pointer Candidate。
- 历史节点表示与未来端点预测的交互。

如果 P93 的交互效应接近零：

不要强行把它包装成协同架构。

## H5. 候选准入

最终最多保留两个方向进入 P95。

每个候选必须具备：

1. P94 归因证据。
2. 明确的历史失败机制。
3. 独立算法改进空间。
4. 可实现的训练方案。
5. 明确的评价指标。
6. 可证伪的收益假设。

如果四种候选都没有证据：

停止 PRA 改进路线。

---

# 十一、P94-I：严格资源限制

本轮：

**0 GPU·h。**

仅允许 CPU 数据读取、解析、统计、结构匹配和历史结果复算。

不允许：

- GPU 训练。
- GPU 推理。
- 新样本生成。
- 新 CIF 重构。
- 新 ALIGNN/P0 推理。
- 新 DFT。
- 修改历史 Checkpoint。
- 修改历史实验配置。

如果某项分析必须通过新模型 Forward 才能完成：

标记 NOT AVAILABLE。

不要为了补齐指标突破本轮零 GPU 预算。

允许使用 CPU 对已有结构进行必要的文件检查和统计。

如果 CPU 重构本身需要重新执行：

优先使用已有 CIF 和重构记录。

没有必要不要重复执行高耗时重构。

---

# 十二、P94-J：统计与因果解释纪律

本轮使用历史数据，重点避免以下错误：

1. 请求级 Bootstrap 不能代表训练 Seed 级不确定性。
2. 三个训练 Seed 的统计能力有限。
3. 不同实验轮次的数据不能直接混合。
4. 代理属性命中不能称为真实 DFT 命中。
5. 条件成功率不能自动解释为因果效应。
6. 不同结构组成的属性分布差异可能造成混淆。
7. Pointer Gate 与准确率相关不代表 Gate 导致准确率提高。
8. 结构新颖性不能只依据字符串差异。
9. 不能因为合理唯一率提高就认为真实晶体多样性必然提高。
10. 不能因为 P0 与 ALIGNN 结果接近就认定两个评价器完全独立。

所有主要结论必须注明：

- 已直接核查。
- 由数据推断。
- 当前无法识别。

---

# 十三、P94-K：最终研究决策

本轮完成后，输出以下决策。

## 情况一：PRA 的结构收益具有明确机制

例如：

- 明确改善长距离引用。
- 在复杂晶体中具有稳定优势。
- 改善结构合法性和库外产出。
- 与属性条件控制不足之间存在可解释关系。

则进入 P95：

针对该机制开展一次有明确假设的算法改进。

## 情况二：PRA 只改善结构多样性

如果无法证明 Pointer 机制具有独立作用：

保留 PRA 作为结构生成消融。

停止继续开发。

重新考虑其他第二创新点方向。

## 情况三：PRA 的属性控制不足可以定位

如果发现属性条件没有有效进入 Pointer Query：

允许开展 Property-Conditioned Pointer Attention 的单 Seed Pilot。

但必须保留原始 PRA 和 K2 作为对照。

## 情况四：无法定位根因

停止当前 PRA 改进路线。

不要继续增加 Pointer Head、Gate 或隐藏维度。

转向其他有独立收益证据的研究方向。

---

# 十四、交付目录

新建：

`experiments/P94_pra_structure_property_attribution/`

P14—P93 全部历史文件只读。

核心报告：

1. `reports/P94_data_integrity_audit.md`
2. `reports/P94_generation_funnel_analysis.md`
3. `reports/P94_structural_diversity_attribution.md`
4. `reports/P94_pointer_mechanism_analysis.md`
5. `reports/P94_property_control_attribution.md`
6. `reports/P94_factorial_effects_reanalysis.md`
7. `reports/P94_compute_cost_attribution.md`
8. `reports/P94_next_algorithm_recommendation.md`
9. `reports/P94_final_decision.md`

数据：

- `reports/P94_recomputed_per_request_results.csv`
- `reports/P94_structure_stratification.csv`
- `reports/P94_pointer_distance_results.csv`
- `reports/P94_proxy_disagreement.csv`
- `reports/P94_failure_attribution.csv`

同时保存：

- 历史输入文件索引。
- 输入 SHA256。
- 分析脚本。
- 统计配置。
- 输出 SHA256SUMS。

所有新文件与历史文件分离。

---

# 十五、最终必须提供的汇总表

## 表一：生成漏斗

| 方法 | Parser通过率 | CIF成功率 | 合理率 | 合理唯一率 | 库外合理唯一率 | ALIGNN联合产出 |
|---|---:|---:|---:|---:|---:|---:|
| MLE | | | | | | |
| K2 | | | | | | |
| PRA-MLE | | | | | | |
| PRA-K2 | | | | | | |

## 表二：结构分层

| 方法 | 节点数量 | 边数量 | 组成类型 | E2覆盖 | E3覆盖 | 几何多样性 |
|---|---|---|---|---|---|---|
| MLE | | | | | | |
| K2 | | | | | | |
| PRA-MLE | | | | | | |
| PRA-K2 | | | | | | |

## 表三：Pointer 机制

| 方法 | 引用距离 | Top-1 | Top-k | 无效引用率 | Pointer Entropy |
|---|---|---:|---:|---:|---:|
| PRA-MLE | 0—32 | | | | |
| PRA-MLE | 33—64 | | | | |
| PRA-MLE | 65—96 | | | | |
| PRA-MLE | 97—128 | | | | |
| PRA-MLE | >128 | | | | |
| PRA-K2 | 对应五档 | | | | |

## 表四：属性控制

| 方法 | 合理库外结构数 | ALIGNN命中率 | P0命中率 | ALIGNN/P0分歧率 | 联合产出 |
|---|---:|---:|---:|---:|---:|
| MLE | | | | | |
| K2 | | | | | |
| PRA-MLE | | | | | |
| PRA-K2 | | | | | |

## 表五：因子效应

| 指标 | PRA主效应 | K2主效应 | PRA×K2交互效应 |
|---|---:|---:|---:|
| 合理唯一率 | | | |
| 库外合理唯一率 | | | |
| ALIGNN联合产出 | | | |
| P0联合产出 | | | |
| 长距离引用准确率 | | | |
| 推理延迟 | | | |

## 表六：下一阶段算法决策

| 候选 | 历史证据 | 可定位缺陷 | 独立改进空间 | 预期收益指标 | 决策 |
|---|---|---|---|---|---|
| Long-Range Pointer | | | | | |
| Property-Conditioned Pointer | | | | | |
| Multi-Scale Reference | | | | | |
| PRA-K2联合机制 | | | | | |

---

# 十六、最终必须回答的20个问题

1. PRA 提高合理唯一率主要发生在哪个生成阶段？
2. PRA 新增的合理唯一结构主要来自哪些节点规模？
3. PRA 是否更擅长低频组成？
4. PRA 是否提高了真正的 E2/E3 覆盖？
5. PRA 是否改善长距离节点引用？
6. Pointer 的收益是否随着候选节点数量增加而下降？
7. Pointer Gate 是否具有稳定的结构事件差异？
8. PRA 的合理库外结构为什么没有同步命中目标属性？
9. PRA 是否改变了 ALIGNN 形成能预测分布？
10. PRA 是否改变了 P0 预测分布？
11. 两个评价器的分歧是否增加？
12. K2 是否改善 PRA 的属性条件响应？
13. PRA 是否改善 K2 的结构唯一性？
14. PRA 与 K2 的交互效应是否稳定？
15. 组合收益是否仅仅是独立收益相加？
16. Pointer 的额外计算成本来自哪里？
17. PRA 是否值得作为论文结构生成增强消融？
18. 是否存在可验证的 PRA 独立机制缺陷？
19. 下一阶段最值得改进的唯一算法是什么？
20. 是否应该继续 PRA 路线，还是转向新的 Transformer 创新方向？

---

# 十七、开始执行

现在正式启动 P94。

本轮只使用 CPU。

GPU预算：

**0 GPU·h。**

不训练、不生成、不推理。

首先恢复 P92/P93 全部原始逐请求数据和 Pointer 日志。

随后按顺序：

1. 数据完整性核查。
2. 生成成功漏斗。
3. 结构多样性分层。
4. Pointer 引用距离分析。
5. 属性条件控制归因。
6. ALIGNN/P0 预测分歧。
7. PRA×K2 因子效应重新分析。
8. 计算成本归因。
9. 下一阶段算法选择。
10. 最终裁决。

不要只输出概念性解释。

必须使用实际逐请求数据完成统计。

如果某项指标没有原始记录，标记 NOT AVAILABLE，不得通过推测补齐。

如果 CPU 任务遇到故障，使用已有封存产物恢复，不重复生成历史数据。

最终必须明确：

**PRA 的结构生成收益来自什么、属性联合产出为何没有同步改善、K2 是否真正弥补了这一不足，以及下一步究竟还值不值得继续改进 PRA。**

本轮不追求获得 GO。

追求找到真实、可证伪的研究结论。