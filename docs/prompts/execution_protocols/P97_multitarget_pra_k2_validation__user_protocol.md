# P97：PRA-K2 多目标属性条件生成独立验证
# Multi-Target Property-Conditioned Generation Validation

## 一、研究目标

项目：

`@PROJECT_ROOT@`

当前第一创新点候选：

C2：Dynamic Endpoint Reference and Closure-Budget Constrained Decoding。

当前训练强基线：

K2：Parallel Multi-Token Prediction。

结构引用架构：

PRA：Pointer Reference Attention。

组合架构：

PRA-K2。

P96 已完成重构后端工程验收。

PRA 的结构生成优势在统一修复后端下得到保留，但真实形成能控制仍未得到充分验证。

本轮核心目标：

**使用 P93 已有三个训练 Seed 的 Checkpoint，开展多目标形成能条件生成实验，判断 PRA-K2 是否具有超越 K2 的多目标条件控制能力。**

本轮不重新训练模型。

不修改模型架构。

不修改训练权重。

不修改 C2。

不修改 Tokenizer。

不修改 D20000。

不修改属性评价合同。

重点回答：

1. PRA-K2 是否能够响应不同形成能目标？
2. 是否只在 −1.0 eV/atom 附近有效？
3. PRA 是否影响 K2 原有的属性条件响应？
4. PRA-K2 是否改善四目标宏平均联合产出？
5. PRA 是否能够在保持结构生成优势的同时提高属性命中？
6. K2 是否比 PRA-MLE 更擅长属性控制？
7. PRA-K2 是否具有比 K2 更好的属性响应斜率？
8. 不同目标条件下，结构唯一性和库外新颖性是否保持？
9. ALIGNN 和 P0 是否支持相同结论？
10. 是否值得将 PRA-K2 作为论文第二创新点候选继续研究？

本轮只做已有 Checkpoint 的推理、重构和属性评价。

不进行新训练。

不进行 DFT。

最终允许结论：

- GO：有充分证据进入第二创新点最终验证。
- CONDITIONAL GO：存在多目标正向信号，但仍有重要限制。
- STOP：没有发现足够的多目标生成优势。
- BLOCKED：Checkpoint、条件输入或数据覆盖不足，无法开展有效验证。

不能为了得到 GO 修改评价标准。

---

# 二、历史实验恢复与数据合同

首先读取：

### P93

`experiments/P93_pra_k2_synergy_validation/`

重点：

- `reports/P93_protocol.md`
- `reports/P93_final_decision.md`
- `reports/P93_training_results.md`
- `reports/P93_generation_results.md`
- `reports/P93_equal_budget_results.md`
- `reports/P93_factorial_interaction_analysis.md`
- `reports/P93_second_innovation_recommendation.md`

恢复三个训练 Seed：

- 9301。
- 9302。
- 9303。

恢复四个实验臂：

- MLE。
- K2。
- PRA-MLE。
- PRA-K2。

必须读取每个 Seed、每个实验臂的：

- 最终选定 Checkpoint。
- Checkpoint SHA256。
- 独立开发集选步记录。
- 原始训练配置。
- 属性条件输入实现。
- 属性归一化参数。
- Tokenizer。
- PRA Pointer 配置。
- K2 Head 配置。

**必须使用 P93 已经选定的 Checkpoint，不得重新选步。**

如果不同 Seed 选择的训练 Step 不同，沿用原来的选步结果。

### P82

读取：

`experiments/P82_large_scale_conditional_control_replication/`

重点：

- `reports/P82_multitarget_condition_control.md`
- `reports/P82_condition_intervention_results.md`
- `reports/P82_training_and_checkpoint_selection.md`

恢复原始四目标条件评价协议。

### P96

读取：

`experiments/P96_component_aware_backend_repair/`

使用 P96 正式通过验收的重构后端。

必须记录：

- Git Commit。
- 后端版本。
- 数值精度。
- 几何优化合同。
- 合理性规则。
- 唯一 CIF 状态合同。
- StructureMatcher。
- 共同参考库版本。

P96 中的 PARAMETERIZED_FAMILY 和 UNDERDETERMINED 不能计入唯一 CIF 成功。

---

# 三、P97-A：多目标条件输入准入审计

这是正式生成前的第一道门。

不能直接假设 P93 Checkpoint 一定具备多目标条件控制能力。

必须先检查训练数据和模型条件输入。

## A1. 属性条件输入检查

读取 MatterGPT 的实际条件注入源码。

确定：

1. 形成能条件如何编码。
2. 条件向量维度。
3. 条件输入是否进入 Token Embedding。
4. 是否进入 Transformer Hidden States。
5. 是否通过独立 Condition Embedding 注入。
6. 是否存在属性归一化。
7. 归一化参数来自哪里。
8. 训练和推理是否使用完全相同的转换方式。

不得自行重新归一化目标。

不得将 eV/atom 直接当作模型实际输入值，除非源码明确如此。

## A2. 训练标签覆盖

读取 D20000 训练 Manifest。

统计训练标签：

- 最小形成能。
- 最大形成能。
- 均值。
- 标准差。
- 分位数。
- 不同目标窗口的训练结构数量。
- 不同组成下的标签覆盖。

对四个目标分别检查训练支持：

- −2.0 eV/atom。
- −1.5 eV/atom。
- −1.0 eV/atom。
- −0.5 eV/atom。

目标窗口：

±0.35 eV/atom。

判断每个目标是否属于训练数据充分覆盖的范围。

如果某个目标位于训练标签的稀疏区域：

标记为 LOW SUPPORT。

如果超出训练数据有效支持范围：

标记为 EXTRAPOLATION。

不能将外推成功与正常范围内的插值生成混为一谈。

## A3. Checkpoint 条件能力准入

验证：

- 模型确实接收属性条件。
- 不同目标条件能正确输入。
- 条件变化不会被错误忽略。
- Checkpoint 与 Tokenizer 一致。
- PRA 和 K2 配置完整。
- C2 可以正确接收模型输出。

如果发现 P93 训练时实际使用固定形成能条件，或者 Checkpoint 不支持多目标条件输入：

必须 BLOCKED。

不得通过临时修改模型结构制造多目标能力。

## A4. 准入报告

输出：

`reports/P97_condition_input_admission.md`

`reports/P97_training_label_support.csv`

如果四目标全部通过准入，进入正式实验。

如果部分目标不通过：

必须先冻结可评价目标集合和研究范围。

不能在看到正式结果后选择性删除表现不好的目标。

---

# 四、P97-B：四目标正式实验设计

目标形成能：

| 目标编号 | 目标形成能 | 命中窗口 |
|---|---:|---:|
| T1 | −2.0 eV/atom | ±0.35 |
| T2 | −1.5 eV/atom | ±0.35 |
| T3 | −1.0 eV/atom | ±0.35 |
| T4 | −0.5 eV/atom | ±0.35 |

四个目标必须使用相同的评价合同。

## B1. 模型实验臂

使用四种方法：

| 编号 | 方法 | 目的 |
|---|---|---|
| M0 | MLE | 原始训练对照 |
| M1 | K2 | 强训练基线 |
| M2 | PRA-MLE | 结构引用架构对照 |
| M3 | PRA-K2 | 主要研究对象 |

三个训练 Seed：

9301、9302、9303。

共：

4种方法 × 3个训练 Seed × 4个属性目标。

共48个模型目标组合。

## B2. 请求规模

每个：

- 模型。
- Seed。
- 形成能目标。

使用200条全新正式请求。

总请求数：

\[
4\times3\times4\times200=9600
\]

每个模型目标组合的200条请求使用独立、预先冻结的 Request Manifest。

同一 Seed、同一目标下四种模型使用相同请求条件和采样随机流。

同一模型、同一 Seed 的四个形成能目标尽可能使用配对采样 Seed，以便分析条件变化。

如果资源不足：

必须在正式请求 Manifest 冻结前统一缩减全部模型和目标的请求数。

不得只缩减某个模型或某个目标。

## B3. 请求冻结

正式生成前冻结：

- Request ID。
- 目标形成能。
- 采样 Seed。
- 模型 Seed。
- Checkpoint SHA256。
- C2 配置。
- Temperature。
- Top-k。
- Top-p。
- 最大 Token 数。
- EOS。
- 属性输入编码。

禁止根据正式生成结果调整参数。

---

# 五、P97-C：Checkpoint 多目标推理

复用 P93 Checkpoint。

不训练。

不微调。

不修改任何参数。

## C1. 统一推理条件

所有模型使用相同：

- 属性目标。
- Tokenizer。
- C2。
- Temperature。
- Top-k。
- Top-p。
- 最大415 Token。
- EOS。
- Pointer 候选集合规则。
- K2 主推理 Head。

注意：

K2 的辅助预测 Head 不得在正式推理中获得未来 Token。

PRA 只能访问当前前缀已经声明的节点。

四种方法使用相同的合法 Token 约束。

## C2. 条件输入检查

对每个目标，保存：

- 原始 eV/atom。
- 模型实际输入值。
- 条件 Embedding。
- 请求 ID。
- Checkpoint SHA256。

抽样核对不同目标是否确实进入模型。

不能出现：

四个目标在经过归一化后错误地映射为同一个条件值。

## C3. 生成日志

每条请求保存：

- 原始 Token 序列。
- SLICES。
- 形成能目标。
- 模型臂。
- Seed。
- 采样 Seed。
- C2 状态。
- EOS 状态。
- Parser 状态。
- 原生周期图证书。
- Pointer 状态（适用时）。
- 生成耗时。
- 失败原因。

所有失败进入正式分母。

---

# 六、P97-D：P96 后端下的统一结构评价

所有新生成的 SLICES 使用 P96 修复后的后端。

不得使用 P92/P93 旧版后端。

## D1. 统一重构合同

所有模型使用相同：

- Parser。
- 原生周期图验证。
- 矩阵构造。
- 多分量处理。
- 几何初始化。
- 数值精度。
- 几何优化器。
- 优化参数。
- 超时。
- CIF 写出。
- 合理性规则。
- StructureMatcher。
- 共同参考库。

## D2. 重构状态

严格区分：

- UNIQUE_CIF。
- PARAMETERIZED_FAMILY。
- UNDERDETERMINED。
- INVALID_STRUCTURE。
- NUMERIC_FAILURE。
- OPTIMIZATION_FAILURE。
- CELL_COLLAPSE。
- GEOMETRY_REJECTED。
- TIMEOUT。

只有 UNIQUE_CIF 才能进入唯一结构统计。

PARAMETERIZED_FAMILY 和 UNDERDETERMINED 均保留在请求分母中。

不得为了提高成功率任意设置断连分量相对位置。

## D3. 结构评价

统计：

- 原生图通过率。
- CIF 成功率。
- 几何合理率。
- 合理唯一率。
- 共同库外合理唯一率。
- 扩展库外合理唯一率。
- E2 覆盖。
- E3 覆盖。
- 结构重复率。
- 几何多样性。
- 组成多样性。
- 节点数量分布。

所有结构统计按四个目标分别报告。

---

# 七、P97-E：属性代理评价

主要评价器：

ALIGNN。

辅助评价器：

P0。

继续使用 P76R/P81/P82/P93 已经冻结的模型和评价合同。

不得临时修改评价器。

不得修改命中窗口。

不得重新训练代理模型。

## E1. 逐结构属性评价

对所有通过 UNIQUE_CIF 的结构：

运行已有 ALIGNN 和 P0。

记录：

- CIF SHA256。
- ALIGNN 预测形成能。
- P0 预测形成能。
- 目标形成能。
- 两个代理的预测差异。
- 是否命中各自目标窗口。

如果结构没有唯一 CIF：

不运行结构属性评价。

如果代理模型不支持某种结构输入：

标记为 EVALUATOR_UNSUPPORTED。

不得用缺失结果替换为未命中或命中。

正式联合产出中，失败和未决请求仍然留在总请求分母。

## E2. 主要指标

对每个目标、每个模型：

ALIGNN 联合产出率：

\[
Y_{\mathrm{joint}}=
\frac{
N_{\mathrm{reasonable,unique,novel,ALIGNN-hit}}
}{
N_{\mathrm{requests}}
}
\]

P0 联合产出率：

\[
Y_{\mathrm{P0}}=
\frac{
N_{\mathrm{reasonable,unique,novel,P0-hit}}
}{
N_{\mathrm{requests}}
}
\]

双代理同时命中率作为辅助指标：

\[
Y_{\mathrm{both}}=
\frac{
N_{\mathrm{ALIGNN-hit}\cap\mathrm{P0-hit}}
}{
N_{\mathrm{requests}}
}
\]

不能将两个代理视为真实 DFT。

不能因为两个代理同时命中就认定真实形成能已经得到验证。

---

# 八、P97-F：多目标控制能力分析

这是本轮最重要的研究部分。

不能只比较四个目标的联合产出率。

必须检查模型是否真正响应了条件变化。

## F1. 四目标联合产出

对四个模型分别计算：

- T1 联合产出。
- T2 联合产出。
- T3 联合产出。
- T4 联合产出。
- 四目标宏平均。
- 四目标标准差。

宏平均采用四目标等权：

\[
Y_{\mathrm{macro}}=
\frac{1}{4}\sum_{i=1}^{4}Y_i
\]

不得按各目标实际成功数量加权，否则容易让容易生成的目标主导宏平均。

## F2. 形成能响应斜率

分别使用 ALIGNN 和 P0 预测值计算：

\[
\hat E_i=f_\theta(c_i)
\]

对四个目标进行拟合：

\[
\hat E_i=\alpha+\beta E_i^{\mathrm{target}}
\]

报告：

- 斜率。
- 截距。
- R²。
- Spearman 相关。
- 各目标平均绝对偏差。

理想情况下：

\[
\beta\approx1
\]

但不能只根据斜率判断控制能力。

必须同时考虑：

- 目标窗口命中率。
- 结构合理率。
- 库外唯一率。
- 属性预测误差。

如果四个目标的平均预测形成能都集中在同一范围：

说明条件响应不足。

如果目标响应明显，但结构合理率显著下降：

说明存在条件控制与结构质量的权衡。

## F3. 目标区分能力

统计不同目标下的预测形成能分布。

检查：

- 均值是否随目标变化。
- 中位数是否随目标变化。
- 分布重叠程度。
- 目标间距离。
- 目标条件排序。

不能只根据模型输入值不同就认定生成模型利用了属性条件。

## F4. 属性命中漏斗

分别报告：

\[
P(\mathrm{hit}\mid\mathrm{reasonable})
\]

\[
P(\mathrm{hit}\mid\mathrm{reasonable,unique})
\]

\[
P(\mathrm{hit}\mid\mathrm{reasonable,unique,novel})
\]

以及全部请求分母下的联合产出率。

条件比例用于解释不同阶段的损失。

主要结论仍以全部请求分母的联合产出为准。

注意条件化分母可能带来选择偏差，不能将条件命中率直接解释为因果效应。

---

# 九、P97-G：属性条件交换实验

除了自由生成，还必须检查模型是否真正使用了属性条件。

复用 P82 的条件交换分析方法。

不重新训练。

## G1. Teacher-Forced Condition Swap

从 D20000 的独立验证集和测试集恢复符合条件的真实序列。

对于同一个真实 SLICES 序列和相同前缀：

分别输入：

- 正确形成能条件。
- 错误形成能条件。

使用相同模型计算：

\[
\Delta NLL=
NLL_{\mathrm{wrong}}-NLL_{\mathrm{correct}}
\]

分别统计：

- MLE。
- K2。
- PRA-MLE。
- PRA-K2。

三个 Seed 分别报告。

如果正确条件下 NLL 明显更低：

说明模型在 Teacher-Forced 条件下确实利用了属性信息。

但不能直接推断自由生成能力提高。

## G2. 条件置换

构建保持目标边际分布的条件置换对照。

确保：

- 真实序列不变。
- Prefix 不变。
- 模型参数不变。
- 只改变属性条件。

统计：

- NLL 差异。
- Token Accuracy 差异。
- 条件敏感性。
- 不同结构角色的变化。

如果条件置换几乎不影响输出：

说明条件信息可能没有被充分利用。

## G3. 条件响应分层

对以下 Token 位置分别统计条件变化：

- 节点声明。
- U 端点。
- V 端点。
- 周期标签。
- EOS。

检查属性条件是否主要影响部分 Token 类型。

如果模型内部 Logits 或 Hidden States 没有历史记录：

不允许新开 GPU Forward 来补齐本阶段。

标记 NOT AVAILABLE。

---

# 十、P97-H：PRA 与 K2 的多目标机制比较

这是判断 PRA-K2 是否值得继续作为第二创新点的关键。

对四个目标分别比较：

- MLE。
- K2。
- PRA-MLE。
- PRA-K2。

## H1. PRA 的结构作用

检查 PRA 相对对应基线是否改善：

- 合理唯一率。
- 库外合理唯一率。
- CIF 成功率。
- E2/E3 覆盖。
- 长距离节点引用。
- 不同目标下的结构多样性。

## H2. K2 的属性作用

检查 K2 相对 MLE 是否改善：

- ALIGNN 联合产出。
- P0 联合产出。
- 条件交换 NLL。
- 四目标响应斜率。
- 目标宏平均。

## H3. PRA-K2 的组合价值

重点比较：

PRA-K2 vs K2。

PRA-K2 vs PRA-MLE。

PRA-K2 vs MLE。

判断：

1. PRA 是否在四个目标上保持结构收益？
2. K2 是否在 PRA 条件下保持属性响应？
3. PRA-K2 是否改善多个目标，而不是只改善 T3？
4. 是否存在某些目标下的负向交互？
5. 组合的计算开销是否合理？

不能因为 PRA-K2 四目标平均分最高就认定其有协同作用。

本轮只进行跨目标描述性和 Seed 级比较。

不重新定义 P93 的原始交互效应。

---

# 十一、P97-I：统计分析与预注册

三个训练 Seed：

9301、9302、9303。

它们是本轮最重要的独立统计单位。

每个 Seed 内：

- 四个模型。
- 四个目标。
- 每个组合200条请求。

必须分别报告：

1. 每个 Seed 的结果。
2. 四目标宏平均。
3. Seed 级均值。
4. Seed 级标准差。
5. Seed 级95%区间。
6. 各目标请求级配对 Bootstrap。
7. 各目标方向一致性。

请求级 Bootstrap 仅表示请求波动。

不能把9600条请求当作9600个训练 Seed。

建议使用分层 Bootstrap：

先重采样训练 Seed，再在 Seed 内重采样配对请求。

由于只有三个训练 Seed，必须明确说明 Seed 级区间估计的不确定性。

主要终点：

**四目标 ALIGNN 联合产出宏平均。**

关键次要终点：

- 四目标 P0 联合产出宏平均。
- 四目标合理唯一率宏平均。
- 四目标库外合理唯一率宏平均。
- 形成能响应斜率。
- 正确条件相对错误条件的 NLL 改善。

所有主要终点在正式请求生成前冻结。

不设置事后3个百分点硬门槛。

收益大小、区间、方向一致性、结构质量和计算成本综合判断。

如果统计证据不足，标记 INCONCLUSIVE。

---

# 十二、P97-J：计算成本

本轮不训练模型。

但必须记录完整推理和评价成本。

统计：

- 模型加载时间。
- 每个请求的生成耗时。
- PRA Pointer 额外开销。
- K2 推理是否使用辅助 Head。
- KV Cache。
- 峰值显存。
- CIF 重构时间。
- ALIGNN 评价时间。
- P0 评价时间。
- CPU Worker 数。
- GPU 使用时间。

特别比较：

- K2。
- PRA-MLE。
- PRA-K2。

判断 PRA-K2 相对 K2 的额外推理成本是否仍约为11.8%。

不得将模型训练阶段的 K2 辅助 Loss 计算成本算进纯推理延迟。

如果某个方法的额外计算来自 Pointer Memory，单独报告。

输出：

`reports/P97_inference_and_evaluation_cost.md`

---

# 十三、P97-K：最终研究决策

本轮不预设 PRA-K2 必须胜过 K2。

根据结果区分四种情况。

## 情况一：PRA-K2 在四目标上全面改善

如果：

- 四目标宏平均提高。
- 多个目标方向一致。
- 条件响应更好。
- 合理唯一率不退化。
- 库外新颖性保持。
- P0 没有明显反向结果。

则：

GO。

允许进入第二创新点最终验证。

## 情况二：PRA-K2 只改善部分目标

例如：

- T3 提高。
- T1/T2/T4 持平或下降。

则：

CONDITIONAL GO。

研究其适用目标范围，不宣称普遍多目标优势。

## 情况三：结构质量提高，但属性响应没有改善

则：

保留 PRA 为结构生成增强模块。

K2 继续作为训练基线。

不将 PRA-K2 定为第二创新点。

## 情况四：四目标都没有明确收益

则：

STOP。

结束当前 PRA-K2 多目标控制路线。

不通过继续调节温度、Pointer Gate 或 MTP 权重无限挽救。

---

# 十四、P97-L：资源与服务器

服务器：

`compute-2`

优先物理 GPU：

**0、6。**

共享模式。

允许和其他任务共享。

不得独占 GPU。

不得终止其他进程。

不得修改其他任务配置。

本轮不训练。

GPU 总预算上限：

**4 GPU·h。**

建议：

| 阶段 | GPU预算 |
|---|---:|
| Checkpoint加载与推理准备 | 0.3 |
| 9600条多目标生成 | 1.5 |
| ALIGNN/P0评价 | 1.2 |
| 必要的推理复核 | 0.5 |
| 预留 | 0.5 |
| 合计 | 4.0 |

以上为预算上限。

如果实际成本更低，不必消耗完。

CPU：

- P96重构。
- CIF解析。
- StructureMatcher。
- 数据去重。
- 统计分析。
- Bootstrap。

GPU：

- MatterGPT生成。
- ALIGNN/P0推理（如果实际实现需要GPU）。

启动前执行：

```bash
hostname
nvidia-smi
nvidia-smi -L
nvidia-smi pmon -c 1
lscpu
free -h
df -h
```

执行纪律：

- 不独占GPU。
- 不终止其他任务。
- 不修改其他任务配置。
- 支持断点续传。
- 每个Seed、模型、目标独立日志。
- 不自动申请额外GPU预算。
- 不重新训练Checkpoint。

如果预算不足：

优先保证四目标完整配对。

不得只运行表现最好的模型或目标。

如果不能完成9600条请求，必须在正式请求开始前统一调整规模。

---

# 十五、P97-M：交付目录

新建：

`experiments/P97_multitarget_pra_k2_validation/`

P14—P96全部历史文件只读。

核心报告：

1. `reports/P97_condition_input_admission.md`
2. `reports/P97_training_label_support.md`
3. `reports/P97_protocol.md`
4. `reports/P97_generation_results.md`
5. `reports/P97_multitarget_control_analysis.md`
6. `reports/P97_condition_swap_results.md`
7. `reports/P97_structure_property_tradeoff.md`
8. `reports/P97_proxy_disagreement.md`
9. `reports/P97_inference_and_evaluation_cost.md`
10. `reports/P97_three_seed_analysis.md`
11. `reports/P97_final_decision.md`

核心CSV：

- `reports/P97_experiment_summary.csv`
- `reports/P97_per_target_results.csv`
- `reports/P97_per_seed_results.csv`
- `reports/P97_condition_response.csv`
- `reports/P97_condition_swap.csv`
- `reports/P97_structure_results.csv`
- `reports/P97_proxy_results.csv`

保存：

- Checkpoint SHA256。
- 配置。
- Request Manifest。
- 采样 Seed。
- 形成能条件输入。
- 原始 SLICES。
- CIF。
- P96重构状态。
- StructureMatcher。
- ALIGNN/P0结果。
- 失败记录。
- GPU/CPU资源账本。
- SHA256SUMS。

---

# 十六、最终必须提供的结果表

## 表一：四目标正式生成结果

| 方法 | Seed | −2.0 | −1.5 | −1.0 | −0.5 | 四目标宏平均 |
|---|---|---:|---:|---:|---:|---:|
| MLE | 9301 | | | | | |
| MLE | 9302 | | | | | |
| MLE | 9303 | | | | | |
| K2 | 9301 | | | | | |
| K2 | 9302 | | | | | |
| K2 | 9303 | | | | | |
| PRA-MLE | 9301 | | | | | |
| PRA-MLE | 9302 | | | | | |
| PRA-MLE | 9303 | | | | | |
| PRA-K2 | 9301 | | | | | |
| PRA-K2 | 9302 | | | | | |
| PRA-K2 | 9303 | | | | | |

主指标：

ALIGNN联合产出率。

P0另表报告。

## 表二：结构质量

| 方法 | 目标 | 合理率 | 合理唯一率 | 库外合理唯一率 | E2覆盖 | E3覆盖 |
|---|---|---:|---:|---:|---:|---:|
| MLE | 四目标分别报告 | | | | | |
| K2 | 四目标分别报告 | | | | | |
| PRA-MLE | 四目标分别报告 | | | | | |
| PRA-K2 | 四目标分别报告 | | | | | |

## 表三：属性条件响应

| 方法 | 评价器 | 响应斜率 | R² | Spearman | 四目标MAE | 命中宏平均 |
|---|---|---:|---:|---:|---:|---:|
| MLE | ALIGNN | | | | | |
| K2 | ALIGNN | | | | | |
| PRA-MLE | ALIGNN | | | | | |
| PRA-K2 | ALIGNN | | | | | |
| 各方法 | P0 | | | | | |

## 表四：条件交换

| 方法 | Seed | 正确条件NLL | 错误条件NLL | NLL差值 | 条件响应 |
|---|---|---:|---:|---:|---|
| MLE | | | | | |
| K2 | | | | | |
| PRA-MLE | | | | | |
| PRA-K2 | | | | | |

## 表五：成本

| 方法 | 请求数 | 平均生成耗时 | P95耗时 | GPU时间 | CIF重构耗时 | 代理评价耗时 |
|---|---:|---:|---:|---:|---:|---:|
| MLE | | | | | | |
| K2 | | | | | | |
| PRA-MLE | | | | | | |
| PRA-K2 | | | | | | |

---

# 十七、最终必须回答的20个问题

1. P93 Checkpoint 是否具备真正的多目标属性条件输入能力？
2. 四个目标是否位于训练标签有效覆盖范围？
3. 哪个目标的训练标签最稀缺？
4. PRA-K2 是否能够区分四个形成能目标？
5. PRA-K2 的四目标宏平均是否超过 K2？
6. PRA-K2 是否只在 −1.0 eV/atom 附近有效？
7. K2 是否比 MLE 具有更强的条件响应？
8. PRA 是否影响 K2 的属性条件响应？
9. PRA-MLE 是否能够保持结构生成优势？
10. PRA-K2 是否保持合理唯一率？
11. PRA-K2 是否保持库外合理唯一率？
12. PRA-K2 是否提高属性命中？
13. ALIGNN 和 P0 是否给出一致结论？
14. 正确条件相对错误条件的 NLL 是否明显改善？
15. 条件交换是否证明模型真正利用了属性条件？
16. 属性条件是否影响不同结构 Token 的预测？
17. 不同目标下的生成质量是否存在明显权衡？
18. PRA-K2 的额外推理成本是否合理？
19. 是否值得将 PRA-K2 作为第二创新点候选？
20. 下一步是否应该开展 PRA 的针对性架构改进或最终论文验证？

---

# 十八、研究纪律

- 不修改 P93 Checkpoint。
- 不修改 P96重构后端。
- 不修改 C2。
- 不修改 Tokenizer。
- 不修改 D20000。
- 不修改训练数据划分。
- 不修改形成能目标。
- 不修改目标窗口。
- 不修改合理性阈值。
- 不修改共同参考库。
- 不重新训练。
- 不使用伪标签。
- 不使用未来 Token。
- 不允许 Pointer 访问未来节点。
- 不允许 K2 Head 访问未来 Pointer Memory。
- 不根据正式测试结果调整 Temperature。
- 不根据正式测试结果调整 Pointer Gate。
- 不根据正式测试结果选步。
- 不把请求级 Bootstrap 当作 Seed 级区间。
- 不把 ALIGNN/P0称为真实DFT。
- 不将代理命中直接称为真实材料属性命中。
- 不将缺少唯一CIF的结构计入合理唯一率。
- 不删除失败请求。
- 不混合不同实验轮次的请求作为新的确认性样本。
- 不超过4 GPU·h。
- 不独占GPU。
- 不终止其他任务。
- 保留所有阴性结果。
- 所有结论必须有原始逐请求证据支持。

---

# 十九、开始执行

现在正式启动 P97。

使用：

`compute-2`

物理 GPU：

`0、6`

共享模式。

第一阶段：

1. 恢复 P93 三个 Seed 的四组 Checkpoint。
2. 核验 Checkpoint SHA256。
3. 检查多目标属性条件输入。
4. 检查 D20000 标签支持范围。
5. 冻结四目标实验合同。

第二阶段：

1. MLE 四目标推理。
2. K2 四目标推理。
3. PRA-MLE 四目标推理。
4. PRA-K2 四目标推理。
5. 完成9600条配对请求。
6. 使用 P96 后端重构。
7. 运行 ALIGNN/P0。
8. 保留全部失败和未决结构。

第三阶段：

1. 四目标联合产出分析。
2. 属性响应斜率。
3. 条件交换 NLL。
4. 结构质量分层。
5. ALIGNN/P0分歧。
6. Seed级统计。
7. 推理成本分析。

第四阶段：

1. 判断 PRA-K2 是否具有真正多目标控制优势。
2. 判断 PRA 是否在不同目标下保留结构收益。
3. 判断 K2 是否增强属性条件响应。
4. 决定 PRA-K2 是否值得作为第二创新点候选。
5. 给出下一阶段算法研究建议。

如果条件输入准入不通过：

立即停止多目标正式实验，保留审计结果。

如果某个目标标签覆盖不足：

如实标记，不得将外推结果解释为正常插值能力。

如果资源不足：

在正式请求冻结前统一缩小所有实验臂请求数。

不得只选择表现较好的目标或模型。

最终目标：

**通过四目标、三训练Seed、统一C2和P96重构合同，确认PRA-K2是否真正具备比K2更好的属性条件晶体生成能力，并决定它是否可以进入硕士论文第二核心创新点的最终验证。**