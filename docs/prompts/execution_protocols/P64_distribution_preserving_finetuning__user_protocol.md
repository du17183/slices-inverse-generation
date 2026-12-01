# P64-DPFT：生成分布保持与微调退化诊断
# Distribution-Preserving Fine-Tuning for MatterGPT

## 一、研究目标

项目目录：

`@PROJECT_ROOT@`

毕业论文：

《基于深度学习的材料逆向生成》

本阶段重点研究：

- Pretrained Model Preservation。
- Fine-tuning Distribution Shift。
- Model Weight Interpolation。
- Task Vector。
- Layer-wise Parameter Fusion。
- Conditional Generation。
- Catastrophic Forgetting。

允许复现已有成熟算法，再针对 MatterGPT 的条件生成机制进行修改。

当前第一核心算法候选：

**C2：动态端点引用与闭合预算约束解码。**

当前第二核心算法：

尚未确定。

标准 K2 MTP 保留为强训练基线，TLS 保留为独立待复验候选。

P63 标准 EML 已经 STOP，不启动 EML+K2 联合训练。

本阶段不再围绕 EML 修改 Loss。

新的研究问题是：

**为什么 MatterGPT 继续训练后，训练集外合理唯一结构产出明显下降？能否在保留预训练模型生成能力的同时，获得微调带来的属性条件学习收益？**

优先复现 WiSE-FT，研究预训练权重和微调权重之间的性能折中。

本轮只利用已有 Checkpoint，不重新训练模型。

---

# 二、历史实验审计

首先读取：

`experiments/P63_eml_multiseed_mechanism_attribution/`

重点文件：

- `reports/P63_final_decision.md`
- `reports/P63_key_result_tables.md`
- `reports/P63_experiment_summary.csv`
- `reports/P63_finetuning_distribution_shift.md`
- `reports/P63_training_results.md`
- `reports/P63_frozen_baseline_comparison.md`
- `reports/P63_k2_baseline_comparison.md`
- `reports/P63_property_control.md`
- `reports/P63_equal_compute_analysis.md`
- `reports/P63_unique_yield_statistics.md`

实际文件名以服务器为准。

同时读取：

- P27：预训练与属性微调。
- P30：C2 约束解码。
- P36/P37：蒸馏实验。
- P46：K2 三 Seed 实验。
- P48：W3 固定辅助权重。
- P62：TLS 和 EML。
- P63：EML 三 Seed 复验。

## 2.1 已有核心证据

P63 的 C2 训练集外合理唯一率：

| 方法 | 三 Seed 均值 |
|---|---:|
| 冻结 MatterGPT | 88.07% |
| K2 MTP | 84.80% |
| Hard-Min | 76.47% |
| EML | 76.20% |
| Fixed-Best | 75.93% |
| 多视图 MLE | 73.73% |
| 原序 MLE | 69.73% |

相对冻结 MatterGPT：

- 原序 MLE：−18.33 pp。
- 多视图 MLE：−14.33 pp。
- EML：−11.87 pp。
- K2：−3.27 pp。

这些结果说明继续训练后，新颖结构产出出现退化。

但不能直接认定原因一定是灾难性遗忘。

需要区分：

1. 数据分布过窄。
2. 微调学习率过高。
3. 训练步数过多。
4. 模型概率分布过度集中。
5. 结构重复率增加。
6. 训练集结构复现增加。
7. 属性条件与结构生成能力之间的冲突。
8. 采样温度与模型概率校准发生变化。
9. C2 约束对微调模型的影响发生变化。
10. 不同模型实际接触的训练数据存在差异。

上述原因均需要证据支持，不能预先认定。

---

# 三、P64-A：复现成熟算法

## A1. WiSE-FT

论文：

Robust Fine-Tuning of Zero-Shot Models。

CVPR 2022。

https://openaccess.thecvf.com/content/CVPR2022/html/Wortsman_Robust_Fine-Tuning_of_Zero-Shot_Models_CVPR_2022_paper.html

官方代码入口：

https://github.com/mlfoundations/wise-ft

重点核查：

- Pretrained Checkpoint。
- Fine-tuned Checkpoint。
- Weight-space Ensemble。
- 权重插值实现。
- 参数匹配。
- 插值系数选择。
- 分布内与分布外性能折中。
- 与普通 Early Stopping 的区别。

必须实际复现其核心权重插值机制。

不要求重新训练原论文视觉模型。

明确标记为机制级复现及 MatterGPT 领域适配，而非原论文完整性能复现。

## A2. L2-SP

论文：

Explicit Inductive Bias for Transfer Learning with Convolutional Networks。

ICML 2018。

https://proceedings.mlr.press/v80/li18a.html

研究：

\[
L_{\mathrm{L2-SP}}
=
L_{\mathrm{task}}
+
\lambda\|\theta-\theta_0\|_2^2
\]

重点分析：

- 以预训练参数作为正则化中心。
- 与普通 Weight Decay 的区别。
- 与训练结束后的权重插值的区别。
- 是否适合 MatterGPT。
- 是否可以与 K2 联合训练。

本轮只完成源码和数学机制审计，不启动 L2-SP 训练。

## A3. 预训练数据回放

参考：

Scaling Laws for Forgetting During Finetuning with Pretraining Data Injection。

ICML 2025。

https://machinelearning.apple.com/research/scaling-laws

同时核查：

- Learning without Forgetting。
- Replay-based Fine-tuning。
- KL-Regularized Fine-tuning。
- Fisher-weighted Model Merging。
- Layer-wise Model Merging。
- Task Arithmetic。
- Parameter-efficient Fine-tuning。

重点与历史 P27、P36、P37 进行机制去重。

不能将已有分层权重融合、参数正则化或数据回放直接宣称为原创算法。

输出：

`reports/P64_source_code_audit.md`

`reports/P64_historical_mechanism_audit.md`

`reports/P64_novelty_boundary.md`

---

# 四、P64-B：微调退化原因分析

这是本轮最重要的前置任务。

优先复用 P63 已经保存的中间 Checkpoint 和诊断结果。

## B1. Checkpoint 清单

检查三个 Seed：

- Seed101。
- Seed102。
- Seed103。

每个 Seed 优先恢复：

- Step0。
- Step250。
- Step500。
- Step1000。
- Step1500。
- Step2000。

主要分析：

- 原序 MLE。
- 多视图 MLE。
- Hard-Min。
- EML。
- K2。

缺失 Checkpoint 明确标记，不擅自重新训练补齐。

## B2. 生成能力变化

统一分析：

- C0 合理率。
- C2 合理率。
- 合理唯一率。
- 训练集外合理唯一率。
- 训练集结构匹配率。
- 重复结构比例。
- 几何多样性。
- 组成分布多样性。
- 形成能代理 MAE。
- 全请求有效属性命中率。

绘制：

横轴为训练更新步数，纵轴为上述指标。

重点回答：

1. 新颖性从什么时候开始下降？
2. 是否存在更好的 Early Stopping Checkpoint？
3. 属性控制能力是否随着训练改善？
4. 新颖性下降是否伴随训练结构复现增加？
5. K2 为什么比 MLE 更接近冻结模型？
6. C0 与 C2 的变化是否一致？

如果已有 P63 诊断数据足够，直接复用。

如果缺少关键指标，使用独立开发请求进行有限补充生成。

## B3. 概率分布变化

在固定验证 Prefix 上比较冻结模型与微调模型。

计算：

\[
D_{\mathrm{KL}}
\left(
p_{\theta_0}(\cdot|s_{<t},c)
\|
p_{\theta}(\cdot|s_{<t},c)
\right)
\]

分别报告：

- 原始 Token 分布 KL。
- C2 合法集合内重新归一化后的 KL。
- Token Entropy。
- Top-1 Probability。
- EOS Probability。
- U/V 端点概率。
- 周期标签概率。
- 不同序列阶段的分布变化。

必须使用相同上下文进行比较。

Teacher Forcing 上的预测分布 KL 不能直接称为完整晶体生成分布 KL。

## B4. 属性条件响应能力

这个指标必须补充。

不能默认微调提高了属性控制能力。

在相同模型上使用不同目标形成能条件，统计：

- 生成结构的代理形成能分布。
- 目标值与生成属性之间的相关性。
- 生成属性对条件变化的响应斜率。
- 分目标窗口命中率。
- 全请求有效命中率。
- 代理 MAE。

在开发集上增加条件打乱或固定条件对照，判断模型是否真正利用目标属性，而不是仅生成相似组成和结构。

所有形成能目标必须处于已审计的模型适用范围。

不得利用测试 CIF 或目标结构。

必须检查 P0 属性代理是否过度依赖元素组成，是否有足够可信的条件区分能力。

如果代理模型无法可靠区分这些属性目标，不得基于代理指标宣称逆向生成能力改善。

输出：

`reports/P64_finetuning_degradation_analysis.md`

`reports/P64_checkpoint_trajectory.md`

`reports/P64_probability_distribution_shift.md`

`reports/P64_property_condition_response.md`

---

# 五、P64-C：标准 WiSE-FT 权重插值

本轮第一项实际算法实验。

设：

\[
\theta_0
\]

为冻结 MatterGPT 参数。

\[
\theta_{\mathrm{FT}}
\]

为对应微调模型参数。

定义微调 Task Vector：

\[
\Delta\theta
=
\theta_{\mathrm{FT}}-\theta_0
\]

融合模型：

\[
\theta_\alpha
=
\theta_0+\alpha\Delta\theta
\]

其中：

\[
\alpha\in\{0,0.25,0.5,0.75,1.0\}
\]

## C1. 微调权重来源

优先使用：

1. P63 原序 MLE。
2. P63 K2 MTP。

两类方法代表：

- 生成退化比较明显的普通微调模型。
- 当前最强微调模型。

使用三个已有训练 Seed 的最终 Checkpoint。

EML 和 Hard-Min 仅用于必要的诊断，不展开全部插值组合。

## C2. 参数兼容性

必须严格检查：

- Tokenizer。
- Vocabulary。
- Transformer Backbone。
- 参数名称。
- 参数形状。
- Property Conditioning。
- LM Head。
- Token Embedding。
- Position Embedding。
- Normalization。
- 权重共享。
- 非浮点 Buffer。

对于 K2：

必须确认额外 MTP Head 是否参与实际推理。

只对具有明确对应关系的共享参数进行插值。

不得随意将新增 MTP Head 参数映射到原始 MatterGPT。

不能静默忽略无法匹配的共享参数。

如果两个 Checkpoint 不具备相同参数语义，不允许强行融合。

## C3. 数值正确性

要求：

- α=0 对应冻结模型。
- α=1 对应实际微调模型的生成路径。
- 两端的参数及 Logits 等价性通过验证。
- 插值优先使用 FP32。
- 正确恢复模型原始推理精度。
- 保持参数共享关系。
- 不修改原始 Checkpoint。

对于新增模块和不同 Buffer，必须提前冻结处理规则。

## C4. 开发阶段

使用独立开发请求测试 α 网格。

建议：

每个 Seed、每种微调来源、每个内部插值系数使用100至150条 C2 请求。

α=0 和 α=1 的相同生成结果可以共享，不能重复计算并当作独立证据。

重点检查：

- 新颖性是否接近冻结模型。
- 属性控制是否优于冻结模型。
- 几何多样性是否改善。
- 是否存在可重复的性能折中区域。

不能直接从正式测试结果选择 α。

输出：

`reports/P64_weight_interpolation_implementation.md`

`reports/P64_checkpoint_compatibility.md`

`reports/P64_wiseft_development_results.md`

---

# 六、P64-D：建立强基线

不能仅与微调后的 MLE 比较。

至少设置以下对照：

| 编号 | 方法 | 目的 |
|---|---|---|
| A0 | 冻结 MatterGPT | 最强实际生成基线 |
| A1 | 原序 MLE Step2000 | 普通微调基线 |
| A2 | K2 Step2000 | 强训练基线 |
| A3 | Early Stopping | 排除只是训练时间过长 |
| A4 | 冻结模型温度调整 | 排除概率尖锐程度变化 |
| A5 | 标准 WiSE-FT | 成熟权重融合基线 |
| A6 | 分层权重融合 | 新算法候选 |
| A7 | 匹配参数偏移量的全局融合 | 排除简单更新幅度差异 |

## D1. Early Stopping

在开发集上从已有中间 Checkpoint 中选择：

- Step250。
- Step500。
- Step1000。
- Step1500。

与 WiSE-FT 使用相同的开发评价目标。

不能在正式测试后选择最佳训练步数。

重点回答：

WiSE-FT 是否优于简单的少训练一些步骤？

## D2. Temperature Control

冻结 MatterGPT 参数不变。

仅调整 Sampling Temperature。

建议在原始温度附近冻结少量对照，例如原温度的：

- 0.8倍。
- 1.0倍。
- 1.2倍。

具体范围以历史生成配置和开发集为准。

其他 Sampling 参数保持一致。

如果调整温度就能实现与权重融合相同的效果，不能把融合收益全部归因于分布保持机制。

所有正式温度和插值系数必须在开发阶段选定。

## D3. 公平比较

所有方法使用：

- 相同目标条件。
- 相同请求组。
- 相同结构重构。
- 相同新颖性参考库。
- 相同 StructureMatcher。
- 相同 CPU 超时处理。
- 相同 C0/C2。

除明确研究 Sampling Temperature 的 A4 外，不改变采样参数。

---

# 七、P64-E：分层生成分布保持融合

这是本轮潜在算法改进。

英文暂定：

**Layer-wise Distribution-Preserving Weight Interpolation，LDWI。**

标准 WiSE-FT 对所有参数使用同一个 α：

\[
\theta_\alpha
=
\theta_0+\alpha\Delta\theta
\]

分层方法对不同参数组使用不同 α：

\[
\theta^{(g)}
=
\theta_0^{(g)}
+
\alpha_g\Delta\theta^{(g)}
\]

## E1. 参数组审计

按照实际 MatterGPT 源码划分：

- Property Conditioning。
- Token Embedding。
- Transformer Backbone。
- Normalization。
- LM Head。

必须检查哪些模块独立，哪些参数共享。

如果 MatterGPT 不存在独立可分离的属性编码模块，不得虚构该模块。

第一版最多研究两个主要功能参数组。

优先考虑：

1. 属性条件相关参数。
2. 通用序列生成参数。

不能对每一个 Transformer Layer 分别搜索最优系数。

避免在小开发集上过拟合大量融合超参数。

## E2. 参数偏移诊断

计算：

\[
r_g=
\frac{
\|\theta_{\mathrm{FT}}^{(g)}-\theta_0^{(g)}\|_2
}{
\|\theta_0^{(g)}\|_2+\epsilon
}
\]

同时记录：

- 各参数组变化范数。
- 参数组规模。
- 不同训练阶段的变化。
- 不同 Seed 的一致性。
- 参数变化与固定 Prefix KL 的关系。

参数变化大不等于该模块更重要。

不能仅根据权重范数确定分层系数。

## E3. 单模块恢复实验

在微调模型上，将一个参数组恢复到冻结起点。

其他参数保持微调状态。

观察：

- 新颖性变化。
- 属性响应变化。
- 几何多样性变化。
- 固定 Prefix KL。
- C2 合法性变化。

必须分别记录模块恢复可能造成的跨层参数失配。

不能把单模块恢复的结果解释为严格的因果功能分解。

## E4. 分层融合策略

仅当开发数据表明不同参数组存在稳定、可解释的差异时，才运行 A6。

候选：

\[
\theta_{\mathrm{condition}}
=
\theta_{0,\mathrm{condition}}
+
\alpha_c\Delta\theta_{\mathrm{condition}}
\]

\[
\theta_{\mathrm{backbone}}
=
\theta_{0,\mathrm{backbone}}
+
\alpha_b\Delta\theta_{\mathrm{backbone}}
\]

研究不同融合系数是否能够：

- 保留属性条件学习。
- 减少结构生成分布退化。

不预先认定必须满足 αc 大于 αb。

该假设需要实际验证。

第一版最多测试4种分层组合。

## E5. 排除简单参数幅度因素

对 A6 构造全局匹配对照 A7。

例如匹配总体更新范数：

\[
\alpha_{\mathrm{norm}}
=
\frac{
\sqrt{\sum_g
\alpha_g^2\|\Delta\theta^{(g)}\|_2^2}
}{
\|\Delta\theta\|_2
}
\]

使用对应的全局融合模型进行比较。

另外在预算允许时构造：

- 交换两个功能参数组融合系数的对照。
- 参数规模匹配的非功能分组对照。

验证收益是否真正来自特定模块的差异化保留，而不是整体参数变化幅度更小。

如果 A6 无法超过 A5/A7，则不能宣称分层机制具有独立价值。

输出：

`reports/P64_parameter_group_audit.md`

`reports/P64_layerwise_interpolation.md`

`reports/P64_module_restoration_analysis.md`

`reports/P64_matched_norm_control.md`

---

# 八、P64-F：正式生成验证

开发阶段结束后冻结全部配置。

不得根据正式测试结果修改插值系数、参数分组、Temperature 或 Checkpoint。

## F1. 正式候选

优先保留：

- 冻结 MatterGPT。
- 原序 MLE。
- K2。
- 最强 Early Stopping。
- 最强冻结温度对照。
- 标准 WiSE-FT。
- 分层融合候选。
- 匹配更新范数的全局融合。

如果分层融合在开发阶段没有正向机制证据，不进入正式实验。

## F2. 三个已有训练 Seed

利用 P63：

- Seed101。
- Seed102。
- Seed103。

本轮不重新训练。

对于融合算法，三个 Seed 表示三个独立微调权重来源。

但由于融合算法是在这些已有模型上开发的，不能将结果称为全新独立训练确认。

若获得正式收益，后续再使用新的训练 Seed 确认。

## F3. 请求规模

每个主要模型和 Seed：

- C2：500条。
- C0：500条。

资源不足时，在揭盲前统一降低至300条。

主要确认任务为 C2。

所有正式请求使用未参与 P64 开发选择的新 Sampling Seed。

冻结模型针对不同请求流的结果不能被计为独立训练重复。

## F4. 评价协议

继续使用 P28 修复后的 C0 和 P30 冻结 C2。

统一：

- Sampling 配置。
- CIF 重构。
- 合理性检查。
- StructureMatcher。
- 几何指纹。
- P0 属性代理。
- CPU Worker。
- 超时规则。

所有失败请求进入分母。

本轮新颖性主口径沿用 P63 已审计的1,903个参考结构。

如果能够获得更完整的模型训练结构参考库，可以提供额外敏感性分析，但不能在正式测试过程中更换主参考库。

明确：

相对1,903个参考结构的新颖性，不等于相对 MatterGPT 全部历史预训练数据的新颖性。

---

# 九、评价指标

本轮评价目标必须围绕冻结模型尚未解决的实际问题。

## 9.1 主要指标

### 新颖结构产出

\[
Y_{\mathrm{novel}}
=
\frac{
N_{\mathrm{reasonable,unique,novel}}
}{
N_{\mathrm{requests}}
}
\]

### 全请求有效属性命中率

\[
H_{\mathrm{target}}
=
\frac{
N_{\mathrm{reasonable,target-hit}}
}{
N_{\mathrm{requests}}
}
\]

### 新颖唯一属性命中产出率

\[
Y_{\mathrm{joint}}
=
\frac{
N_{\mathrm{reasonable,unique,novel,target-hit}}
}{
N_{\mathrm{requests}}
}
\]

第三项尤其重要。

它直接评价：

**模型是否产生了更多既合理、新颖、唯一，又满足目标属性窗口的结构。**

属性命中仍然属于代理评价。

必须提前冻结属性窗口和缺失预测处理规则。

不能将代理属性命中称为真实 DFT 命中。

## 9.2 辅助指标

- SLICES 合法率。
- CIF 重构成功率。
- 合理率。
- 合理唯一率。
- 训练集匹配率。
- 生成重复率。
- 几何平均距离。
- 最近邻几何距离。
- 独立角度指纹。
- 组成分层多样性。
- 代理形成能 MAE。
- 属性条件响应斜率。
- 实际生成吞吐。

## 9.3 性能折中曲线

绘制：

1. 新颖唯一率 vs 属性有效命中率。
2. 新颖唯一率 vs 几何多样性。
3. 新颖唯一率 vs 代理形成能 MAE。
4. 插值系数 vs 结构产出。
5. 训练步数 vs 结构产出。
6. 参数分布偏移 vs 结构产出。

重点分析是否存在优于冻结模型和微调模型的 Pareto 区域。

不能仅因为融合模型介于两个模型之间，就认定存在有效改进。

---

# 十、统计与预注册门槛

在正式确认前冻结：

`reports/P64_preregistered_analysis.md`

以下门槛为建议，必须结合开发数据和统计功效提前冻结，不得在正式结果揭盲后修改。

## 10.1 第一条研究路线：改善逆向生成

将新颖唯一属性命中产出率作为主要终点。

相对冻结 MatterGPT：

- 新颖唯一属性命中产出率提高至少3 pp。
- 配对统计支持正向收益。
- 训练集外合理唯一率下降不超过2 pp。
- 合理率下降不超过2 pp。
- 主要几何多样性至少保留95%。
- 代理 MAE 恶化不超过0.05 eV/atom。

前提是 P0 属性代理能够支持可靠的目标区分。

如果代理不具备可靠性，本路线标记为评价证据不足，而不是自动通过。

## 10.2 第二条研究路线：改善结构生成

如果开发数据支持新颖性直接提升，可以将该路线作为预注册的独立次要假设。

相对冻结 MatterGPT：

- 训练集外合理唯一率提高至少3 pp。
- 配对统计支持正向收益。
- 属性有效命中率非劣效。
- 几何与合理率护栏通过。

两条路线同时检验时必须进行多重比较控制。

不得根据正式测试结果临时选择更容易通过的主要终点。

## 10.3 独立算法机制门

分层融合必须证明其优于：

- 标准 WiSE-FT。
- Early Stopping。
- 冻结模型温度调整。
- 匹配更新范数的全局融合。

建议将主要终点额外提高2 pp作为实际意义门槛。

具体门槛在确认前冻结。

如果普通 WiSE-FT 已经达到相同效果：

保留标准算法适配结果。

不强行开发或宣传分层算法。

## 10.4 统计要求

沿用 P63 已修复的集合级统计协议。

报告：

- 每个 Seed 结果。
- 跨微调权重来源的平均差值。
- Seed 间差异。
- 请求组配对统计。
- 无放回子采样敏感性分析。
- 固定请求规模下的唯一产出。

不能把多个 Seed 的全部请求当作独立训练重复。

不能将未显著差异直接解释为等价。

---

# 十一、GO / CONDITIONAL GO / STOP

## GO：允许进一步研究生成分布保持训练

要求：

1. 确认存在可重复的微调性能退化现象。
2. 权重插值能够改善该问题。
3. 相对冻结模型取得实际额外收益。
4. 优于简单 Early Stopping 和温度调整。
5. 主要质量护栏通过。
6. 分层融合具有独立机制证据，或成熟算法适配本身存在足够实用价值。

后续可以进入 L2-SP、KL-Regularized Fine-tuning 或分层参数正则化训练。

但本轮不自动启动新训练。

## CONDITIONAL GO

如果权重融合：

- 明显优于微调模型。
- 基本恢复冻结模型的新颖性。
- 属性控制出现正向信号。
- 但区间或评价器证据不足。

允许针对具体问题进行一次独立复验。

不能直接宣布第二创新点成立。

## STOP

如果：

- 最佳结果始终出现在 α=0。
- 融合只恢复冻结模型能力，没有任何额外收益。
- Early Stopping 已经达到更好的结果。
- 温度调整可以解释全部收益。
- 分层融合不优于标准全局融合。
- 属性评价器不足以支持研究结论。
- 所有候选仍然低于冻结强基线。

停止当前 DPFT 融合配置。

需要区分：

- 算法假设未获支持。
- 属性评价证据不足。
- 工程兼容性失败。
- 计算预算不足。

不能将这些不同情况都归为整个算法家族无效。

---

# 十二、P65 后续训练算法预案

本轮只制定预案，不启动。

只有 P64 给出明确正向证据后才考虑：

## 12.1 标准 L2-SP

\[
L=L_{\mathrm{MLE}}
+\lambda\|\theta-\theta_0\|_2^2
\]

## 12.2 K2 + L2-SP

\[
L=L_{\mathrm{MLE}}
+\beta L_{\mathrm{MTP}}
+\lambda\|\theta-\theta_0\|_2^2
\]

## 12.3 分层参数保持正则化

\[
L=
L_{\mathrm{task}}
+
\sum_g\lambda_g
\|\theta^{(g)}-\theta_0^{(g)}\|_2^2
\]

其中参数组和正则强度必须来自 P64 的实证发现，而非人为指定某层负责结构、某层负责属性。

## 12.4 最终训练对照

未来至少包含：

- Frozen MatterGPT。
- MLE。
- K2。
- 全局 L2-SP。
- K2 + L2-SP。
- 分层保持式训练。

同时保留标准 WiSE-FT 作为无需重新训练的强对照。

如果重新训练的方法不优于简单权重融合，则没有必要增加训练成本。

---

# 十三、执行环境与资源

服务器：

`compute-2`

允许使用：

**物理 GPU 0、GPU 5。**

允许共享。

不得：

- 独占 GPU。
- 终止其他任务。
- 修改其他任务配置。
- 使用其他物理 GPU。

## 13.1 启动检查

```bash
nvidia-smi
nvidia-smi -L
nvidia-smi pmon -c 1
lscpu
free -h
df -h
```

记录实际物理设备映射和剩余资源。

## 13.2 任务调度

资源允许时：

GPU0：

- MLE 权重插值。
- Early Stopping。
- 固定 Prefix 概率诊断。

GPU5：

- K2 权重插值。
- 冻结温度对照。
- 分层融合实验。

使用动态实验队列。

在不影响其他任务的情况下，尽可能减少 GPU 空闲。

优先复用已经完成且配置完全一致的历史诊断。

## 13.3 GPU 总预算

建议上限：

**2 GPU·h。**

仅允许：

- Checkpoint 加载。
- 权重融合。
- GPU 推理。
- Logits 诊断。
- 正式生成。

禁止训练和优化器更新。

先 Benchmark，再冻结实际规模。

如果预算不足，优先保证：

1. 冻结模型基线。
2. K2 强基线。
3. 标准 WiSE-FT。
4. Early Stopping。
5. 冻结温度对照。
6. 必要的分层消融。
7. 正式独立确认。

分别记录 GPU 设备事件时间、进程墙钟和共享环境下的实际卡时。

资源不足时报告 INCONCLUSIVE，不允许擅自扩大预算。

## 13.4 CPU 重构

沿用 P63 超时处理协议。

必须：

- 单候选超时。
- 独立 Worker 回收。
- 断点续传。
- 队列进度保存。
- 超时计入失败分母。
- 所有方法使用相同超时标准。

不允许单个 CPU 重构任务卡死整个实验。

---

# 十四、正式执行顺序

1. 审计 P63 中间 Checkpoint 与微调诊断。
2. 复现 WiSE-FT 核心算法。
3. 完成 Checkpoint 参数兼容性测试。
4. 确认冻结模型和微调模型的属性条件响应差异。
5. 完成标准全局权重插值。
6. 完成 Early Stopping 对照。
7. 完成冻结温度对照。
8. 检查新颖性与属性之间是否存在可利用的性能折中。
9. 审计模型真实功能参数组。
10. 根据开发证据决定是否运行分层融合。
11. 完成匹配参数偏移量对照。
12. 冻结正式配置和统计门槛。
13. 完成独立请求生成。
14. 完成 CIF 重构和结构去重。
15. 完成属性、新颖性和多样性评价。
16. 完成创新性与实际成本分析。
17. 给出 GO / CONDITIONAL GO / STOP。
18. 根据结果决定是否进入后续保持式训练研究。

不要只输出计划。

必须实际执行预算内的 GPU 推理和端到端生成实验。

---

# 十五、交付物

新建：

`experiments/P64_distribution_preserving_finetuning/`

原 P64 EML+K2 联合训练计划仍然关闭。

不得覆盖 P14—P63 的历史产物。

核心报告：

1. `reports/P64_historical_mechanism_audit.md`
2. `reports/P64_source_code_audit.md`
3. `reports/P64_checkpoint_compatibility.md`
4. `reports/P64_finetuning_degradation_analysis.md`
5. `reports/P64_checkpoint_trajectory.md`
6. `reports/P64_probability_distribution_shift.md`
7. `reports/P64_property_condition_response.md`
8. `reports/P64_weight_interpolation_implementation.md`
9. `reports/P64_wiseft_development_results.md`
10. `reports/P64_early_stopping_comparison.md`
11. `reports/P64_temperature_control.md`
12. `reports/P64_parameter_group_audit.md`
13. `reports/P64_module_restoration_analysis.md`
14. `reports/P64_layerwise_interpolation.md`
15. `reports/P64_matched_norm_control.md`
16. `reports/P64_preregistered_analysis.md`
17. `reports/P64_generation_results.md`
18. `reports/P64_property_control.md`
19. `reports/P64_novelty_diversity_analysis.md`
20. `reports/P64_pareto_frontier.md`
21. `reports/P64_compute_efficiency.md`
22. `reports/P64_novelty_boundary.md`
23. `reports/P64_P65_training_plan.md`
24. `reports/P64_final_decision.md`
25. `reports/P64_experiment_summary.csv`

保存：

- 原始 Checkpoint SHA256。
- 融合配置。
- 参数组 Manifest。
- 插值系数。
- Task Vector 统计。
- 融合 Checkpoint 或可确定性重建记录。
- 开发请求清单。
- 正式请求清单。
- 生成 Token。
- CIF。
- 结构匹配结果。
- 几何指纹。
- 代理属性结果。
- GPU/CPU 成本。
- 失败日志。
- 全部统计脚本。
- 输入输出 SHA256。

---

# 十六、最终必须提供的核心结果表

## 表一：微调退化曲线

| 方法 | Step0 | Step250 | Step500 | Step1000 | Step1500 | Step2000 |
|---|---|---|---|---|---|---|
| MLE | | | | | | |
| 多视图 MLE | | | | | | |
| EML | | | | | | |
| K2 | | | | | | |

分别提供新颖唯一率、属性命中率、几何多样性三张表。

## 表二：权重插值曲线

| α | 新颖唯一率 | 属性有效命中率 | 新颖唯一属性命中率 | 几何距离 | 代理 MAE |
|---|---|---|---|---|---|
| 0 | | | | | |
| 0.25 | | | | | |
| 0.50 | | | | | |
| 0.75 | | | | | |
| 1.00 | | | | | |

MLE 和 K2 分别报告。

## 表三：正式确认结果

| 方法 | C0新颖唯一率 | C2新颖唯一率 | 属性命中率 | 联合产出率 | 几何距离 | 吞吐 |
|---|---|---|---|---|---|---|
| Frozen | | | | | | |
| MLE | | | | | | |
| K2 | | | | | | |
| Early Stopping | | | | | | |
| Temperature Control | | | | | | |
| WiSE-FT | | | | | | |
| Layer-wise Fusion | | | | | | |
| Norm-matched Fusion | | | | | | |

## 表四：机制归因

| 机制 | 主要观察 | 是否得到支持 |
|---|---|---|
| 训练时间过长 | | |
| 概率过度集中 | | |
| 训练结构复现增加 | | |
| 属性与新颖性冲突 | | |
| 单纯采样温度变化 | | |
| 全局参数偏移 | | |
| 参数组差异化退化 | | |

---

# 十七、最终必须回答的问题

1. 微调模型为什么低于冻结 MatterGPT？
2. 新颖性从什么时候开始下降？
3. 是否存在训练结构复现增加？
4. 微调是否真的改善目标属性控制？
5. K2 为什么比 MLE 更接近冻结模型？
6. 是否存在更好的 Early Stopping Checkpoint？
7. 标准 WiSE-FT 是否有效？
8. 是否存在稳定的最优插值区间？
9. 权重融合是否超过冻结模型？
10. 权重融合是否超过 K2？
11. 收益能否通过简单温度调整实现？
12. 是否存在不同参数组的稳定功能差异？
13. 分层融合是否优于全局融合？
14. 分层收益是否只是来自总体参数偏移更小？
15. 是否提高新颖唯一结构产出？
16. 是否提高目标属性有效命中率？
17. 是否提高新颖唯一属性命中产出？
18. 是否保持几何多样性？
19. 是否具有更好的新颖性与属性控制折中？
20. 是否值得进一步训练 L2-SP？
21. 是否值得研究 K2 + 分层参数保持？
22. 是否具备成为硕士论文第二个计算机算法贡献的潜力？

---

# 十八、严格执行纪律

1. 不重新训练 MatterGPT。
2. 不重新训练 EML。
3. 不启动 EML+K2。
4. 不提前启动 L2-SP。
5. 不提前启动 TLS 三 Seed。
6. 不覆盖历史 Checkpoint。
7. 不修改原始 Transformer。
8. 不修改 C0/C2。
9. 不修改 Tokenizer。
10. 不新增材料数据库。
11. 不开展 DFT。
12. 不预先认定微调退化就是灾难性遗忘。
13. 不将参数变化范数等同于功能重要性。
14. 不将所有权重融合收益归因于分层机制。
15. 不忽略 Early Stopping。
16. 不忽略冻结模型温度调整。
17. 不将恢复冻结模型性能称为超越冻结模型。
18. 不使用正式测试结果选择插值系数。
19. 不使用正式测试结果选择参数分组。
20. 不将已有 WiSE-FT 算法直接宣称为原创。
21. 不将代理属性评价称为 DFT。
22. 不删除生成失败请求。
23. 不混淆请求级统计和训练 Seed 统计。
24. 不超过冻结 GPU 预算。
25. 不终止其他任务。
26. 不为了得到 GO 修改预注册门槛。
27. 所有阴性结果完整归档。
28. 所有产物完成 SHA256 核验。

---

# 十九、最终研究定位

第一核心算法候选：

**动态端点引用与闭合预算约束解码。**

第二核心算法候选：

**面向条件结构生成的预训练分布保持式微调与参数融合。**

本轮希望研究的不是单纯提高微调模型相对于普通 MLE 的指标，而是解决已经被 P46 和 P63 反复观察到的真实问题：

**模型继续训练后，训练集外新颖结构生成能力下降。**

必须以冻结 MatterGPT 为主要实际生成基线。

如果融合模型能够：

- 保留冻结模型的新颖性；
- 获得更好的属性控制；
- 保持几何多样性；
- 优于简单提前停止与温度调整；

则值得进一步研究独立的深度学习训练算法。

如果不能，则停止当前配置，并转向此前通过单 Seed 门槛的 TLS 三 Seed 复验或其他成熟架构。

现在开始执行 P64-DPFT。

使用 compute-2 物理 GPU 0、5，共享模式。

优先复用现有 P63 Checkpoint，完成微调退化诊断、WiSE-FT、Early Stopping 和 Temperature Control。

只有出现明确的模块差异证据，才开展分层融合。

不要只输出研究计划，必须实际完成预算内的生成验证和最终科学判定。