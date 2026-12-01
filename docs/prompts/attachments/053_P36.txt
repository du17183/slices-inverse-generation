# P36：基于结构约束教师的自回归序列知识蒸馏研究

## 一、研究目标

项目目录：

`@PROJECT_ROOT@`

毕业论文：

《基于深度学习的材料逆向生成》

本阶段研究计算机领域的 Knowledge Distillation、Sequence-level Distillation 和 Policy Distillation。

### 核心研究问题

P16、P30 已经证明，C2 结构约束解码能够显著提高 MatterGPT 的合理结构产出。

但目前存在一个问题：

普通 MatterGPT 使用 C0 自由生成时，结构有效率明显低于 C2。

因此本阶段研究：

**能否将 C2 结构约束解码所形成的生成行为蒸馏到普通自回归 Transformer 中，使学生模型在不使用 C2 的情况下，也能够生成更多合理、可重构的 SLICES？**

核心算法：

1. Hard Sequence Distillation。
2. Soft Distribution Distillation。
3. Confidence-aware Adaptive Distillation（候选）。

### 原始算法参考

重点检索和核查：

1. Sequence-Level Knowledge Distillation for Neural Machine Translation，ACL 2016。
   https://aclanthology.org/D16-1139/

2. Distilling the Knowledge in a Neural Network。
   https://arxiv.org/abs/1503.02531

3. On-Policy Distillation。
   https://arxiv.org/abs/2306.13649

4. MiniLLM: Knowledge Distillation of Large Language Models。
   https://arxiv.org/abs/2306.08543

5. GKD: Generalized Knowledge Distillation for Auto-regressive Sequence Models。
   https://arxiv.org/abs/2306.13649

实际核查论文版本、公式和开源实现。

注意：必须确认 GKD 与 On-Policy Distillation 的具体关系，不能将不同论文的方法混为一谈。

### 本阶段的研究定位

不是简单使用 C2 生成的数据训练 MatterGPT。

需要研究：

- 结构约束教师分布如何构造。
- 完整序列蒸馏与 Token 级分布蒸馏的差异。
- 教师在不同 Prefix 上的概率分布如何迁移。
- 学生模型能否在 C0 下保留教师的结构生成能力。
- 蒸馏能否在相同监督 Token 预算下优于普通 RFT。

本阶段不修改 Transformer Backbone，不新增 Cross-Attention、Pointer Network 或 Graph Bias。

---

# 二、P36-A：历史实验和 Checkpoint 审计

首先读取：

- `experiments/P16_constraint_validation/reports/P16_decision.md`
- `experiments/P16_constraint_validation/reports/P16_independent_validation.md`
- `experiments/P17_cross_attention/reports/P17_decision.md`
- `experiments/P26_dataset_reconstruction/reports/P26_decision.md`
- `experiments/P27_pretrain_transfer/reports/P27_decision.md`
- `experiments/P28_fudge_mbr/reports/P28_P27_C0_readout_reaudit.md`
- `experiments/P30_constrained_curriculum/reports/P30_constrained_decoding_comparison.md`
- `experiments/P30_constrained_curriculum/reports/P30_diversity_analysis.md`
- `experiments/P33_exact_speculative_decoding/reports/P33_distribution_equivalence.md`
- `experiments/P35_factorized_structured_head/reports/P35_decision.md`

### A1. Teacher Checkpoint

优先使用 P17 M1 Seed 42、43、44 的冻结 Checkpoint。

这些模型与 C2 约束解码配合，作为教师模型。

每个 Teacher 必须保存：

- Checkpoint SHA256。
- Model Config。
- Tokenizer。
- Vocabulary。
- Sampling Config。
- C2 版本。
- EOS 处理版本。

不允许混用不同 Seed 的 Teacher。

### A2. Student 初始化

Student 必须与 Teacher 具有相同的 Transformer 架构。

优先采用：

\[
\theta_{\mathrm{student}}^{(0)}
=
\theta_{\mathrm{teacher}}
\]

即从同一个 Teacher Checkpoint 复制初始化。

Teacher 冻结。

Student 独立更新。

这样可以将实验解释为：

**将一个冻结模型在 C2 约束下形成的生成策略，蒸馏回同架构的无约束自回归模型。**

这与从头训练一个学生模型不同。

必须增加：

- Frozen Teacher。
- Trainable Student。
- 同初始化 MLE Control。

不能将 Student 和 Teacher 使用不同初始化后产生的差异归因于蒸馏。

### A3. 数据集

使用 P26 正式审计后的形成能训练数据。

优先使用：

- 1,847 个工程训练结构。
- P26 冻结的 Crystal Group ID。
- P26 正式训练条件分布。

不使用未经认证的旧 Alex 数据。

不使用验证集和测试集生成训练蒸馏样本。

所有生成候选必须经过结构级去重。

如果候选与验证集或测试集中的结构等价，排除该候选及其对应结构身份。

输出：

`reports/P36_initialization_and_data_audit.md`

---

# 三、P36-B：构造 C2 Teacher 蒸馏数据集

这是本阶段的核心工程。

## B1. 教师生成候选

对于每个训练条件：

\[
c=E_f^{target}
\]

使用冻结 Teacher + C2 生成多个候选。

建议每个条件先生成 4—8 条。

Pilot 的规模根据实际 GPU 和 CPU 资源确定。

每条记录保存：

- Sample ID。
- Condition ID。
- Teacher Seed。
- Teacher Checkpoint ID。
- 原始 Token ID。
- 首 EOS 截断后的 Token。
- SLICES 字符串。
- Token Log Probability。
- 每个位置的 Teacher Logits 或概率。
- C2 Legal Mask。
- Prefix Graph State。
- Parser 结果。
- 重构结果。
- Reasonableness。
- Crystal Group ID。

### B2. 统一首 EOS 处理

必须使用 P28 修复后的读出程序。

对于每条序列：

1. 定位第一个 EOS。
2. 保留 EOS 前的有效序列。
3. 正确处理 EOS。
4. 删除 EOS 后续写。
5. 删除 Padding。
6. 重新执行 SLICES Parser。

不能使用旧版错误读出程序。

### B3. 结构评价

每条候选分别记录：

- Syntax Validity。
- Parse Success。
- Periodic Graph Validity。
- Reconstruction Success。
- Reasonable Structure。
- StructureMatcher 结果。
- 结构唯一性。
- 是否与训练结构重复。
- 是否与验证或测试结构重合。

必须保留失败样本，不能只保存成功候选。

### B4. 数据分层

建立以下数据类型：

| 类型 | 条件 | 用途 |
|---|---|---|
| D1 | C2 接受且 SLICES 可解析 | Hard KD |
| D2 | D1 且成功重构、合理 | RFT |
| D3 | D1 且保存了完整 C2 概率分布 | Soft KD |
| D4 | D1 但重构失败 | 风险分析与辅助消融 |
| D5 | 数据身份不明确 | 隔离 |

Hard KD 的主实验使用 D1，不只使用 D2。

原因：

如果 Hard KD 只使用成功结构，它可能与 RFT 完全相同。

必须明确区分：

- 学习教师的完整约束生成行为。
- 只学习教师生成的成功样本。

D2 用于 Positive-only RFT。

D4 不得直接标记为结构成功。

不能因为 C2 接受就认为三维结构一定合理。

输出：

`reports/P36_teacher_data_audit.md`

---

# 四、P36-C：Hard Sequence Distillation

## C1. 原始算法

Hard KD 直接使用 Teacher 生成的完整 SLICES 序列作为 Student 的监督目标。

给定：

\[
S^T=(s_1^T,\ldots,s_N^T)
\]

Student 优化：

\[
\boxed{
L_{\mathrm{HardKD}}
=
-\sum_{t=1}^{N}
\log P_\theta
(s_t^T|s_{<t}^T,c)
}
\]

这是标准自回归 Cross Entropy。

不修改网络架构。

### C2. 实验意义

Teacher 使用 C2 约束生成，因此生成的数据已经体现：

- 合法节点引用。
- 节点数量限制。
- 图覆盖预算。
- 合法终止。
- 结构闭合规则。

Student 学习这些完整序列后，希望在 C0 下也能学习到相似的结构生成行为。

但不能假设 Student 一定能够内化全部 C2 规则。

### C3. 对照

H0：原始 M1 冻结模型。

H1：MLE 继续训练。

H2：Positive-only RFT。

H3：Hard Sequence KD。

其中：

H1 使用原始可信形成能训练数据。

H2 使用 D2 成功且合理的 Teacher 候选。

H3 使用 D1 全部 C2 接受且可解析的 Teacher 序列。

H2 与 H3 必须使用相同的初始化。

### C4. 关键公平性

H2 与 H3 必须控制：

- Optimizer Updates。
- Supervised Token 数。
- Batch Size。
- Learning Rate。
- 序列长度分布。
- 条件分布。

如果 D1 和 D2 的样本长度差异明显，需要报告分布，并提供长度匹配的补充对照。

不能通过让 H3 使用更多 Token 曝光制造提升。

### C5. 主要评价

- C0 合理结构率。
- C0 合理且唯一结构数。
- C2 合理结构率。
- C2 合理且唯一结构数。
- EOS NLL。
- Full Sequence NLL。
- 几何多样性。
- 训练集外结构数量。

**Hard KD 必须优于 Positive-only RFT，才能证明完整教师行为比单纯学习成功样本具有额外价值。**

---

# 五、P36-D：Soft Constrained Distribution Distillation

这是本阶段更值得重点研究的算法。

## D1. Teacher 目标分布

对于当前 Prefix：

\[
s_{<t}
\]

Teacher 产生原始 Logits：

\[
z_T=f_{\theta_T}(s_{<t},c)
\]

使用 C2 计算合法 Token 集合：

\[
\mathcal V_t^{C2}
\]

定义教师概率：

\[
q_T(v|s_{<t},c)
=
\operatorname{Softmax}
\left(
\frac{
z_T(v)+M_t(v)
}{T}
\right)
\]

其中：

\[
M_t(v)=
\begin{cases}
0,&v\in\mathcal V_t^{C2}\\
-\infty,&v\notin\mathcal V_t^{C2}
\end{cases}
\]

\(T\) 为蒸馏温度。

Teacher 必须对每一个真实 Prefix 使用正确的 C2 状态。

不能将第一个 Prefix 的 Mask 重复用于后续 Token。

## D2. Student 目标分布

Student 使用完整词表：

\[
p_\theta(v|s_{<t},c)
=
\operatorname{Softmax}
\left(
\frac{z_\theta(v)}{T}
\right)
\]

Student 不使用 C2 Mask。

这样才是在研究如何把教师的约束分布迁移到普通 LM Head。

## D3. Soft KD Loss

定义：

\[
\boxed{
L_{\mathrm{SoftKD}}
=
T^2
D_{\mathrm{KL}}
\left(
q_T
\Vert
p_\theta
\right)
}
\]

即：

\[
L_{\mathrm{SoftKD}}
=
T^2
\sum_v
q_T(v)
\log
\frac{q_T(v)}
{p_\theta(v)}
\]

Teacher 的非法 Token 概率为零。

Student 则使用完整词表预测。

因此，Student 需要通过学习 Teacher 的概率分布，降低对非法 Token 的预测概率。

必须使用稳定的 LogSumExp 和 FP32 概率计算。

### 重要：区分原始概率与采样概率

C2 Teacher 生成时可能还使用：

- Temperature。
- Top-k。
- Top-p。

Soft KD 的教师目标分布必须单独定义。

第一版建议：

使用 C2 Mask 后、Sampling Top-k/Top-p 截断前的完整合法 Token Softmax 分布作为蒸馏目标。

这样避免将采样随机性和概率截断直接混入教师知识。

另行保存实际 Sampling Distribution，用于复现 Teacher 生成行为。

如果原始 C2 的实际概率处理顺序不同，必须先核实并统一。

不能混用未经定义的概率分布。

## D4. Soft KD 的位置选择

先测试：

- 所有有效 Token 位置。
- 只在 C2 实际限制候选集合的位置。
- 只在节点引用和 EOS 等关键位置。

这些是独立消融。

主实验优先采用所有有效 Token 位置。

不能只选择容易改善的 Token 位置。

## D5. Hard + Soft 联合蒸馏

只有 Hard KD 和 Soft KD 分别通过后，才测试：

\[
\boxed{
L_{\mathrm{combined}}
=
\lambda_h L_{\mathrm{HardKD}}
+
\lambda_s L_{\mathrm{SoftKD}}
}
\]

比较：

- Hard only。
- Soft only。
- Hard + Soft。

联合实验必须证明额外收益。

不能默认两种 Loss 相加一定更好。

输出：

`reports/P36_soft_distillation_design.md`

---

# 六、P36-E：Confidence-aware Adaptive KD

这是第三个候选创新，不是本阶段的强制训练任务。

先做 CPU 分析。

## E1. 研究动机

Teacher 的不同预测位置可能具有不同可靠性。

例如：

- 某些普通 Token 预测非常确定。
- 某些边端点预测不确定。
- 某些结构闭合位置具有很高的终止置信度。

研究是否可以根据 Teacher 的可靠性动态调整蒸馏权重。

## E2. 置信度定义

候选：

1. Teacher Top-1 Probability。
2. Token Entropy。
3. Top-1 / Top-2 Margin。
4. Teacher 预测与真实训练序列的一致性。
5. Teacher 置信度与实际正确率之间的校准关系。

不能直接认为置信度越高，预测越正确。

必须通过留出验证数据建立 Reliability Diagram。

## E3. 自适应 Loss

候选：

\[
L_{\mathrm{Adaptive}}
=
\sum_t w_t
D_{\mathrm{KL}}
(q_T^t\Vert p_\theta^t)
\]

其中：

\[
w_t=f(\operatorname{Confidence}_T^t)
\]

可以比较：

- 固定权重。
- 基于熵的权重。
- 基于校准正确率的权重。

不允许一开始叠加多个复杂机制。

## E4. CPU 放行条件

必须证明：

1. Teacher Confidence 能预测真实 Token 正确性。
2. 不同置信度区间具有稳定的可靠性差异。
3. 自适应权重不会系统性忽略困难结构 Token。
4. 相比固定 Soft KD 存在明确的潜在收益。

如果置信度没有预测价值，停止 Adaptive KD。

输出：

`reports/P36_adaptive_kd_feasibility.md`

---

# 七、P36-F：建立正式实验矩阵

第一阶段使用一个训练 Seed。

设置：

| 编号 | 方法 | 主要目的 |
|---|---|---|
| K0 | Frozen M1 | 原始基线 |
| K1 | MLE Continued Training | 排除继续训练收益 |
| K2 | Positive-only RFT | 成功样本监督对照 |
| K3 | Hard KD | 完整序列蒸馏 |
| K4 | Soft KD | 教师分布蒸馏 |
| K5 | Hard + Soft KD | 联合蒸馏 |

K5 只有 K3、K4 单独通过后才执行。

Adaptive KD 作为独立后续候选。

### 初始化

所有学生模型从同一个 Teacher Checkpoint 复制初始化。

Teacher 始终冻结。

不得让 Teacher 和 Student 共享可更新参数。

### 数据

所有蒸馏样本来自训练条件。

所有验证和测试结构保持隔离。

### 训练预算

必须同时比较：

1. Equal Optimizer Updates。
2. Equal Supervised Tokens。
3. Equal GPU Hours。

Teacher 生成数据的成本必须单独报告。

如果 Teacher 数据可复用，说明其摊销成本；不能忽略 Teacher 推理成本。

### Pilot

建议先使用：

- 一个 Seed。
- 200—357 次更新。
- 固定训练预算。
- 相同验证频率。

具体预算依据实际训练耗时和验证集曲线确定。

不得仅对蒸馏模型增加训练步数。

---

# 八、P36-G：评价指标与成功标准

## G1. 序列学习

- Validation NLL。
- Perplexity。
- Token Accuracy。
- EOS NLL。
- 不同序列长度的 NLL。
- C2 受限位置的 Token NLL。

## G2. 结构生成

必须同时比较 C0 和 C2：

- Syntax Validity。
- Parse Success。
- Reconstruction Success。
- Reasonable Structure Rate。
- Unique Valid Structures。
- 几何多样性。
- Novelty。
- 训练集外合理唯一结构。

## G3. 条件生成

- Formation Energy Proxy MAE。
- Target Hit Rate。
- 合理结构中的属性命中率。

所有形成能结果均为代理评价，不得称为 DFT 验证。

## G4. 计算效率

- GPU Hours。
- Teacher Generation Cost。
- Student Training Cost。
- 单样本推理时间。
- C0 生成吞吐。
- C2 生成吞吐。
- 每分钟合理且唯一结构数量。

## G5. 主要放行标准

### Hard KD GO

必须：

1. 优于同预算 MLE。
2. 优于 Positive-only RFT。
3. C0 合理结构产出出现稳定改善。
4. 几何多样性没有明显下降。
5. 条件控制没有明显退化。

### Soft KD GO

必须：

1. Student 学习到 C2 Teacher 的概率行为。
2. C0 非法 Token 概率显著下降。
3. 优于 Hard KD 或至少在生成效果与计算成本上具有明确优势。
4. C0 合理唯一结构产出提高。
5. 不显著损害几何多样性。

### Adaptive KD GO

必须：

1. 置信度具有独立预测价值。
2. 优于固定 Soft KD。
3. 不忽略困难结构 Token。
4. 生成结果具有独立收益。

### 联合蒸馏 GO

必须证明 Hard + Soft 优于至少一个单独方法。

不能因为 Loss 更低就认定联合方法成功。

---

# 九、P36-H：分布迁移与训练过程诊断

这是本阶段的重要分析。

需要检查学生模型是否真的学习了 C2 约束行为。

对于同一 Prefix，分别计算：

- Teacher C2 Distribution。
- Student C0 Distribution。
- Student C2 Distribution。

重点统计：

### 非法 Token 概率质量

\[
M_{\mathrm{illegal}}
=
\sum_{v\notin\mathcal V_t^{C2}}
P_\theta(v|s_{<t},c)
\]

这个指标能够直接回答：

学生在不使用 C2 时，还会把多少概率分配给非法 Token？

### 合法 Token 分布差异

\[
D_{\mathrm{KL}}
(q_T\Vert p_\theta)
\]

### 其他指标

- C2 Constraint Intervention Rate。
- C0 Invalid Continuation Rate。
- EOS Error Rate。
- 节点引用错误率。
- 未完成边终止比例。

如果 Student 的 NLL 改善，但非法 Token 概率质量没有下降，就不能说它学会了 C2 的结构约束行为。

如果非法 Token 概率质量下降，但最终合理结构没有增加，也只能认定局部蒸馏成功。

---

# 十、P36-I：正式多 Seed 实验

单 Seed Pilot 通过后，才开展正式训练。

至少三个 Seed：

- 42。
- 43。
- 44。

每个 Seed 的：

- Teacher。
- Student 初始化。
- 蒸馏数据。
- 训练配置。

必须独立保存。

正式比较至少包含：

- K1 MLE。
- K2 RFT。
- K3 Hard KD。
- K4 Soft KD。

如果 Pilot 中 K5 具有明确优势，再增加联合实验。

统计：

- 95% Bootstrap CI。
- Crystal Group 分组统计。
- 三 Seed 分别报告。
- Equal Token Budget。
- Equal GPU Hours。

不能把同一个 Teacher 生成的几千条样本当作几千个独立训练 Seed。

---

# 十一、P36-J：创新性与已有研究对照

重点检索：

1. Sequence-Level Knowledge Distillation。
2. Constrained Decoding Distillation。
3. Grammar-Constrained Generation Distillation。
4. Policy Distillation。
5. On-policy Distillation。
6. Token-level Distribution Distillation。
7. Structured Prediction Distillation。
8. Grammar Induction。
9. Neural Program Synthesis 中的约束蒸馏。

重点回答：

1. 是否已有 Grammar-Constrained Decoding 蒸馏为普通 LM 的研究？
2. 是否已有约束解码概率分布向无约束学生蒸馏的方法？
3. C2 Teacher 的合法 Token Mask 是否能够成为独立的蒸馏监督？
4. Hard KD 和 Soft KD 是否存在明显差异？
5. 结构闭合状态是否需要特殊处理？
6. 该方案是否只是普通 Sequence KD 的领域迁移？
7. 真正新增的算法贡献是什么？

不能把普通 Hard KD 直接宣称为原创。

如果仅有 C2 Teacher + 普通 SFT，定位为知识蒸馏应用。

只有 Soft Distribution、结构状态监督或经过验证的自适应蒸馏机制产生额外收益，才讨论独立算法创新。

输出：

`reports/P36_novelty_audit.md`

---

# 十二、P36 交付物

建立：

`experiments/P36_constrained_decoding_distillation/`

生成：

1. `reports/P36_initialization_and_data_audit.md`
2. `reports/P36_teacher_data_audit.md`
3. `reports/P36_teacher_distribution_audit.md`
4. `reports/P36_hard_distillation_results.md`
5. `reports/P36_soft_distillation_design.md`
6. `reports/P36_soft_distillation_results.md`
7. `reports/P36_adaptive_kd_feasibility.md`
8. `reports/P36_student_constraint_transfer.md`
9. `reports/P36_C0_C2_generation_results.md`
10. `reports/P36_diversity_analysis.md`
11. `reports/P36_equal_compute_analysis.md`
12. `reports/P36_novelty_audit.md`
13. `reports/P36_decision.md`
14. `reports/P36_experiment_summary.csv`

所有实验保存：

- Teacher Checkpoint。
- Student Checkpoint。
- Teacher Candidate Manifest。
- Teacher Probability Manifest。
- C2 Mask Manifest。
- Student Training Config。
- 训练日志。
- 逐 Token 蒸馏结果。
- 逐样本生成结果。
- 结构重构结果。
- 统计脚本。
- SHA256 清单。

---

# 十三、执行纪律

1. P14—P35 历史文件只读。
2. 不覆盖历史 Checkpoint。
3. Teacher 始终冻结。
4. Student 从对应 Teacher Checkpoint 复制初始化。
5. 所有蒸馏样本来自训练条件。
6. 不使用测试集构造蒸馏数据。
7. 不使用未经认证的旧 Alex 数据。
8. 不将 C2 接受等同于三维结构合理。
9. 不将 RFT 冒充 Hard KD。
10. 不把普通全词表 CE 冒充 Soft KD。
11. Soft KD 必须使用真实 C2 合法概率分布。
12. 不将采样概率和蒸馏概率混淆。
13. 不将代理预测当作 DFT。
14. 所有 C0 使用 P28 修复后的首 EOS 读出。
15. 同时评价 C0 和 C2。
16. 不只报告最佳 Seed。
17. 不通过增加 Token 曝光制造收益。
18. 不在单 Seed Pilot 失败后盲目扩展三 Seed。
19. Hard KD 必须与 RFT 比较。
20. Soft KD 必须与 Hard KD 比较。
21. 所有创新性结论必须经过已有论文对照。

如果 Teacher 数据存在测试集泄漏、概率分布定义错误或 C2 状态不一致，立即 BLOCKED。

如果 Hard KD 只相当于 RFT，不得宣称存在独立 Hard KD 创新。

如果 Soft KD 不优于 Hard KD，停止当前 Soft KD 配置，不无限增加蒸馏损失。

---

# 十四、最终必须回答的问题

1. C2 Teacher 能否产生足够多的高质量蒸馏序列？
2. Hard KD 是否优于 Positive-only RFT？
3. Soft KD 是否优于 Hard KD？
4. Student 是否真正学会了 C2 的合法 Token 分布？
5. Student 的 C0 非法 Token 概率质量是否下降？
6. Student 是否能够在不使用 C2 时保持较高合理结构率？
7. Student 是否损害几何多样性？
8. Hard + Soft 是否具有额外收益？
9. Adaptive KD 是否有独立价值？
10. 蒸馏成本是否合理？
11. 是否优于直接使用 C2 Teacher？
12. 是否有资格作为计算机专业硕士毕业论文的第二个核心算法创新？

**本阶段最高优先级：验证 C2 Teacher 的结构约束能力能否通过 Soft Distribution Distillation 迁移到不使用 C2 的 Student MatterGPT。**

最终目标不是简单获得一个更低的验证 NLL，而是让普通 C0 学生模型在不依赖外部结构约束的情况下，生成更多合理、唯一且具有几何多样性的 SLICES。

现在开始执行 P36。