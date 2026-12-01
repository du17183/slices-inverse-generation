# P37：C2-aware On-Policy Distillation——面向 SLICES 结构约束生成的在线策略蒸馏

## 一、研究目标

项目目录：

`@PROJECT_ROOT@`

毕业论文：

《基于深度学习的材料逆向生成》

本阶段研究计算机领域的：

- On-Policy Distillation。
- Generalized Knowledge Distillation。
- Self-generated Prefix Learning。
- Distribution Matching。
- Exposure Bias。
- Grammar-Constrained Generation。

核心算法候选：

**C2-aware On-Policy Distillation（C2-OPD）**

参考论文：

1. On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes
   https://arxiv.org/abs/2306.13649

2. Generalized Knowledge Distillation for Auto-regressive Sequence Models
   https://arxiv.org/abs/2306.13649

3. MiniLLM: Knowledge Distillation of Large Language Models
   https://arxiv.org/abs/2306.08543

参考实现：

https://huggingface.co/docs/trl/main/gkd_trainer

必须核查原论文、官方实现和公式，确认不同 On-Policy Distillation / GKD 方法的关系，不要混淆论文和实现版本。

### 研究背景

P30 已经验证 C2 能显著提高 MatterGPT 的合理结构产出。

P36 尝试将 C2 Teacher 的知识蒸馏到 Student：

| 方法 | C0 合理唯一结构 | C2 合理唯一结构 |
|---|---:|---:|
| K0 冻结 M1 | 47/96 | 87/96 |
| K1 MLE | 48/96 | 91/96 |
| K2 RFT | 48/96 | 87/96 |
| K3 Hard KD | 42/96 | 87/96 |
| K4 Soft KD | 43/96 | 87/96 |

P36 的关键发现：

- Soft KD 降低了固定验证前缀上的非法 Token 概率。
- 但 C0 自由生成时，C2 违例请求从 48/96 增加到 51/96。
- Hard KD 未优于 RFT。
- Soft KD 未提高 C0 合理唯一结构产出。
- 几何多样性通过护栏，但形成能代理 MAE 未通过。

这说明：

**固定教师轨迹上的蒸馏收益，没有可靠迁移到学生自身的生成轨迹。**

本阶段研究是否可以通过 On-Policy Distillation 解决这个问题。

### P37 核心研究假设

学生在自己的 C0 生成前缀上，接受 C2 Teacher 的合法 Token 概率分布监督，能够逐步降低自身生成非法结构 Token 的概率。

希望实现：

\[
\text{Student C0 Rollout}
\rightarrow
\text{Teacher C2 Distribution}
\rightarrow
\text{Student Distribution Update}
\]

最终使 Student 在不使用 C2 的情况下，生成更多合理、唯一且可重构的 SLICES。

### 实验边界

本阶段：

- 不修改 Transformer Backbone。
- 不增加 Pointer Network。
- 不增加 Cross-Attention。
- 不增加 Graph Bias。
- 不增加新的结构化输出头。
- 不修改 C2 规则。
- 不修改 SLICES Tokenizer。
- 不使用未经认证的旧 Alex 数据。

新目录：

`experiments/P37_on_policy_distillation/`

P14—P36 的历史文件和 Checkpoint 全部只读。

---

# 二、P37-A：P36 历史结果和模型初始化审计

首先读取：

- `experiments/P36_constrained_decoding_distillation/README.md`
- `experiments/P36_constrained_decoding_distillation/reports/P36_decision.md`
- `experiments/P36_constrained_decoding_distillation/reports/P36_experiment_summary.csv`
- `experiments/P36_constrained_decoding_distillation/reports/P36_student_constraint_transfer.md`
- `experiments/P36_constrained_decoding_distillation/reports/P36_soft_distillation_results.md`
- `experiments/P36_constrained_decoding_distillation/reports/P36_teacher_distribution_audit.md`
- `experiments/P36_constrained_decoding_distillation/reports/P36_adaptive_kd_feasibility.md`
- `experiments/P28_fudge_mbr/reports/P28_P27_C0_readout_reaudit.md`
- `experiments/P30_constrained_curriculum/reports/P30_constrained_decoding_comparison.md`
- `experiments/P30_constrained_curriculum/reports/P30_parallel_throughput.md`

### A1. Teacher 初始化

优先使用 P17 M1 Seed 42、43、44。

每个 Seed 对应：

- 一个冻结 Teacher。
- 一个从相同权重复制的 Student。

初始化必须满足：

\[
\theta_S^{(0)}=\theta_T
\]

Teacher 参数永久冻结。

Student 参数独立更新。

不能使用 P36 已经更新过的 K3/K4 Student 作为新的初始模型。

不能将不同 Seed 的 Teacher 和 Student 混合。

### A2. Checkpoint 审计

记录：

- Checkpoint SHA256。
- Model Config。
- Tokenizer。
- Vocabulary。
- 属性条件输入方式。
- Transformer 层数。
- LM Head。
- KV Cache 实现。
- P28 首 EOS 读出版本。
- C2 Parser 版本。

### A3. 数据审计

使用 P26 冻结数据清单。

训练数据只使用训练 Crystal Group。

验证和测试结构保持隔离。

同一晶体的不同 SLICES 表示归入同一个 Crystal Group。

不能将同一晶体的不同序列视为独立训练结构。

输出：

`reports/P37_initialization_audit.md`

---

# 三、P37-B：C2-aware On-Policy Distillation 原理与算法设计

这是本阶段核心。

## B1. 三个概率分布

对于当前学生生成前缀：

\[
s_{<t}^{S}
\]

定义：

### Student Distribution

学生使用 C0，不施加 C2 Mask：

\[
p_S(v|s_{<t}^{S},c)
=
\operatorname{Softmax}(z_S)
\]

这是学生实际自由生成的分布。

### Teacher Distribution

冻结 Teacher 在相同前缀上执行 C2 约束：

\[
q_T(v|s_{<t}^{S},c)
=
\operatorname{Softmax}(z_T+M_t^{C2})
\]

其中：

\[
M_t^{C2}(v)=
\begin{cases}
0,&v\in\mathcal V_t^{C2}\\
-\infty,&v\notin\mathcal V_t^{C2}
\end{cases}
\]

Teacher 的合法 Token 集合必须由当前 Prefix Graph State 实时计算。

不能使用其他前缀的 Mask。

### Student Rollout Distribution

学生按照 C0 原始采样配置生成：

\[
s_t^S\sim
\operatorname{Sample}(p_S)
\]

这保证后续 Prefix 来自学生自身的生成行为，而不是 Teacher 的生成轨迹。

## B2. On-Policy 蒸馏过程

整体流程：

```text
          Frozen Teacher
                |
                | 同一个当前 Prefix
                |
                v
          C2 Legal Mask
                |
                v
       Teacher Distribution q_T
                |
                |
                +-------------------+
                                    |
                                    v
Student C0 Rollout ----------> Distribution Matching
       |                            |
       v                            v
 Student Prefix                KD Loss
       |                            |
       v                            v
  Student p_S                 Update Student
       |                            |
       v                            |
  Sample Next Token                 |
       |                            |
       +----------------------------+
```

每一个 Token 位置执行：

1. 读取学生当前 Prefix。
2. 从 Prefix 中恢复 C2 Parser 状态。
3. 计算 C2 合法 Token 集合。
4. Student 计算完整词表分布。
5. Teacher 在相同 Prefix 上计算 C2 Mask 后的分布。
6. 计算蒸馏损失。
7. Student 使用 C0 采样下一个 Token。
8. 更新 Prefix 和 Parser 状态。
9. 继续下一位置。

Teacher 和 Student 必须看到完全相同的 Prefix。

不能让 Teacher 使用自己的历史轨迹，而 Student 使用自己的轨迹，却声称完成了 On-Policy Distillation。

## B3. 非法 Token 的处理

这是 P37 必须特别解决的问题。

假设 Student 在时刻 t 生成了一个违反 C2 的 Token。

正确流程：

1. 在生成 Token 之前，当前 Prefix 仍然合法。
2. Teacher 计算当前 Prefix 的 C2 合法分布。
3. Student 计算自己的 C0 分布。
4. 对当前位置执行蒸馏。
5. Student 继续按照 C0 采样。
6. 如果采样结果违反 C2，记录此次违例。
7. 终止当前 Rollout。
8. 不在已经损坏的 Prefix 上继续构造 C2 Teacher 分布。

也就是说：

**教师在学生犯错之前提供正确的下一 Token 分布，学生犯错后终止这条 Rollout。**

不能通过偷偷替换 Student 的非法 Token 来构造后续前缀。

否则会把 C0 On-Policy Rollout 变成隐式约束采样。

### 非法 Prefix 统计

记录：

- Student C0 违例位置。
- 违例 Token 类型。
- 违例原因。
- 违例前 Prefix 长度。
- 违例前是否具有完整合法状态。
- 是否存在合法 Teacher 分布。

如果 C2 合法集合为空，记录 Empty Legal Set。

不能强行归一化空集合。

## B4. Teacher Distribution 的具体定义

必须区分：

1. 原始 Teacher Logits。
2. C2 Mask 后的 Teacher Logits。
3. Temperature 后的蒸馏分布。
4. Top-k / Top-p 后的实际采样分布。

第一版建议：

蒸馏分布使用：

\[
q_T^T=
\operatorname{Softmax}
\left(
\frac{z_T+M_t^{C2}}{T}
\right)
\]

Student 分布使用：

\[
p_S^T=
\operatorname{Softmax}
\left(
\frac{z_S}{T}
\right)
\]

其中 T 为蒸馏温度。

C0 Rollout 的实际采样仍然使用冻结的原始采样配置。

蒸馏分布不进行 Top-k / Top-p 截断。

这样避免把采样截断产生的概率变化误认为模型知识。

如果 P36 使用的蒸馏温度与本阶段不同，必须分别记录，不能混用。

---

# 四、P37-C：CPU 机制验证

本阶段不允许直接开始完整 GPU 训练。

先完成五项 CPU 检查。

## C1. Prefix Parser 同步测试

随机抽取至少 500 个真实 Prefix。

比较：

- Student C0 Prefix。
- C2 Parser 状态。
- Teacher Legal Mask。
- 官方 SLICES Parser 结果。

确保：

\[
\operatorname{LegalTokens}_{\mathrm{incremental}}
=
\operatorname{LegalTokens}_{\mathrm{native}}
\]

必须覆盖：

- 普通元素 Token。
- 节点编号 Token。
- 边端点 Token。
- 周期标签 Token。
- 未完成边。
- EOS。
- 节点数量达到上限。
- 图覆盖接近完成。

所有比较使用真实 Token ID。

## C2. 同 Prefix 分布验证

固定同一个 Prefix。

分别计算：

- Student Full Vocabulary Distribution。
- Teacher C2 Distribution。
- Student C2 Distribution。

验证：

1. Teacher Mask 正确。
2. Teacher 合法 Token 概率归一化。
3. 非法 Token 概率为零。
4. Student 分布包含完整词表。
5. 两个分布使用同一 Tokenizer。
6. 两个分布使用同一 Temperature 定义。

检查 KL/JSD 数值有限性。

## C3. 梯度验证

构造一个小型真实 Prefix Batch。

检查：

- Teacher 无梯度。
- Student 梯度非零。
- Teacher 权重不变化。
- Student 权重确实变化。
- Padding 不参与 Loss。
- EOS 处理正确。
- 不存在未来 Token 泄漏。

特别检查：

对于非法 Token，Teacher 分布概率为零时，Student 对应 Logit 是否获得降低概率的梯度信号。

不能仅根据 Loss 下降就认定算法有效。

## C4. 非法 Token 后处理

构造包含：

- 首个非法端点 Token。
- 超出节点范围的 Token。
- 提前 EOS。
- 非法周期标签。
- 未完成边终止。

的人工测试序列。

确认：

- 非法 Token 生成前能够计算 Teacher 分布。
- 非法 Token 生成后停止 Rollout。
- 不会把非法 Token 输入后续 Teacher C2 Parser。
- 不会将 Padding 或 EOS 后续写计入 Loss。

## C5. P36 离线 Soft KD 对照复现

使用 P36 已保存的 Teacher 轨迹和 Soft KD 实现。

在同一小型 Prefix Batch 上：

比较 P36 Offline Soft KD 与 P37 On-Policy KD。

确认两者的差异确实来自 Prefix 分布，而不是：

- 不同 Temperature。
- 不同 C2 Mask。
- 不同 Loss Reduction。
- 不同 Token 数量。
- 不同模型初始化。

输出：

`reports/P37_cpu_mechanism_audit.md`

任何一项失败，先修复，不启动 GPU。

---

# 五、P37-D：选择 On-Policy Distillation 损失

本阶段重点研究 GKD 的广义分布匹配，而不是随意设计新的 Loss。

## D1. 原始 GKD 实现审计

检查原论文和官方实现中的：

- Forward KL。
- Reverse KL。
- Generalized JSD。
- Sampling Ratio。
- Temperature。
- Student-generated Prefix。
- Teacher Distribution。
- Token-level Loss Reduction。

必须根据官方代码确认参数 beta 的定义和方向。

不能自行假定 beta=0 就一定代表某一种 KL。

输出：

`reports/P37_gkd_source_audit.md`

## D2. 第一主方案：Generalized JSD

设：

\[
p=p_S^T,\qquad q=q_T^T
\]

定义：

\[
m=\beta p+(1-\beta)q
\]

使用原始 GKD 论文和代码对应的广义 JSD：

\[
D_{\mathrm{JSD}}(p,q)
=
\beta D_{\mathrm{KL}}(p\Vert m)
+
(1-\beta)D_{\mathrm{KL}}(q\Vert m)
\]

具体方向与 beta 语义必须以原始实现为准。

推荐首先测试标准 JSD 配置。

不要一开始同时调整大量 beta 参数。

## D3. 对照方案：Forward KL

保留 P36 的前向 KL：

\[
L_{\mathrm{FKL}}
=
D_{\mathrm{KL}}(q_T\Vert p_S)
\]

用于判断：

在线 Prefix 本身的收益与 Divergence 选择的收益是否独立。

## D4. 主要目标

第一版采用：

\[
\boxed{
L_{\mathrm{OPD}}
=
\frac{1}{N_{\mathrm{valid}}}
\sum_{t\in\mathcal T_{\mathrm{valid}}}
D_{\mathrm{JSD}}
\left(
p_S^T(\cdot|s_{<t}^S),
q_T^T(\cdot|s_{<t}^S)
\right)
}
\]

其中：

- \(\mathcal T_{\mathrm{valid}}\)：学生 Rollout 中能够得到合法 C2 Teacher Distribution 的决策位置。
- \(N_{\mathrm{valid}}\)：有效蒸馏位置数量。

必须使用正确的有效 Token Mask。

不能把不同长度序列的 Padding 计入 Loss。

## D5. 温度与 Loss 归一化

先使用固定温度。

温度参数从 P36 已验证的配置开始，不允许无依据地同时调整多个超参数。

分别报告：

- 每个有效 Token 的 Loss。
- 每个 Rollout 的平均 Loss。
- 每个训练 Batch 的有效位置数。
- 非法 Prefix 截断比例。

如果有效 Token 数变化较大，必须明确采用 Token-level 还是 Sequence-level 平均。

不能因为短序列占比增加就让平均 Loss 人为下降。

输出：

`reports/P37_distillation_objective.md`

---

# 六、P37-E：建立严格实验对照

第一阶段使用一个训练 Seed 进行 Pilot。

### 实验矩阵

| 编号 | 方法 | 主要作用 |
|---|---|---|
| K0 | Frozen M1 | 冻结基线 |
| K1 | MLE Continued Training | 普通继续训练 |
| K2 | Positive-only RFT | 成功样本监督对照 |
| K3 | P36 Offline Soft KD | 静态蒸馏对照 |
| K4 | P37 On-Policy GKD | 核心候选 |
| K5 | On-Policy Forward KL | KL/JSD 消融 |

K5 仅在 K4 基本通过后补充。

### 核心比较

必须重点比较：

1. K4 vs K3：在线 Prefix 是否优于静态教师轨迹？
2. K4 vs K2：在线分布蒸馏是否优于成功样本 RFT？
3. K4 vs K1：是否优于普通 MLE 继续训练？

K4 必须同时优于 K2 和 K3，才有较强的独立算法价值。

如果只优于 MLE，却不优于 RFT 或 P36 Soft KD，不能认定 On-Policy Distillation 已经产生独立贡献。

### 初始化

K0—K5 使用对应同一个 Seed 的 P17 M1 Checkpoint 初始化。

K0 不更新。

K1—K5 分别独立更新。

K3 复用 P36 Offline Soft KD 的实现和监督方式，但使用匹配的训练预算重新建立严格对照。

### Teacher

K3、K4、K5 的 Teacher 均冻结。

Teacher 与 Student 初始权重完全相同。

Student 独立更新。

---

# 七、P37-F：Pilot 训练设计

## F1. 单 Seed Pilot

使用 Seed 42。

Pilot 先比较：

- K1 MLE。
- K2 RFT。
- K3 Offline Soft KD。
- K4 On-Policy GKD。

每臂先完成：

- 200—357 次更新。
- 统一有效 Token 预算。
- 统一训练数据。
- 统一初始化。
- 统一优化器。

具体更新数由 GPU 实际耗时和有效 Token 预算确定。

不要仅根据 Epoch 比较。

### On-Policy Rollout

每次训练迭代：

1. 从训练条件中抽取 Condition。
2. Student 使用 C0 生成 Rollout。
3. 记录每个合法 Prefix。
4. 对每个 Prefix 调用冻结 Teacher。
5. 计算 C2 Teacher Distribution。
6. 计算 Student Distribution。
7. 计算 GKD Loss。
8. 累积有效 Token 的梯度。
9. 更新 Student。
10. 清理本轮 Rollout 和 KV Cache。

Teacher 和 Student 可以采用批量推理，但必须保证 Prefix 对齐。

不能让 Teacher 使用完整未来 Token。

## F2. 训练记录

每个更新周期记录：

- Student Rollout 数量。
- 有效蒸馏 Token 数。
- C0 违例数。
- Empty Legal Set 数量。
- EOS 终止数量。
- Teacher Forward 时间。
- Student Forward 时间。
- Backward 时间。
- GPU Hours。
- Student NLL。
- GKD Loss。
- Policy KL。
- Token Entropy。
- Gradient Norm。

## F3. 重要训练风险

### 风险一：Student 与 Teacher 同初始化

初始时两者参数相同，但分布不同的原因主要是 C2 Mask。

这并不意味着蒸馏无效。

需要确认 Student 是否真的获得了降低非法 Token 概率的梯度。

### 风险二：学生过早生成非法 Token

如果 Student Rollout 很短，可能导致有效蒸馏位置不足。

必须报告平均有效 Prefix 长度和每次 Rollout 的有效蒸馏 Token 数。

不能通过偷偷使用 C2 替换 Student Token 解决这个问题。

### 风险三：Student 过度模仿 C2

Student 可能学会只生成容易完成的结构。

必须监控：

- 结构唯一性。
- 几何多样性。
- 训练集外结构数量。
- 元素组成分布。
- 晶系分布。

### 风险四：推理与训练成本

OPD 需要 Student Rollout 和 Teacher 前向。

Teacher 推理成本必须计入总 GPU Hours。

不能只报告 Student Backward 时间。

---

# 八、P37-G：生成评价规模和统计功效

本阶段正式统一采用三级评价体系。

## G1. Pilot 阶段

单 Seed：

每个实验臂、每种解码方式至少 128 条请求。

用途：

- 检查生成正确性。
- 观察明显退化。
- 评估是否有继续投入的价值。

Pilot 不用于最终论文稳定性结论。

## G2. 正式实验阶段

如果 Pilot 通过：

使用三个训练 Seed：

- 42。
- 43。
- 44。

每个实验臂、每种解码方式目标生成：

**500 条请求。**

资源确实受限时，最低不得低于 300 条，且必须先完成统计功效分析。

例如四个主要实验臂、三个训练 Seed、两种解码方式、每臂 500 条：

\[
4\times3\times2\times500=12,000
\]

条请求。

K0—K4 的正式评价不应为了省资源而只保留一个 Seed。

## G3. 条件与采样配对

所有实验使用相同：

- 目标形成能条件分布。
- 晶系条件。
- Sampling 参数。
- 目标条件抽样方案。
- Sampling Seed 方案。

不同模型使用相同请求 ID 和条件分层。

报告不同模型的配对差值。

不能让某个模型只测试容易条件。

## G4. 统计方法

二元指标：

- Reasonable Structure Rate。
- C2 Violation Rate。
- Target Hit Rate。

使用配对 Bootstrap 或适合配对数据的统计检验。

多样性：

按独立 Crystal Group 和候选池进行分组 Bootstrap。

必须报告：

- 绝对差值。
- 95% CI。
- 各训练 Seed 的结果。
- 合并结果。

不能将同一个 Checkpoint 的 500 次生成请求视为 500 个独立训练 Seed。

### 停止规则

正式实验前冻结：

- 主要评价指标。
- 最小有意义效应。
- 最大请求数。
- 最大训练预算。
- 置信区间方法。

不得因为结果不显著而无限增加请求。

---

# 九、P37-H：核心评价指标

## H1. On-Policy 机制指标

这是 P37 最重要的评价部分。

所有统计必须在 Student 自己生成的 Prefix 上进行。

### 非法 Token 概率质量

\[
M_{\mathrm{illegal}}
=
\sum_{v\notin\mathcal V_t^{C2}}
P_S(v|s_{<t}^S,c)
\]

分别统计：

- 初始模型。
- Offline Soft KD。
- On-Policy GKD。

按 Prefix 长度和结构状态分组。

### C2 违例请求比例

统计 Student 在 C0 下生成的序列中，有多少请求至少发生一次 C2 违例。

### 其他指标

- C2 Legal Token Probability Mass。
- Teacher-Student JSD。
- Prefix Length。
- EOS Position。
- Empty Legal Set Rate。
- Invalid Continuation Rate。

重点回答：

**学生是否真的在自己的生成轨迹上降低了非法 Token 概率？**

## H2. 结构生成指标

C0 和 C2 分开统计：

1. Syntax Validity。
2. Parse Success。
3. Reconstruction Success。
4. Reasonable Structure Rate。
5. Unique Valid Structures。
6. 训练集外合理唯一结构。
7. 几何多样性。
8. Novelty。

## H3. 属性指标

- Formation Energy Proxy MAE。
- Target Hit Rate。
- 合理结构中的属性命中率。

所有形成能结果均为代理评价。

不得将代理预测称为 DFT 验证。

## H4. 计算效率

- Student Rollout Time。
- Teacher Forward Time。
- Student Forward Time。
- Backward Time。
- Total GPU Hours。
- CPU Parser Time。
- CIF Reconstruction Time。
- 每分钟合理且唯一结构产出。

## H5. P37 最重要的成功条件

不能只降低：

- GKD Loss。
- 固定验证前缀非法概率。
- Teacher-Student JSD。

必须进一步改善 Student 自身 C0 生成时的结构有效率。

---

# 十、P37-I：正式放行条件

## GO

必须满足：

1. On-Policy Rollout 与 C2 Parser 状态同步正确。
2. Teacher Distribution 与 Student Prefix 完全对齐。
3. Teacher 权重冻结。
4. 不存在未来 Token 泄漏。
5. On-Policy GKD 优于 P36 Offline Soft KD。
6. On-Policy GKD 优于 Positive-only RFT。
7. Student C0 违例比例下降。
8. Student C0 合理且唯一结构产出改善。
9. 几何多样性没有明显下降。
10. 形成能代理评价没有严重退化。
11. 三个 Seed 方向一致。
12. Equal Compute 下收益具有合理性。

## CONDITIONAL GO

如果：

- Student 自身 Prefix 上非法 Token 概率明显下降。
- C0 违例率下降。
- 但结构生成收益仍不确定。

可以进行有限复核，不得直接认定核心算法成功。

## STOP

出现以下情况：

- 不优于 P36 Offline Soft KD。
- 不优于 RFT。
- 只改善固定 Prefix，不改善 Student Prefix。
- C0 合理唯一结构没有改善。
- 形成能代理 MAE 明显退化。
- 多样性明显下降。
- Rollout 太短，训练信号不足。
- 额外计算成本超过收益。
- 只有一个 Seed 有效。

如果 STOP，保留机制分析，不继续无限调整 JSD 参数。

---

# 十一、P37-J：第二阶段候选——Prefix-only GKD

只有完整 On-Policy GKD 通过 Pilot，才研究效率优化。

候选：

- 全部有效 Prefix 蒸馏。
- 前 25% Prefix 蒸馏。
- 前 50% Prefix 蒸馏。
- 前 75% Prefix 蒸馏。
- 重点边端点位置蒸馏。

必须先分析不同 Token 位置的非法概率和实际预测收益。

不能默认短 Prefix 就足够。

如果 SLICES 的结构闭合信息主要出现在后缀，过早截断可能失去关键监督。

本阶段只做小规模验证。

不能与主要 On-Policy GKD 训练混在一起。

---

# 十二、P37-K：创新性审计

必须检索：

1. On-Policy Distillation。
2. Grammar-Constrained On-Policy Distillation。
3. Constrained Teacher Distribution Distillation。
4. Student-prefix Teacher Adaptation。
5. Self-generated Prefix Learning。
6. Exposure Bias Reduction。
7. Constrained Decoding Knowledge Transfer。

重点区分：

- 原始 GKD 已有机制。
- P36 已完成的静态 C2 Soft KD。
- P37 的学生自身 Prefix 采样。
- C2 Mask Teacher Distribution。
- 非法 Prefix 的截断与状态同步机制。

不能直接把原始 GKD 移植到 MatterGPT 称为原创。

真正可能的贡献是：

**针对结构化序列生成，设计由学生自身 Prefix 驱动、由动态 C2 Parser 状态定义教师分布的在线约束蒸馏机制。**

但必须通过实验证明它优于普通 GKD、静态 Soft KD 和 RFT。

输出：

`reports/P37_novelty_audit.md`

---

# 十三、P37-L：执行顺序

严格按顺序：

### 第一阶段：CPU 机制审计

完成：

- 初始化审计。
- Prefix Parser 同步。
- Teacher Distribution。
- Student Distribution。
- 非法 Token 处理。
- 梯度测试。
- P36 Offline Soft KD 复现。

### 第二阶段：单 Seed Pilot

使用 Seed 42。

比较：

- MLE。
- RFT。
- Offline Soft KD。
- On-Policy GKD。

每臂先完成 200—357 更新的统一预算。

Pilot 生成评价每臂每种解码至少 128 条。

### 第三阶段：独立决策

判断：

- 是否真正改善 Student 自身 Prefix。
- 是否改善 C0 生成。
- 是否优于 RFT。
- 是否优于 P36 Soft KD。

不通过则 STOP。

### 第四阶段：三个 Seed 正式实验

只有 Pilot 通过才启动：

- Seed 42。
- Seed 43。
- Seed 44。

每个实验臂每种解码目标 500 条生成请求。

### 第五阶段：Prefix-only 消融

只有完整 On-Policy GKD 通过后才执行。

### 第六阶段：联合实验

本阶段不与其他算法组合。

不得提前加入 C2 蒸馏、GRPO、MRT、MAP-Elites 或其他损失。

---

# 十四、P37-M：资源管理

首先检查：

```bash
nvidia-smi
lscpu
free -h
df -h
```

不得终止其他训练任务。

### CPU 阶段

优先完成全部机制审计。

### GPU Pilot

先使用一张空闲 GPU。

Teacher 使用冻结权重。

Student 使用独立权重。

尽量批量执行 Teacher 和 Student 前向，但保证 Prefix 一一对应。

### GPU 正式实验

只有 Pilot 通过后才安排三个 Seed。

训练 Rollout、Teacher Forward、Student Backward 和生成评价成本必须分别统计。

不能只计算反向训练时间。

### CPU 重构

优先采用 P17、P30 已验证的并行结构重构流水线。

保持 C0/C2 相同评价规则。

---

# 十五、P37 交付物

建立：

`experiments/P37_on_policy_distillation/`

生成：

1. `reports/P37_initialization_audit.md`
2. `reports/P37_cpu_mechanism_audit.md`
3. `reports/P37_gkd_source_audit.md`
4. `reports/P37_distillation_objective.md`
5. `reports/P37_on_policy_rollout_audit.md`
6. `reports/P37_teacher_student_distribution.md`
7. `reports/P37_training_results.md`
8. `reports/P37_offline_online_comparison.md`
9. `reports/P37_student_constraint_transfer.md`
10. `reports/P37_C0_C2_generation_results.md`
11. `reports/P37_diversity_analysis.md`
12. `reports/P37_equal_compute_analysis.md`
13. `reports/P37_novelty_audit.md`
14. `reports/P37_decision.md`
15. `reports/P37_experiment_summary.csv`

所有实验保存：

- Teacher Checkpoint。
- Student Checkpoint。
- Rollout Manifest。
- Prefix Graph State。
- Teacher C2 Legal Mask。
- Teacher Logits。
- Student Logits。
- Distillation Loss。
- 逐 Token 违例记录。
- 训练日志。
- 逐样本生成结果。
- 逐样本结构重构结果。
- 统计脚本。
- SHA256 清单。

---

# 十六、最终必须回答的问题

1. P36 失败是否主要与 Student Prefix 分布不一致有关？
2. Student C0 Rollout 是否能产生足够有效的合法 Prefix？
3. Teacher 是否能够在 Student 自己的 Prefix 上提供正确 C2 分布？
4. On-Policy GKD 是否降低 Student 自身轨迹上的非法 Token 概率？
5. 是否改善 C0 合理唯一结构产出？
6. 是否优于 P36 Offline Soft KD？
7. 是否优于 Positive-only RFT？
8. 是否保持几何多样性？
9. 是否损害形成能条件控制？
10. 是否存在明显的训练成本问题？
11. 是否能够通过三个 Seed 正式验证？
12. 是否具有区别于普通 GKD 的独立算法贡献？
13. 是否有资格作为毕业论文第二个核心创新？

---

# 十七、执行纪律

1. P14—P36 历史文件只读。
2. 不覆盖历史 Checkpoint。
3. Teacher 始终冻结。
4. Student 从相同 Teacher Checkpoint 复制初始化。
5. Student 必须使用 C0 生成自己的 Prefix。
6. Teacher 必须在同一 Prefix 上计算 C2 分布。
7. 非法 Token 产生后停止该 Rollout，不得偷偷修正。
8. 空合法集合不得强行归一化。
9. Teacher 和 Student 不得使用不同 Tokenizer。
10. 不使用未经认证的旧 Alex 数据。
11. 不使用测试集构造 Rollout 训练数据。
12. 所有 C0 使用 P28 修复后的首 EOS 读出。
13. 不把固定 Prefix 指标当作 On-Policy 成功证据。
14. 不把代理预测当作 DFT。
15. Hard KD、Soft KD、RFT 和 On-Policy GKD 必须明确区分。
16. 不通过增加 Token 曝光制造收益。
17. 不只报告最佳 Seed。
18. 不在单 Seed Pilot 失败后扩大正式实验。
19. 不在没有独立收益前组合其他算法。
20. 所有 STOP 和失败结果完整留档。

**本阶段最高优先级：让学生在自己真实生成的 Prefix 上接受 C2 教师分布监督，并验证这种在线蒸馏能否真正改善 C0 自由生成，而不是只改善固定前缀上的概率指标。**

现在开始执行 P37。