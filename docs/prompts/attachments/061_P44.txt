# P44：Grammar-aware Complete Event Denoising
# 面向 SLICES 结构化生成的完整事件去噪预训练

## 一、研究目标

项目目录：

`@PROJECT_ROOT@`

毕业论文：

《基于深度学习的材料逆向生成》

本阶段研究计算机领域的：

- Self-supervised Learning
- Denoising Autoencoder
- Structured Sequence Modeling
- Event-level Denoising
- Span Corruption
- Autoregressive Language Modeling
- Transformer Pretraining

### 1. 研究背景

P43 已完成结构事件表示与去噪算法的 CPU 机制验证。

目前得到以下结果：

| 检查项目 | 结果 |
|---|---|
| 结构事件表示 | 2,141 条监督序列全部通过 Token 往返 |
| 无标签语料 | 24,668 条全部通过 Token 往返 |
| 事件级序列缩短 | 56.97% |
| 层次化事件生成 | STOP |
| D3 完整事件去噪 | GO |
| D5 图依赖事件遮蔽 | 通过 CPU 门槛，暂作备选 |

D3 相对普通 Token Span Denoising：

- 恢复 NLL 降低 0.2803 nat。
- 95% CI：[0.2634, 0.2968]。
- 完整边恢复率提高 6.15 个百分点。
- 95% CI：[5.58, 6.76]。

但这些结果只证明 D3 在结构事件恢复任务上具有优势，尚未证明它能改善自回归材料生成。

### 2. 本阶段核心研究问题

**结构事件级去噪预训练，是否比普通 Token Span Denoising 和 MLE 更有利于 MatterGPT 学习 SLICES 中节点、边、端点和周期标签之间的结构依赖？**

进一步验证：

1. D3 是否改善自监督恢复能力？
2. D3 是否改善后续条件生成的验证 NLL？
3. D3 是否改善 C0 自由生成？
4. D3 是否在 C2 强约束下进一步提高合理唯一结构产出？
5. D3 是否提高每分钟合理且唯一的结构数量？
6. D3 是否保持几何多样性？
7. D3 是否优于普通 Token Span Denoising？
8. D3 的收益是否能够在相同计算预算下成立？

### 3. 本阶段范围

本轮只进行：

- D3 完整结构事件去噪预训练。
- MLE 对照。
- 普通 Token Span Denoising 对照。
- 相同条件监督微调。
- 单 Seed 生成评价。
- 统计与机制分析。

不进行：

- D5 训练。
- Event-level Transformer。
- Pointer Network。
- Cross-Attention。
- AdaLN。
- GRPO。
- DPO。
- KD。
- 新的结构化输出头。
- 新的材料物理约束。
- 新的 DFT 计算。

新目录：

`experiments/P44_grammar_aware_event_denoising/`

P14—P43 历史数据、报告和 Checkpoint 全部只读。

---

# 二、P44-A：历史实验与 D3 实现审计

首先读取：

`experiments/P43_structured_sequence_research/`

重点文件：

- `reports/P43_event_representation_audit.md`
- `reports/P43_event_statistics.md`
- `reports/P43_grammar_denoising_design.md`
- `reports/P43_cpu_mechanism_validation.md`
- `reports/P43_checkpoint_compatibility.md`
- `reports/P43_ablation_and_independence_design.md`
- `reports/P43_decision.md`
- P43 D3 事件遮蔽代码。
- P43 D3 Corruption Manifest。
- P43 D3 CPU Probe 结果。

同时读取：

### P27

`experiments/P27_pretrain_transfer/`

重点：

- 普通自监督预训练结果。
- 等算力直接训练结果。
- 训练 Token 数量。
- Checkpoint 初始化。
- 验证 NLL。
- C0/C2 生成结果。

### P28

`experiments/P28_fudge_mbr/`

重点：

- `reports/P28_P27_C0_readout_reaudit.md`

确保所有 C0 使用修复后的首 EOS 读出。

### P30

`experiments/P30_constrained_curriculum/`

重点：

- C0/C2 强基线。
- 合理结构产出。
- 几何多样性。
- 端到端吞吐。

### A1. D3 实现核查

必须使用 P43 已经通过 CPU 验证的 D3 实现。

不得自行修改：

- 事件边界。
- 事件类型。
- 事件遮蔽规则。
- 破坏比例。
- 事件恢复目标。
- 事件序列化。
- 原始 Token 映射。

如果发现 P43 实现存在问题，先报告，不允许直接修改后继续训练。

### A2. Checkpoint 兼容性

核实：

- 原始 MatterGPT 架构。
- Token Embedding。
- Position Embedding。
- Transformer Backbone。
- Causal Attention Mask。
- LM Head。
- Tokenizer。
- Vocabulary。
- EOS。
- Padding。
- 特殊 Token。

本阶段原则上：

**不增加词表，不改变模型架构，不修改原始 LM Head，不改变 Causal Attention。**

所有实验尽可能复用原始 MatterGPT 参数。

### A3. 初始化选择

根据 P43 执行方案，确定共同初始化 Checkpoint。

优先使用 P27/P17 中已经验证的原始 MatterGPT Seed 42 对应初始化。

必须明确区分：

- 原始预训练权重。
- 形成能条件微调权重。
- P17 M1 权重。
- P27 预训练权重。
- P43 CPU Probe 权重。

不能混用不同阶段的模型。

三个实验臂必须使用完全相同的初始 Checkpoint。

保存 SHA256。

输出：

`reports/P44_initialization_and_implementation_audit.md`

---

# 三、P44-B：明确 D3 的训练机制

这是本阶段最重要的技术部分。

## B1. 原始自回归训练

MatterGPT 原始目标：

\[
L_{\mathrm{MLE}}
=
-\sum_{t=1}^{T}
\log P_\theta(s_t|s_{<t},c)
\]

其中：

- \(S\)：原始 SLICES Token 序列。
- \(c\)：可用的目标属性条件。
- \(T\)：有效序列长度。

模型使用因果 Attention。

## B2. 普通 Token Span Denoising

将原始 Token 序列进行连续片段遮蔽：

\[
\tilde S_{\mathrm{span}}
=
\operatorname{Corrupt}_{\mathrm{token}}(S)
\]

训练模型恢复被遮蔽的 Token。

作为 D3 的通用去噪对照。

必须使用 P43 已经验证的 Token Span Corruption 口径。

## B3. D3 完整结构事件去噪

先通过 P43 Parser 得到：

\[
E=(e_1,e_2,\ldots,e_K)
\]

每个 \(e_k\) 对应完整结构事件。

从事件序列中选择完整事件：

\[
M\subseteq\{e_1,\ldots,e_K\}
\]

构造：

\[
\tilde E=\operatorname{Corrupt}_{D3}(E,M)
\]

模型根据被破坏的上下文恢复完整事件对应的原始 Token 序列。

最终目标：

\[
\boxed{
L_{\mathrm{D3}}
=
-\sum_{t\in\mathcal M}
\log P_\theta(s_t|s_{<t},\tilde S)
}
\]

其中 \(\mathcal M\) 是 D3 需要恢复的有效监督 Token 位置。

具体输入拼接、Target 组织、Loss Mask 和 Attention Mask 必须复用 P43 已经通过 CPU 验证的方案。

不能自行创造一个与 P43 不同的 D3 实现。

## B4. 因果 Transformer 的特别检查

MatterGPT 使用因果 Transformer。

必须核查：

1. 被破坏序列如何输入模型？
2. 恢复目标如何构造？
3. 是否使用已有特殊 Token？
4. 是否增加了新 Token？
5. 是否改变原始 Attention Mask？
6. 恢复目标是否可以看到完整的受破坏上下文？
7. 是否存在未来真实 Token 泄漏？
8. Target 是否与 Input 正确分离？
9. Padding 是否正确屏蔽？
10. EOS 是否正确处理？

如果采用 Decoder-only 的 Prefix + Target 训练形式，必须明确说明：

- Corrupted Source 如何构造。
- Target 从哪里开始。
- Target 如何访问 Corrupted Source。
- Target 内部如何保持因果性。
- Source 中哪些 Token 被替换或删除。
- 是否有任何被遮蔽的真实 Token 通过其他路径泄漏。

不得为了实现双向去噪而擅自将 Causal Attention 改成 Bidirectional Attention。

如果 P43 已验证的实现本身需要修改 Attention 机制，必须先重新审计，不能声称复用原始因果 Transformer。

输出：

`reports/P44_denoising_objective_audit.md`

---

# 四、P44-C：建立三个正式实验臂

本阶段只使用三个实验臂。

| 编号 | 方法 | 训练目标 |
|---|---|---|
| M0 | MLE | 普通 Next Token Prediction |
| M1 | Token Span Denoising | 普通 Token 连续片段恢复 |
| M2 | D3 Complete Event Denoising | 完整结构事件恢复 |

### M0：MLE

使用原始 SLICES 序列。

训练：

\[
L_0=L_{\mathrm{MLE}}
\]

### M1：Token Span Denoising

使用普通 Token Span Corruption。

训练：

\[
L_1=L_{\mathrm{Span}}
\]

### M2：D3

使用 P43 验证过的完整结构事件遮蔽。

训练：

\[
L_2=L_{\mathrm{D3}}
\]

### 关键要求

三臂必须：

- 相同初始 Checkpoint。
- 相同训练 Crystal Group。
- 相同数据划分。
- 相同条件输入口径。
- 相同 Optimizer 类型。
- 相同学习率策略。
- 相同 Batch Size。
- 相同精度设置。
- 相同梯度裁剪。
- 相同验证频率。

不允许只给 D3 更长的训练时间。

不允许只给 D3 更多训练样本。

不允许通过改变数据划分制造收益。

输出：

`reports/P44_experiment_design.md`

---

# 五、P44-D：训练预算与公平性控制

P27 已经说明：

只比较相同更新次数不够。

必须同时关注 Token 曝光和 GPU 成本。

## D1. 三种预算口径

分别统计：

### Equal Updates

三个实验臂的 Optimizer Updates 相同。

### Equal Supervised Tokens

三个实验臂实际参与 Loss 的有效 Target Token 数量相同。

### Equal GPU Hours

三个实验臂的 GPU 实际训练成本相同。

由于三个目标不一定能够同时严格满足，本阶段必须：

1. 预先指定主要预算口径。
2. 尽可能完成匹配对照。
3. 报告其他预算下的实际差异。
4. 不通过增加 D3 的有效监督 Token 制造收益。

建议将**Equal GPU Hours 作为最终实用性比较的主要口径**，同时建立 Equal Supervised Tokens 对照。

如果单次 Pilot 预算无法完成两个完整预算口径，则优先保证 Equal Supervised Tokens，额外提供 GPU Hours 归一化分析，并明确无法严格证明等算力优势。

### D2. 统计有效 Token

分别统计：

- Input Tokens。
- Target Tokens。
- Masked Tokens。
- Event Tokens。
- Padding Tokens。
- Effective Supervised Tokens。

不得把 Padding 计入监督 Token。

不得把输入 Token 和 Target Token 混为一谈。

### D3. 训练预算

P43 估计单 Seed Pilot 的训练 GPU 成本约 0.45—1.3 GPU·h。

这只是预算估计，不是实测结果。

先进行短时 Benchmark，再确定正式训练预算。

不允许超过预算后静默延长训练。

如果实际速度明显偏离估计，先报告。

输出：

`reports/P44_compute_budget_audit.md`

---

# 六、P44-E：数据集和训练划分

使用 P26/P43 已冻结的结构数据。

优先使用经过审计的 24,668 条无标签 SLICES 语料。

但必须先核实：

- 训练集数量。
- 验证集数量。
- Crystal Group 数量。
- 训练和验证是否存在同晶体不同序列。
- P43 D3 的原始数据划分。

不能直接将 24,668 条全部当作独立结构。

### E1. 训练数据

只使用训练 Crystal Group。

D3 和 M1 使用同一批训练结构。

M0 使用相同来源的训练数据。

### E2. 验证数据

使用 P43 已冻结的验证 Crystal Group。

验证数据不能用于：

- 调整训练数据划分。
- 重新拟合 Corruption 参数。
- 构造训练 Mask。
- 选择训练样本。

### E3. 条件监督数据

Denoising Pretraining 完成后，如果 P44 采用条件生成微调：

三个实验臂必须使用完全相同的形成能监督数据。

只使用 P26 审计后的训练标签。

验证集和测试集保持隔离。

### E4. 数据泄漏

必须核查：

- 同一 Crystal ID。
- 同一结构不同 SLICES。
- 同一 CIF 的不同序列化。
- 不同数据库来源的等价结构。

不能让等价结构跨训练和验证集。

输出：

`reports/P44_dataset_split_audit.md`

---

# 七、P44-F：正式单 Seed Pilot 训练

本阶段使用 Seed 42。

只运行：

- M0 MLE。
- M1 Token Span Denoising。
- M2 D3 Complete Event Denoising。

不训练 D5。

不训练其他架构。

### F1. 初始化

三个实验臂从完全相同的 Checkpoint 复制。

初始化 SHA256 必须一致。

训练后分别保存独立 Checkpoint。

不能共享可更新参数。

### F2. 训练过程

每个实验臂记录：

- Update Step。
- Training Loss。
- Validation Loss。
- Effective Supervised Tokens。
- Input Tokens。
- Target Tokens。
- GPU Memory。
- GPU Utilization。
- Forward Time。
- Backward Time。
- Data Loading Time。
- Optimizer Time。
- Gradient Norm。
- Learning Rate。
- GPU Hours。

### F3. 验证频率

三个实验臂使用相同验证频率。

记录：

- MLE Validation NLL。
- Span Denoising Validation NLL。
- D3 Validation NLL。
- Token Accuracy。
- Event Recovery Accuracy。
- Complete Edge Recovery Rate。

注意：

不同训练目标的 Loss 数值不能直接横向比较。

必须在统一的自回归验证任务上比较三个实验臂。

### F4. 训练稳定性

检查：

- Loss 是否正常下降。
- 是否出现梯度爆炸。
- 是否出现梯度消失。
- 是否出现过拟合。
- 是否发生训练目标与生成目标不匹配。
- 是否发生灾难性遗忘。

如果训练出现明显异常，停止当前实验臂并保留完整日志。

输出：

`reports/P44_training_results.md`

---

# 八、P44-G：统一条件微调

如果 P43 的正式执行方案包含条件微调，则三个实验臂必须执行完全相同的后续微调。

如果 P43 没有规定微调流程，必须先确认 P27 的训练配置，再冻结统一方案。

### G1. 条件微调

使用：

- 同一形成能训练数据。
- 同一 Crystal Group 划分。
- 同一模型初始化阶段。
- 同一优化器。
- 同一更新预算。
- 同一有效监督 Token 数。

三个实验臂分别微调。

不能只给 D3 更长的微调时间。

### G2. 目的

验证：

D3 学到的结构事件恢复能力能否迁移到有条件的自回归 SLICES 生成。

如果 D3 只改善无条件去噪，不改善条件生成，则不能认定研究目标成功。

### G3. 重要对照

必须比较：

- 直接条件 MLE。
- Token Span Denoising + 条件微调。
- D3 + 条件微调。

输出：

`reports/P44_conditional_finetuning.md`

---

# 九、P44-H：单 Seed 生成评价

这是本阶段最终放行的核心。

三个实验臂训练完成后，分别使用相同配置进行生成。

### H1. 评价规模

每个实验臂：

- C0：至少 128 条请求。
- C2：至少 128 条请求。

三个实验臂共：

\[
3\times2\times128=768
\]

条生成请求。

所有请求必须保留，包括失败样本。

### H2. 配对设置

三个实验臂使用相同：

- 目标形成能条件。
- 晶系条件。
- Sampling Seed。
- Sampling 参数。
- C0/C2 规则。
- CIF 重构后端。
- StructureMatcher。
- 首 EOS 读取。

每个请求使用唯一 Request ID。

不同实验臂的同一 Request ID 必须具有完全相同的条件。

### H3. 读出规则

必须使用 P28 修复后的首 EOS 读取：

1. 找到第一个 EOS。
2. 正确截断序列。
3. 删除 EOS 后续写。
4. 删除 Padding。
5. 保留完整失败记录。

不能重新引入 P27/P28 的历史读出错误。

### H4. 结构生成指标

分别报告 C0 和 C2：

1. Syntax Validity。
2. SLICES Parse Success。
3. Periodic Graph Validity。
4. Reconstruction Success。
5. Reasonable Structure Rate。
6. Unique Valid Structures。
7. Training-set-excluded Valid Structures。
8. Geometric Diversity。
9. EOS Error Rate。
10. Long-sequence Closure Success。

### H5. 最关键指标

必须计算：

\[
Q_{\mathrm{unique}}
=
\frac{N_{\mathrm{reasonable,unique}}}
{T_{\mathrm{generation+reconstruction}}}
\]

也就是：

**每分钟合理且唯一的三维结构数量。**

不能只报告生成 Token/s。

不能只报告解析成功率。

不能只报告 D3 恢复 NLL。

### H6. 属性评价

使用现有冻结 P0 形成能代理模型。

报告：

- Formation Energy Proxy MAE。
- Target Hit Rate。
- 合理结构中的代理命中率。

必须标记为代理评价。

不得将其称为 DFT 验证。

输出：

`reports/P44_generation_results.md`

---

# 十、P44-I：多样性和新颖性分析

D3 可能提高结构事件恢复能力，但也可能使模型更倾向于生成训练集中的常见结构。

必须专门检查。

### I1. 几何多样性

使用 P30 冻结几何指纹：

- 平均两两距离。
- 平均最近邻距离。
- 几何簇数量。
- 独立结构数量。

使用独立角度指纹作为辅助评价。

不能修改 P30 的指纹参数来提高 D3 的结果。

### I2. 新颖性

检查：

- 与训练集的 StructureMatcher 匹配。
- 与验证集的结构匹配。
- 与测试集的结构匹配。
- 训练集外合理唯一结构数量。
- 训练集外结构比例。

如果与测试结构等价，必须隔离并单独报告。

### I3. 多样性护栏

相对 M0：

几何多样性原则上不得低于 90%。

如果 D3 提高结构有效率但明显牺牲几何多样性，必须报告这一取舍。

### I4. 结构重复

区分：

- Token 序列重复。
- SLICES 字符串不同但结构等价。
- 真正不同的三维晶体结构。

不能将不同字符串直接视为新颖结构。

输出：

`reports/P44_diversity_novelty_analysis.md`

---

# 十一、P44-J：训练与推理成本分析

必须统计完整成本。

### J1. 训练成本

- M0 GPU Hours。
- M1 GPU Hours。
- M2 GPU Hours。
- 数据加载成本。
- 训练吞吐。
- 有效监督 Token/s。
- 峰值显存。

### J2. 推理成本

- C0 Token/s。
- C2 Token/s。
- 单样本生成时间。
- CPU Parser 时间。
- CIF Reconstruction 时间。
- StructureMatcher 时间。

### J3. 端到端成本

计算：

\[
Q_{\mathrm{unique}}=
\frac{\text{合理唯一结构数量}}
{\text{生成 + 重构总耗时}}
\]

还要报告：

\[
Q_{\mathrm{total}}
=
\frac{\text{合理唯一结构数量}}
{\text{训练耗时 + 评价耗时}}
\]

分别比较：

- 单次部署推理效率。
- 包含预训练的总体成本。

不能只报告 D3 的训练损失改善。

### J4. 公平性

如果 D3 的训练耗时高于 MLE：

必须报告增加的训练成本是否换来了足够的生成收益。

如果 D3 需要更长推理时间，也必须计算实际端到端产出。

输出：

`reports/P44_compute_efficiency.md`

---

# 十二、P44-K：单 Seed Pilot 的放行标准

P44 是单 Seed Pilot。

通过后只能进入三 Seed 正式实验，不能直接宣称论文创新已经成立。

## GO：进入三 Seed 正式实验

必须满足：

1. D3 实现与 P43 CPU 版本一致。
2. 不存在未来 Token 泄漏。
3. 原始 Tokenizer 和 LM Head 保持兼容。
4. D3 恢复 NLL 优于 M1。
5. 统一自回归验证 NLL 没有明显退化。
6. D3 的 C2 合理唯一结构产出高于 M0 和 M1，或有足够明确的正向效应及复核价值。
7. 每分钟合理唯一结构数量具有正向改善。
8. 几何多样性通过护栏。
9. 形成能代理评价没有严重退化。
10. 训练成本合理。

## CONDITIONAL GO

如果：

- D3 恢复任务明显改善。
- 自回归 NLL 有改善。
- 但 128 条生成请求不足以确认收益。

允许进行一次有限扩展 Pilot。

不能直接启动三个 Seed。

## STOP

出现以下任一情况：

- D3 只改善恢复 NLL。
- D3 不优于普通 Span Denoising。
- C2 合理唯一结构没有改善。
- 只改善 C0，C2 没有收益。
- 几何多样性明显退化。
- 代理形成能 MAE 明显退化。
- 训练成本远高于收益。
- 生成吞吐下降抵消结构产出提升。
- 发现数据泄漏或 Attention Mask 错误。

如果 STOP，完整保留结果，不再无限调整 Mask 比例和训练超参数。

---

# 十三、P44-L：正式三 Seed 实验计划

只有单 Seed Pilot 通过后才执行。

训练 Seed：

- 42。
- 43。
- 44。

实验臂：

- M0 MLE。
- M1 Token Span Denoising。
- M2 D3。

每个 Seed 独立初始化、独立训练、独立保存 Checkpoint。

每个实验臂、每种解码方式：

目标 500 条请求。

资源不足时最低 300 条。

正式实验总请求量：

\[
3\times3\times2\times500=9000
\]

条。

必须：

- 训练 Seed 分别报告。
- 使用配对目标条件。
- 使用配对 Sampling Seed。
- 按 Crystal Group 进行 Bootstrap。
- 报告 95% CI。
- 不把同一 Checkpoint 的多条请求当成独立训练 Seed。

三 Seed 正式实验不得根据 Pilot 结果任意改变训练目标。

如果正式实验与 Pilot 方向相反，必须如实报告。

---

# 十四、P44-M：算法新颖性与已有工作比较

必须重新核查 P43 的文献审计，并进一步比较：

1. BART Denoising。
2. T5 Span Corruption。
3. MASS。
4. Masked Language Modeling。
5. Graph Denoising。
6. Structured Denoising Autoencoder。
7. Molecular Graph Denoising。
8. Event-level Denoising。
9. Grammar-aware Pretraining。
10. Autoregressive Denoising Pretraining。

重点回答：

1. 完整结构事件遮蔽是否已有成熟研究？
2. 与普通 Span Corruption 的本质区别是什么？
3. 是否只是改变 Mask 粒度？
4. 是否利用了 SLICES 特有的事件依赖？
5. 是否能形成通用的结构化序列训练机制？
6. 是否比 P27 普通自监督预训练更有价值？
7. 是否能够真正改善自回归生成？
8. 是否具有独立于 C2 的算法贡献？

不能直接把 D3 称为原创。

如果只是将完整事件遮蔽迁移到 SLICES，论文应准确定位为：

**面向结构化材料序列的语法感知自监督去噪方法。**

只有经过严格对照并证明其生成收益，才进一步讨论算法创新。

输出：

`reports/P44_novelty_audit.md`

---

# 十五、P44-N：资源与执行纪律

首先检查：

```bash
nvidia-smi
lscpu
free -h
df -h
```

不得终止其他任务。

### GPU 使用

- 优先使用一张空闲 GPU。
- M0、M1、M2 分别独立运行。
- 不共享可更新模型参数。
- 不覆盖原始 Checkpoint。
- 保存训练配置和环境信息。

### 训练预算

P43 估计单 Seed Pilot 约 0.45—1.3 GPU·h。

这只是预估。

实际成本必须以运行日志为准。

### 训练期间

每个实验臂完成后立即：

- 保存 Checkpoint。
- 保存训练日志。
- 保存配置。
- 保存 SHA256。
- 运行验证。
- 检查 GPU 进程是否退出。

### CPU 评价

复用 P17/P30 已验证的并行重构流水线。

固定 Worker 数量。

报告实际 CPU 核数和墙钟时间。

不得只计算 GPU 解码时间。

---

# 十六、P44-O：交付物

建立：

`experiments/P44_grammar_aware_event_denoising/`

生成：

1. `reports/P44_initialization_and_implementation_audit.md`
2. `reports/P44_denoising_objective_audit.md`
3. `reports/P44_experiment_design.md`
4. `reports/P44_compute_budget_audit.md`
5. `reports/P44_dataset_split_audit.md`
6. `reports/P44_training_results.md`
7. `reports/P44_conditional_finetuning.md`
8. `reports/P44_generation_results.md`
9. `reports/P44_diversity_novelty_analysis.md`
10. `reports/P44_compute_efficiency.md`
11. `reports/P44_novelty_audit.md`
12. `reports/P44_decision.md`
13. `reports/P44_experiment_summary.csv`

保存：

- M0/M1/M2 Checkpoint。
- 初始化 SHA256。
- Tokenizer。
- Vocabulary。
- Event Manifest。
- Corruption Manifest。
- Training Config。
- Optimizer State。
- Training Log。
- Validation Log。
- 生成 Token ID。
- C0/C2 Sampling Config。
- CIF Reconstruction Results。
- StructureMatcher Results。
- Geometry Fingerprints。
- 统计脚本。
- SHA256 清单。

---

# 十七、最终必须回答的问题

1. D3 是否能够稳定复现 P43 的 CPU 恢复优势？
2. D3 是否优于普通 Token Span Denoising？
3. D3 是否优于 MLE？
4. 统一自回归验证 NLL 是否改善？
5. C0 合理唯一结构产出是否改善？
6. C2 合理唯一结构产出是否改善？
7. D3 是否提高长序列结构闭合成功率？
8. D3 是否保留几何多样性？
9. D3 是否增加训练集外合理结构？
10. D3 是否影响形成能代理评价？
11. D3 是否提高每分钟合理唯一结构产出？
12. D3 的训练成本是否合理？
13. 是否比普通 Span Denoising 具有额外生成收益？
14. 是否有资格进入三个 Seed 正式实验？
15. 是否具备成为计算机专业硕士毕业论文第二个核心算法创新的条件？

---

# 十八、严格执行纪律

1. P14—P43 历史文件只读。
2. 不覆盖历史 Checkpoint。
3. 只训练 Seed 42。
4. 只执行 M0、M1、M2。
5. 不执行 D5。
6. 不增加 Cross-Attention。
7. 不增加 Pointer Network。
8. 不增加 Graph Bias。
9. 不增加 AdaLN。
10. 不增加额外 Loss。
11. 不修改原始 C2。
12. 不修改原始 Tokenizer。
13. 不使用未经认证的旧 Alex 数据。
14. 不使用验证集和测试集训练。
15. 不使用未来 Token 构造 Prefix。
16. 不将去噪 NLL 改善等同于生成收益。
17. 不将代理预测称为 DFT。
18. 不通过增加 Token 曝光制造收益。
19. 不只报告最优 Checkpoint。
20. 不在单 Seed 失败后盲目扩大三个 Seed。
21. 所有 C0 使用 P28 修复后的首 EOS 读取。
22. 所有生成失败计入请求分母。
23. 所有模型使用相同条件和评价口径。
24. 所有主要结论报告效应量和 95% CI。
25. 如果 D3 没有超过 MLE 和普通 Span Denoising，停止当前版本。

**本阶段最高优先级：证明完整结构事件去噪不仅提高事件恢复能力，而且能够在相同训练预算下改善 MatterGPT 的自回归 SLICES 生成质量。**

现在开始执行 P44 单 Seed Pilot。