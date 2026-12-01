# P101：NIAM 节点身份表示的自由生成验证
# Node Identity-Aware Memory: Free-Generation Validation

## 一、研究目标

项目：

`@PROJECT_ROOT@`

硕士论文：

《基于深度学习的材料生成研究》

第一创新点候选：

C2：Dynamic Endpoint Reference and Closure-Budget Constrained Decoding。

训练强基线：

K2：Parallel Multi-Token Prediction。

结构引用方法：

PRA：Pointer Reference Attention。

新算法候选：

NIAM：Node Identity-Aware Memory。

PRA-K2：PRA 与 K2 的组合对照。

### P100 已有结论

P100 裁决为：

`GO — NIAM NODE IDENTITY MECHANISM ONLY`

三个独立训练 Seed 的机制测试结果：

| 比较 | 三 Seed 平均差 | 95% CI |
|---|---:|---:|
| NIAM 裸指针 Top-1 vs B0 | +0.547 pp | [+0.461,+0.632] |
| NIAM 裸指针 Top-1 vs 同参数对照 | +0.214 pp | [+0.113,+0.315] |
| NIAM 裸指针 NLL vs 同参数对照 | -0.0030 nats | 三 Seed 均下降 |
| NIAM 融合后端点 Top-1 vs B0 | +0.002 pp | [-0.007,+0.011] |

其中：

- B0：仅重新训练 Pointer Q/K。
- NIAM：加入节点身份表示。
- 同参数对照：控制新增参数量。
- Original PRA：未经 P100 Pointer 子模块改进的原始架构。

B0 相对原始裸指针的 Top-1 提高了 27.08 pp。

这说明原始 Hidden State 已经包含大量可提取的节点身份信息。

NIAM 在 B0 的基础上取得了小幅但稳定的额外收益。

然而，NIAM 的裸指针改善几乎没有传递到原 Gate 融合后的最终端点预测。

### 本轮核心假设

**NIAM 学到的节点身份信息可能在逐步自回归生成过程中产生累积收益，即使单步 Teacher-Forced 端点准确率的变化很小，也可能改善完整结构生成。**

这是待验证假设，不预设成立。

本轮目标：

1. 验证 NIAM 是否提高自由生成的合理唯一结构产出率。
2. 验证 NIAM 是否提高共同库外合理唯一结构产出率。
3. 判断收益是否超过 B0 和同参数对照。
4. 判断收益是否能跨三个训练 Seed 复现。
5. 验证节点身份预测改善能否传递到最终 SLICES 序列。
6. 判断是否值得将 NIAM 发展为论文第二创新点。

本轮不训练完整 MatterGPT。

不修改 Transformer Backbone。

不重新训练 K2。

不重新训练 PRA。

不修改 C2。

不修改 P96 后端。

不使用新的属性代理模型。

不开展 DFT。

允许使用 P100 已经训练并封存的 Pointer 子模块 Checkpoint 进行自由生成。

---

# 二、历史实验与 Checkpoint 恢复

首先恢复：

### P93

`experiments/P93_pra_k2_synergy_validation/`

恢复三个 Seed：

- 9301
- 9302
- 9303

四个历史模型：

- MLE
- K2
- PRA-MLE
- PRA-K2

### P96

`experiments/P96_component_aware_backend_repair/`

使用已经通过验收的多分量重构后端。

不得使用 P92/P93 的旧重构器。

### P97

`experiments/P97_multitarget_pra_k2_validation/`

只用于恢复多目标实验背景。

本轮主实验不重新开展四目标验证。

### P100

`experiments/P100_node_identity_reference_query/`

这是本轮最重要的输入。

恢复：

- 三个 Seed 的 Original PRA。
- B0：Q/K Recalibration。
- NIAM。
- Parameter-Matched Control。
- 原始 Vocabulary Head。
- Pointer Query/Key。
- Node Identity Memory。
- 原始 Fusion Gate。
- Node ID 映射。
- Pointer Candidate Mask。
- 全部训练配置。
- P100 独立测试结果。
- Checkpoint SHA256。

**必须使用 P100 已经训练完成的真实 Checkpoint，不得重新实现一个外观相似的 NIAM。**

逐个 Seed 检查：

1. Backbone SHA256。
2. Pointer 子模块 SHA256。
3. Node Identity 参数 SHA256。
4. Tokenizer SHA256。
5. 模型配置。
6. 属性归一化。
7. C2 配置。
8. Pointer Memory 更新规则。

如果某个 Seed 缺少 NIAM 或参数对照 Checkpoint：

标记 BLOCKED。

不得使用其他 Seed 的 Checkpoint 替代。

---

# 三、P101-A：实验设计与模型对照

本轮采用五个实验臂。

| 编号 | 方法 | 作用 |
|---|---|---|
| A0 | K2 | 最强训练基线 |
| A1 | Original PRA | 原始结构引用架构 |
| A2 | B0 | 只重新训练 Q/K |
| A3 | NIAM | 节点身份增强架构 |
| A4 | Parameter-Matched Control | 排除参数量影响 |

## A1：K2

使用 P93 中对应 Seed 的 K2 Checkpoint。

保持原始 K2 训练配置。

作为实际性能参考基线。

## A2：Original PRA

使用 P93 中对应 Seed 的 PRA-MLE Checkpoint。

不修改任何 Pointer 参数。

保持原始 Fusion Gate。

## A3：B0

使用 P100 对应 Seed 的 Q/K Recalibration Checkpoint。

Backbone 冻结。

只使用 P100 已训练的 Pointer 子模块。

## A4：NIAM

使用 P100 对应 Seed 的 NIAM Checkpoint。

保留：

- Node Identity Memory。
- 原始 Pointer Candidate 规则。
- 原始 Fusion Gate。
- 原始 Vocabulary Head。
- 原始 C2。

不额外训练。

不调整 Gate。

不调整融合权重。

## A5：Parameter-Matched Control

使用 P100 中真实训练的同参数对照。

不得重新构造一个不同的控制模型。

### 重要的公平性要求

A1、A2、A3、A4 必须使用相同的 PRA-MLE Backbone。

B0、NIAM 和同参数对照必须使用相同的初始化和训练合同。

A0 K2 是强基线，但由于其训练目标与 PRA-MLE 不同，只作为实际性能参考，不能将 NIAM 与 K2 的差异完全归因于节点身份模块。

本轮主要因果比较：

1. NIAM vs B0。
2. NIAM vs Parameter-Matched Control。
3. NIAM vs Original PRA。

K2 用于判断实际系统性能。

不将 PRA-K2 作为主实验臂，因为 P100 的 NIAM 子模块并未在 PRA-K2 Backbone 上完成对应训练。禁止未经验证直接移植。

---

# 四、P101-B：正式自由生成协议

这是本轮最重要的实验。

## B1. 生成目标

沿用 P93 的主目标：

形成能：

`-1.00 ± 0.35 eV/atom`

本轮主要验证结构生成能力。

不将结果外推为四目标属性控制能力。

P97 已经显示 PRA-K2 相对 K2 没有稳定的多目标收益，本轮不重复开展多目标实验。

## B2. 三个独立训练 Seed

使用：

- 9301
- 9302
- 9303

每个 Seed 内，五个实验臂使用完全配对的请求条件。

## B3. 正式请求规模

目标：

每个 Seed、每个实验臂500条正式请求。

总计：

\[
3\times5\times500=7500
\]

正式生成请求。

另外允许每个 Seed、每个实验臂20条工程冒烟请求。

冒烟请求不计入正式结果。

正式请求必须使用：

- 全新 Request ID。
- 全新采样 Seed。
- 独立冻结的 Request Manifest。

不得复用 P92—P100 的正式生成请求。

不得复用 P100 的 Teacher-Forced 测试结构作为生成请求。

## B4. 配对条件

同一 Seed 内：

- 五个实验臂使用相同属性目标。
- 使用相同采样 Seed。
- 使用相同 Temperature。
- 使用相同 Top-k。
- 使用相同 Top-p。
- 使用相同最大序列长度。
- 使用相同 C2。
- 使用相同停止条件。

所有模型在相同条件下进行自由自回归生成。

## B5. 正式请求冻结

生成前冻结：

- Request ID。
- 属性目标。
- Sampling Seed。
- 模型 Seed。
- Checkpoint SHA256。
- Temperature。
- Top-k。
- Top-p。
- 最大 Token 数。
- C2 配置。
- Parser 版本。
- P96 后端版本。
- 共同参考库版本。

正式测试开始后不得修改任何参数。

---

# 五、P101-C：NIAM 推理机制

本轮的核心是验证 P100 的节点身份收益是否能传递到完整生成。

## C1. 原始 Node Identity Memory

使用 P100 已验证的 NIAM 实现。

当前节点 Memory 只能包含已经声明的节点。

在位置 t：

\[
\mathcal N_t=
\{j\mid j\text{ 已在位置 }<t\text{ 声明}\}
\]

Pointer 只能访问：

\[
j\in\mathcal N_t
\]

必须保证：

- 同元素不同节点具有独立 Slot。
- 同一节点多次被引用时保持身份一致。
- 不同序列的 Node ID 不会发生跨样本混淆。
- 新节点声明后正确更新 Memory。
- 未来节点不进入候选集合。

## C2. Vocabulary/Pointer Fusion

严格使用 P100 的原始 Fusion Gate。

不允许：

- 新增 Gate。
- 修改 Gate Bias。
- 修改 Pointer Temperature。
- 修改 Vocabulary Temperature。
- 使用 P99 未验证的固定质量混合。
- 对 NIAM 单独调节概率融合权重。

这次的目的就是判断：

P100 已经验证的 NIAM 模块，在原始融合机制下能否改善完整生成。

如果没有收益，不能通过临时修改 Gate 挽救。

## C3. C2 概率路径

沿用 P100 已核查的实际概率流。

必须保持原始执行顺序。

记录：

- Vocabulary Logits。
- Pointer Scores。
- Fusion Gate。
- C2 Legal Mask。
- Renormalization。
- 最终输出 Token。

如果完整日志保存成本过高：

正式请求只保存必要的摘要和异常位置。

不必保存全部全词表 Logits。

但必须保证每个请求可以追溯到实际融合配置。

## C4. K2

K2 使用原始主推理 Head。

辅助 MTP Head 不得在自由生成中读取未来 Token。

本轮不修改 K2 推理方式。

---

# 六、P101-D：统一 C2 约束解码

五个实验臂全部使用相同 C2。

禁止针对 NIAM 单独修改合法 Token 集合。

必须统一：

1. 动态端点候选集合。
2. 历史节点引用规则。
3. 闭合预算。
4. EOS 预留。
5. 最大415 Token。
6. Temperature。
7. Top-k。
8. Top-p。
9. 终止条件。

特别检查：

NIAM 是否能够通过 Node Identity Memory 正确生成已经声明的节点引用。

但不能让 NIAM 绕过 C2。

如果某个节点身份在当前前缀中尚未声明：

绝不能将其加入 Pointer Candidate。

---

# 七、P101-E：统一 P96 重构评价

所有生成结果使用 P96 修复后的后端。

不得使用旧版重构器。

统一使用：

- Parser。
- 原生周期图验证。
- 多分量矩阵构造。
- 参数化结构族识别。
- 数值守卫。
- 几何初始化。
- 几何优化。
- CIF 输出。
- 合理性规则。
- StructureMatcher。
- 共同参考库。

## E1. 状态分类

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

只有 UNIQUE_CIF 可以计入唯一 CIF 成功。

PARAMETERIZED_FAMILY 和 UNDERDETERMINED 不计入合理唯一晶体数量。

不得随意设置断连分量的相对平移。

## E2. 结构合理性

沿用冻结的：

- 晶胞约束。
- 原子距离规则。
- 几何规则。
- CIF 验证。
- 去重标准。

不得降低合理性阈值。

不得修改 StructureMatcher 参数。

不得对 NIAM 单独放宽约束。

---

# 八、P101-F：核心评价指标

本轮的主要目标是结构生成。

不能只关注 Pointer Top-1。

## F1. 第一主要终点：合理唯一结构产出率

\[
Y_{\mathrm{valid}}
=
\frac{
N_{\mathrm{reasonable,unique}}
}{
N_{\mathrm{requests}}
}
\]

分母为全部正式请求。

## F2. 第二主要终点：共同库外合理唯一结构产出率

\[
Y_{\mathrm{novel}}
=
\frac{
N_{\mathrm{reasonable,unique,novel}}
}{
N_{\mathrm{requests}}
}
\]

参考库使用 P96 冻结的共同参考库。

严格区分：

- 严格库外。
- 扩展库外。

## F3. CIF 重构成功率

统计：

- CIF 写出成功率。
- 几何合格 CIF 比例。
- 唯一 CIF 比例。
- 参数化结构族比例。
- 欠定结构比例。

## F4. 结构多样性

统计：

- E2 周期图覆盖。
- E3 三维几何覆盖。
- 组成多样性。
- 节点数量分布。
- 边数量分布。
- 结构重复率。
- 最近邻结构距离。

不得将不同 SLICES 字符串直接当作不同晶体。

必须进行周期图和三维结构去重。

## F5. 属性代理指标

ALIGNN 和 P0 作为辅助评价器。

统计：

- ALIGNN 形成能命中率。
- P0 形成能命中率。
- ALIGNN 联合产出。
- P0 联合产出。
- 两个代理同时命中率。
- 两个代理分歧率。

不能将代理结果称为真实 DFT。

本轮不把属性联合产出作为 NIAM 的唯一主要终点。

---

# 九、P101-G：机制到自由生成的传递分析

这是本轮最重要的解释性研究。

要分析：

P100 的裸指针收益是否转化为自由生成收益。

## G1. 节点身份

统计：

- 节点身份 Top-1。
- 节点身份 Top-3。
- 同元素不同节点区分率。
- 同一节点重复引用一致性。
- Pointer Entropy。
- Pointer Candidate 数量。

## G2. 最终端点预测

统计：

- Endpoint Token Top-1。
- 合法集合内准确率。
- 融合头准确率。
- 无效引用率。
- 不同引用距离准确率。

## G3. 自回归生成结果

比较：

- 节点声明数量。
- 端点引用成功率。
- 原生图通过率。
- CIF 成功率。
- 合理唯一率。
- 库外合理唯一率。

## G4. 机制收益分解

建立以下关系：

\[
\text{Node Identity}
\rightarrow
\text{Pointer Prediction}
\rightarrow
\text{Endpoint Prediction}
\rightarrow
\text{Periodic Graph}
\rightarrow
\text{Unique CIF}
\]

分别统计每个阶段的变化。

重点判断：

1. NIAM 是否提高了正确节点身份的概率？
2. 提高的概率是否进入最终融合头？
3. 最终端点是否更准确？
4. 端点准确率提高是否改善周期图？
5. 周期图改善是否提高唯一 CIF 产出？
6. 结构收益是否主要来自减少断连图？
7. 是否只是改变了序列长度或节点数量分布？

不能仅凭相关性宣称机制因果成立。

## G5. 特别关注参数量对照

比较：

NIAM vs Parameter-Matched Control。

如果 NIAM 只优于 B0，但不优于同参数对照：

不能将收益归因于节点身份表示。

如果 NIAM 优于同参数对照，且最终结构指标也改善：

才有更充分依据支持 NIAM 的独立算法价值。

输出：

`reports/P101_mechanism_to_generation_analysis.md`

---

# 十、P101-H：三 Seed 统计分析

三个训练 Seed：

9301、9302、9303。

必须分别报告：

- 每个 Seed 的五个实验臂。
- Seed 级均值。
- Seed 级标准差。
- Seed 级配对差。
- Seed 级95%区间。
- 每个 Seed 的收益方向。

主要比较：

1. NIAM vs B0。
2. NIAM vs Parameter-Matched Control。
3. NIAM vs Original PRA。
4. NIAM vs K2。

其中：

NIAM vs B0 是最重要的机制比较。

NIAM vs Parameter-Matched Control 是最重要的参数量控制比较。

NIAM vs K2 是实际系统性能比较，不应当被解释为单一模块的因果效应。

请求级 Bootstrap 作为辅助。

不能将7500条请求当作7500个独立训练 Seed。

不能将同一结构产生的多个 Token 位置当作独立结构样本。

所有失败请求保留在分母。

## H1. 不设置固定3个百分点门槛

不再强制要求 NIAM 相对 B0 提高3个百分点。

综合判断：

- 收益大小。
- Seed 一致性。
- Seed 级区间。
- 结构合理性。
- 库外新颖性。
- 参数量。
- 推理成本。

如果收益较小但稳定，也可以作为有效的算法改进。

如果只有裸 Pointer 指标改善而自由生成没有改善：

不能进入第二创新点确认。

---

# 十一、P101-I：计算成本与吞吐

必须记录：

- 参数量。
- 新增参数。
- Pointer Memory。
- Query/Key 计算。
- Node Identity 计算。
- Fusion 开销。
- 单请求推理耗时。
- P50。
- P95。
- 峰值显存。
- GPU 时间。
- CPU 重构耗时。
- 每分钟合理唯一结构。
- 每分钟库外合理唯一结构。

特别比较：

NIAM vs B0。

NIAM vs Parameter-Matched Control。

NIAM vs K2。

如果 NIAM 提高结构质量，但明显降低吞吐：

必须报告 Pareto 权衡。

不能只报告准确率。

---

# 十二、P101-J：预先冻结的研究裁决

## GO

满足：

1. NIAM 相对 B0 的合理唯一结构产出有稳定正向结果。
2. NIAM 相对同参数对照也有正向结果。
3. 三个 Seed 方向一致，且 Seed 级统计提供支持。
4. 共同库外合理唯一率没有明显退化。
5. 收益能够在最终生成指标上观察到，而不只是裸 Pointer Top-1。
6. 计算成本可接受。

允许进入第二创新点最终验证。

## CONDITIONAL GO

如果：

- 合理唯一率有正向信号。
- 但库外新颖性、统计区间或计算成本存在限制。

保留 NIAM，允许一次针对性复核。

## STOP

如果：

- 只改善裸 Pointer Top-1。
- 最终端点预测不改善。
- 自由生成不改善。
- 同参数对照取得相近收益。
- 结构收益主要来自请求分布偶然变化。

停止当前 NIAM 路线。

不通过反复修改 Gate 无限挽救。

## BLOCKED

如果：

- P100 Checkpoint 不完整。
- 三 Seed 无法对齐。
- 正式 Request Manifest 无法建立。
- P96 后端无法使用。
- 预算不足以完成统一实验。

则保留未完成状态。

不得将部分实验包装成完整结论。

---

# 十三、P101-K：服务器与资源预算

服务器：

`compute-2`

物理 GPU：

0、6。

共享模式。

允许与其他任务共享 GPU。

禁止独占。

禁止终止其他用户进程。

禁止修改其他任务配置。

GPU 总预算上限：

**2.0 GPU·h。**

建议分配：

| 阶段 | GPU预算 |
|---|---:|
| Checkpoint 加载与工程冒烟 | 0.1 |
| 7500条正式生成 | 1.0 |
| 必要的日志与异常复核 | 0.2 |
| 预留 | 0.7 |
| 合计 | 2.0 |

ALIGNN/P0 优先使用已有 CPU 评价环境。

P96 CIF 重构和 StructureMatcher 使用 CPU。

如果预计7500条正式请求超过预算：

必须在正式 Request Manifest 冻结前统一缩减所有实验臂的请求数。

建议统一缩减至每 Seed、每臂300条。

不能只缩减 NIAM 或对照方法。

不能自动申请额外预算。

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

---

# 十四、P101-L：交付目录

新建：

`experiments/P101_niam_free_generation_validation/`

P14—P100 全部历史文件只读。

目录：

```text
P101_niam_free_generation_validation/
├── manifests/
│   ├── P101_checkpoint_manifest.csv
│   ├── P101_request_manifest.csv
│   └── P101_model_arm_manifest.csv
├── reports/
│   ├── P101_protocol.md
│   ├── P101_checkpoint_integrity.md
│   ├── P101_generation_results.md
│   ├── P101_reconstruction_results.md
│   ├── P101_structural_diversity.md
│   ├── P101_mechanism_to_generation_analysis.md
│   ├── P101_three_seed_statistics.md
│   ├── P101_compute_efficiency.md
│   ├── P101_algorithmic_novelty_assessment.md
│   ├── P101_next_stage_recommendation.md
│   └── P101_final_decision.md
├── reports/
│   ├── P101_experiment_summary.csv
│   ├── P101_per_seed_results.csv
│   ├── P101_per_request_results.csv
│   ├── P101_failure_attribution.csv
│   └── P101_compute_summary.csv
├── generated/
├── cif/
├── logs/
├── figures/
└── SHA256SUMS
```

保存：

- Checkpoint SHA256。
- Tokenizer SHA256。
- P100 子模块配置。
- 原始 SLICES。
- CIF。
- C2 状态。
- P96 重构状态。
- StructureMatcher 结果。
- ALIGNN/P0 结果。
- 失败记录。
- GPU/CPU资源账本。
- 完整 SHA256。

---

# 十五、最终必须提供的结果表

## 表一：三 Seed 主结果

| 方法 | Seed9301 | Seed9302 | Seed9303 | Mean±SD |
|---|---:|---:|---:|---:|
| K2 | | | | |
| Original PRA | | | | |
| B0 | | | | |
| NIAM | | | | |
| Parameter-Matched Control | | | | |

分别填入：

- CIF 成功率。
- 合理唯一率。
- 共同库外合理唯一率。
- E2 覆盖。
- E3 覆盖。
- ALIGNN 联合产出。
- P0 联合产出。

## 表二：关键配对差

| 比较 | 合理唯一率差 | 库外合理唯一率差 | ALIGNN联合产出差 | P0联合产出差 |
|---|---:|---:|---:|---:|
| NIAM − B0 | | | | |
| NIAM − Parameter Control | | | | |
| NIAM − Original PRA | | | | |
| NIAM − K2 | | | | |

必须提供三个 Seed 的原始差值及 Seed 级区间。

## 表三：机制传递

| 方法 | Node Identity Top-1 | Pointer Top-1 | Endpoint Top-1 | 合理唯一率 |
|---|---:|---:|---:|---:|
| Original PRA | | | | |
| B0 | | | | |
| NIAM | | | | |
| Parameter Control | | | | |

## 表四：成本与效率

| 方法 | 新增参数 | 平均延迟 | P95延迟 | GPU·h | 合理唯一结构/分钟 | 库外唯一结构/分钟 |
|---|---:|---:|---:|---:|---:|---:|
| K2 | | | | | | |
| Original PRA | | | | | | |
| B0 | | | | | | |
| NIAM | | | | | | |
| Parameter Control | | | | | | |

---

# 十六、最终必须回答的20个问题

1. P100 NIAM Checkpoint 是否完整？
2. 三个 Seed 的 Backbone 是否一致？
3. NIAM 与 B0 是否使用相同基础模型？
4. NIAM 是否保持 P100 原始 Fusion Gate？
5. NIAM 是否提高自由生成的合理唯一结构产出？
6. NIAM 是否超过 B0？
7. NIAM 是否超过同参数对照？
8. NIAM 是否超过原始 PRA？
9. NIAM 是否在三个 Seed 上保持收益方向一致？
10. NIAM 是否提高共同库外合理唯一结构产出？
11. NIAM 的裸 Pointer 收益是否传递到最终 Endpoint？
12. 最终端点预测是否改善？
13. 是否减少了无效节点引用？
14. 是否减少了断连周期图？
15. 是否增加了真正的 E2/E3 结构覆盖？
16. 是否提高了属性代理联合产出？
17. NIAM 的计算开销是多少？
18. 收益是否值得额外参数和推理成本？
19. 是否足以从 L2 任务适配发展为独立算法贡献？
20. 是否应该进入 P102，还是停止 NIAM 路线？

---

# 十七、研究纪律

- 不修改 P100 原始实验。
- 不修改 P93 Checkpoint。
- 不修改 K2。
- 不修改 PRA 原始实现。
- 不修改 NIAM。
- 不修改 Parameter-Matched Control。
- 不修改 C2。
- 不修改 P96。
- 不修改 Tokenizer。
- 不修改 D20000。
- 不修改形成能目标。
- 不修改合理性阈值。
- 不修改共同参考库。
- 不重新训练完整 Backbone。
- 不使用未来节点。
- 不使用未来 Token。
- 不允许 Pointer 访问未来 Memory。
- 不根据正式测试调整 Gate。
- 不根据正式测试选择 Temperature。
- 不根据正式测试调整 α。
- 不允许 NIAM 单独使用更宽松的 C2。
- 不将参数化结构族计入唯一 CIF。
- 不将裸 Pointer Top-1 当作生成收益。
- 不将请求级 Bootstrap 当作训练 Seed 级统计。
- 不将 ALIGNN/P0 当作真实 DFT。
- 不删除失败请求。
- 不混合不同实验轮次的请求制造新的确认性样本。
- 不超过2.0 GPU·h。
- 不独占 GPU。
- 不终止其他任务。
- 保留全部阴性结果。

---

# 十八、开始执行

现在正式启动 P101。

服务器：

`compute-2`

物理 GPU：

`0、6`

共享模式。

第一阶段：

1. 恢复 P100 的三个 Seed。
2. 核验 Original PRA、B0、NIAM、Parameter-Matched Control。
3. 恢复 K2 强基线。
4. 核对 Backbone 和子模块 SHA256。
5. 冻结五臂实验配置。
6. 冻结正式 Request Manifest。

第二阶段：

1. 运行工程冒烟测试。
2. 验证 NIAM Memory 更新。
3. 验证 Node ID 映射。
4. 验证 C2。
5. 验证 KV Cache。
6. 验证原始 Fusion Gate。
7. 检查无未来节点泄漏。

第三阶段：

1. 五臂三 Seed 自由生成。
2. 完成正式请求。
3. 使用 P96 后端重构。
4. 运行统一几何验证。
5. 完成去重和库外匹配。
6. 运行 ALIGNN/P0 代理评价。
7. 保留所有失败。

第四阶段：

1. 三 Seed 统计。
2. NIAM 与 B0 配对比较。
3. NIAM 与同参数对照比较。
4. NIAM 与原始 PRA 比较。
5. NIAM 与 K2 实际性能比较。
6. 分析节点身份到端点预测的传递。
7. 分析结构质量与计算效率。

第五阶段：

1. 判断 NIAM 是否具有自由生成收益。
2. 判断收益是否独立于参数量。
3. 判断收益是否具有跨 Seed 稳定性。
4. 判断是否值得作为论文第二创新点。
5. 给出 P102 研究建议。

如果 Checkpoint 或训练配置不完整：

先修复恢复流程，不得重新训练代替。

如果数据泄漏无法排除：

暂停正式实验。

如果预算不足：

统一降低五臂请求数，不得只保留 NIAM。

如果 NIAM 只改善裸 Pointer Top-1，没有改善最终结构生成：

正式 STOP 当前路线。

不要通过重新调整 Gate 无限挽救。

**本轮真正的目标：验证节点身份表示能否从局部 Pointer 预测改善，真正转化为自回归晶体生成质量的提升。如果成功，NIAM 才有资格进入第二创新点最终确认；如果失败，就保留 P100 的机制研究成果，停止当前路线。**