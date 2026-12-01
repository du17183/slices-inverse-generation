# P49：Sequential Multi-Token Prediction for SLICES
# 面向 SLICES 结构化生成的顺序式多 Token 预测研究

## 一、研究目标

项目目录：

`@PROJECT_ROOT@`

毕业论文：

《基于深度学习的材料逆向生成》

研究方向：

- Transformer 架构。
- Multi-Token Prediction。
- Sequential Prediction。
- Conditional Language Modeling。
- Structured Sequence Generation。
- Auxiliary Prediction。
- 自回归生成。

本阶段继续研究 MTP，不启动 Mamba-2，不启动 VAE，不重新开展 D3 去噪。

核心研究问题：

**相较于独立预测未来多个 Token，让未来预测模块显式利用前一个真实 Token，是否能够改善 MatterGPT 对 SLICES 结构化序列的学习能力和生成质量？**

本阶段采用单 Seed Pilot。

只有通过后才进入三个独立训练 Seed 的正式实验。

---

# 二、历史实验与研究背景

首先读取 P45—P48 的完整实验结果。

重点路径：

`experiments/P45_advanced_sequence_architecture/`

`experiments/P46_mtp_k2_replication/`

`experiments/P47_constraint_aware_mtp/`

`experiments/P48_mtp_auxiliary_task_optimization/`

### 2.1 P45

标准 Parallel MTP K=2：

- C0：153/300。
- C2：284/300。
- 同曝光 MLE：C0 174/300，C2 252/300。

K=3 和 EA1 均 STOP。

### 2.2 P46

K=2 完成三个独立训练 Seed。

相对同曝光 MLE：

- C0：−4.20 pp。
- C2：+9.67 pp。
- C2 95% CI：[+4.64, +14.69]。
- 下一词 NLL 降低 0.303 nat/token。
- 长序列 NLL 降低 0.467 nat/token。

近似等 GPU 时间下，C2 收益仍有 +8.80 pp。

但存在 C0 和形成能代理评价的性能权衡。

结论为 INCONCLUSIVE。

### 2.3 P47

Constraint-aware MTP STOP。

动态约束压力没有产生超出简单固定权重的可靠收益。

不再重复 CA-MTP。

### 2.4 P48

GP-MTP 和 S-MTP 均未通过机制准入。

固定辅助权重存在性能权衡：

| 权重 | C0 合理唯一 | C2 合理唯一 | C2 训练集外唯一 |
|---|---:|---:|---:|
| λ=0.50 | 193 | 263 | 205 |
| λ=0.75 | 170 | 269 | 232 |
| 标准 MTP | 167 | 265 | 236 |

P48 最终 STOP。

### 2.5 本阶段研究定位

不再研究：

- 固定辅助权重的无限调参。
- CA-MTP。
- GP-MTP。
- S-MTP。
- EA1。
- K=3。
- D3。
- Graph Bias。
- Pointer Head。

P49 的核心变化是：

**从 Parallel Future Prediction 转向 Sequential Conditional Future Prediction。**

---

# 三、P49-A：原始 MTP 与 Sequential MTP 文献核查

必须实际核查论文、技术报告、GitHub 和模型源码。

## A1. 标准 MTP

论文：

Better & Faster Large Language Models via Multi-token Prediction

ICML 2024。

https://proceedings.mlr.press/v235/gloeckle24a.html

https://arxiv.org/abs/2404.19737

重点核查：

- Parallel MTP。
- 多预测头。
- 共享 Backbone。
- 预测跨度。
- Loss。
- 参数量。
- 训练成本。

## A2. DeepSeek-V3 Sequential MTP

论文：

DeepSeek-V3 Technical Report。

https://arxiv.org/abs/2412.19437

GitHub：

https://github.com/deepseek-ai/DeepSeek-V3

重点核查：

- MTP Module。
- Sequential Prediction。
- Token Embedding 共享。
- LM Head 共享。
- Hidden State 投影。
- MTP Transformer Block。
- 因果 Attention。
- 多个 MTP Module 的连接方式。
- 训练阶段 Teacher Forcing。
- 推理阶段 MTP Module 的使用方式。

不能只根据技术报告中的示意图实现。

必须尽可能检查真实源码。

如果官方仓库无法访问某些训练文件，明确标记未核实，并依据公开论文给出实现。

## A3. 其他 Sequential MTP 研究

检索：

- Sequential Multi-token Prediction。
- Conditional Future Token Prediction。
- Multi-step Autoregressive Prediction。
- Joint Future Token Modeling。
- Molecular Sequential Prediction。
- Structured Sequence Multi-token Prediction。

至少核查 10 篇相关论文或技术报告。

至少核查 5 个真实代码仓库。

对于每项记录：

1. 论文名称。
2. 作者。
3. 年份。
4. 会议或期刊。
5. 论文链接。
6. GitHub。
7. 是否有训练代码。
8. 是否有预训练权重。
9. 原始网络结构。
10. 与 P45 Parallel MTP 的区别。
11. 与 MatterGPT 的兼容性。
12. 能否形成 SLICES 专用改进。

特别强调：

Sequential MTP 本身已经是已有研究机制。

直接将 DeepSeek-V3 的 MTP 结构迁移到 MatterGPT，不应直接称为原创算法。

本阶段首先确认其迁移收益和研究潜力。

输出：

`reports/P49_literature_and_source_audit.md`

---

# 四、P49-B：标准 Parallel MTP 与 Sequential MTP 的数学区别

这是本阶段必须准确实现的部分。

## B1. 原始自回归模型

\[
h_t=f_\theta(s_{\leq t},c)
\]

\[
p_1=
P_\theta(s_{t+1}|s_{\leq t},c)
\]

Next Token Loss：

\[
L_1=-\log p_1(s_{t+1})
\]

## B2. P45 Parallel MTP

标准 Parallel MTP：

\[
p_2^{parallel}
=
P_{\theta_2}(s_{t+2}|h_t)
\]

其中第二预测头直接使用当前隐藏状态。

训练目标：

\[
L_{\mathrm{parallel}}
=
L_1+\lambda L_2^{parallel}
\]

它没有显式将真实 \(s_{t+1}\) 作为第二预测头的条件输入。

## B3. P49 Sequential MTP

Sequential MTP：

\[
h_t=f_\theta(s_{\leq t},c)
\]

首先预测：

\[
P(s_{t+1}|h_t)
\]

然后使用真实下一 Token 的 Embedding：

\[
e_{t+1}=\operatorname{Embedding}(s_{t+1})
\]

构造第二阶段输入：

\[
z_t=
\operatorname{Proj}
\left(
[h_t;e_{t+1}]
\right)
\]

通过 Sequential MTP Module：

\[
u_t=g_\phi(z_t)
\]

预测：

\[
p_2^{seq}
=
P(s_{t+2}|u_t)
\]

对应损失：

\[
L_{\mathrm{seq}}
=
L_1+\lambda L_2^{seq}
\]

重点：

第二预测模块显式利用第一步 Token 的真实值，学习：

\[
P(s_{t+2}|s_{\leq t},s_{t+1},c)
\]

这与 Parallel MTP 的条件形式不同。

## B4. 条件概率解释

Sequential MTP 的核心是让辅助预测模块学习未来 Token 之间的条件依赖。

对于 SLICES：

例如：

- 当前 Prefix 包含一个节点。
- 下一 Token 可能声明边的第一个端点。
- 后续 Token 可能决定第二端点。
- 后续 Token 还可能决定周期平移。

研究这种条件依赖是否能够改善结构事件学习。

但不能简单宣称普通 MTP 无法学习这些依赖。

标准自回归模型仍然可以通过连续生成表达这些关系。

Sequential MTP 的潜在优势在于：

**训练时提前为共享 Backbone 提供更加明确的条件式未来监督。**

这是假设，需要实验验证。

输出：

`reports/P49_sequential_mtp_mathematics.md`

---

# 五、P49-C：Sequential MTP 网络实现

优先参考 DeepSeek-V3 的实际 Sequential MTP 架构。

不要直接创造不兼容的替代实现。

## C1. 原始 MatterGPT

```text
Condition Embedding
       |
       v
Token Embedding
       |
       v
Transformer Backbone
       |
       v
Hidden State h_t
       |
       v
Original LM Head
       |
       v
Next Token Prediction
```

## C2. Sequential MTP

```text
                  Original MatterGPT
                          |
                          v
                    Hidden State h_t
                          |
                 +--------+---------+
                 |                  |
                 v                  v
           Original LM Head    Sequential MTP
                 |                  |
                 v                  |
             Predict t+1            |
                                    |
                  Ground-truth t+1 Embedding
                                    |
                                    v
                         Concatenation + Projection
                                    |
                                    v
                            MTP Transformer Block
                                    |
                                    v
                              Shared LM Head
                                    |
                                    v
                               Predict t+2
```

具体模块数量、维度、Normalization、Residual Connection 和输出头共享方式，必须根据论文及实际源码确定。

## C3. 优先复用的组件

- MatterGPT Tokenizer。
- Token Embedding。
- Transformer Backbone。
- 原始 LM Head。
- 属性条件路径。
- 原始 Causal Attention。

新增模块尽可能只有：

- Sequential MTP Projection。
- 一个轻量 Transformer Block 或与官方实现对应的模块。
- 必要的 Normalization。

不能直接假定原始 MatterGPT 的所有模块都与 DeepSeek-V3 兼容。

必须记录：

- 新增参数量。
- 可训练参数量。
- 是否共享 Embedding。
- 是否共享 LM Head。
- 额外 FLOPs。
- 显存开销。

## C4. K=2 第一版

只研究：

一个 Sequential MTP Module。

不要一开始扩展 K=3、K=4。

如果 K=2 通过，再研究多层 Sequential MTP。

## C5. 推理

本阶段推理统一只使用：

原始 MatterGPT Backbone + Original LM Head。

Sequential MTP Module 在推理时关闭。

原因：

先隔离训练目标对 Backbone 的影响。

不研究投机解码。

不使用辅助模块直接生成多个 Token。

输出：

`reports/P49_architecture_implementation.md`

---

# 六、P49-D：因果性和 Teacher Forcing 审计

这是本阶段最重要的正确性检查。

Sequential MTP 使用真实 \(s_{t+1}\) 的 Embedding 预测 \(s_{t+2}\)。

这属于辅助任务的 Teacher Forcing。

必须确保没有未来信息泄漏到原始主模型。

## D1. 主模型路径

原始 Backbone：

\[
h_t=f_\theta(s_{\leq t},c)
\]

只能使用当前位置之前的 Token。

不得将 \(s_{t+1}\) 输入原始 Backbone 后再生成 \(h_t\)。

## D2. 辅助模块路径

辅助模块可以使用：

- 当前 \(h_t\)。
- 真实 \(s_{t+1}\) 的 Embedding。

它的监督目标是：

\[
s_{t+2}
\]

这是合法的条件预测。

必须确认：

- 真实 \(s_{t+1}\) 只进入辅助分支。
- 不进入原始 Next Token Head。
- 不进入未来的隐藏状态 \(h_t\)。
- 不影响主任务的预测结果。
- 只通过辅助 Loss 更新共享 Backbone。

## D3. Padding 与 EOS

严格处理：

- 真实 EOS。
- EOS 后 Padding。
- 最后一个有效 Token。
- t+1 不存在的位置。
- t+2 不存在的位置。
- 序列截断位置。

不能在 EOS 后重复填充 Token 并将其作为有效辅助监督。

必须使用有效 Target Mask。

## D4. 因果扰动测试

固定前缀：

\[
S_{\leq t}
\]

随机替换未来：

\[
S_{>t}
\]

检查：

- Backbone Hidden State 是否不变。
- 原始 LM Head Logits 是否不变。
- Next Token NLL 是否不变。
- 辅助模块的输入是否仅按设计改变。

同时检查 Teacher Forcing 的输入和 Target 是否错位。

## D5. 梯度检查

分别计算：

\[
g_1=\nabla_\theta L_1
\]

\[
g_2^{seq}=\nabla_\theta L_2^{seq}
\]

检查：

- 主模型梯度。
- MTP 模块梯度。
- Embedding 梯度。
- LM Head 梯度。
- 是否出现梯度重复累加。
- 是否存在梯度泄漏。
- 是否存在 NaN。

输出：

`reports/P49_causal_and_teacher_forcing_audit.md`

---

# 七、P49-E：建立公平实验矩阵

本阶段至少比较以下实验。

| 编号 | 方法 | 作用 |
|---|---|---|
| M0 | Frozen MatterGPT | 原始能力参考 |
| M1 | 同曝光 MLE | 强基线 |
| M2 | Parallel MTP K=2 | P45/P46 标准方法 |
| M3 | Sequential MTP K=2 | 核心候选 |
| M4 | 参数匹配 Parallel MTP | 排除新增模块容量收益 |
| M5 | P48 W3 固定权重 MTP | 最强固定权重参考 |

如果历史 Checkpoint 配置完全一致，允许复用 M1、M2、M5。

但必须核查：

- 初始化。
- 数据划分。
- Seed。
- Token 曝光。
- 优化器。
- 学习率。
- 训练更新。
- Checkpoint 选择规则。

不一致则不能直接复用。

## E1. 参数匹配 Parallel MTP

Sequential MTP 比 Parallel MTP 增加了一个预测模块。

因此需要参数匹配对照。

M4 使用与 M3 近似相同的辅助模块容量。

但第二预测模块不接收真实 \(s_{t+1}\) Embedding。

可采用：

\[
u_t^{parallel}
=
g_\phi([h_t;e_{\mathrm{future}}])
\]

其中 \(e_{\mathrm{future}}\) 是可学习的未来位置 Embedding，而不是实际未来 Token Embedding。

预测：

\[
P(s_{t+2}|h_t,e_{\mathrm{future}})
\]

必须确保：

- 参数量接近。
- 模块深度相同。
- 计算成本接近。
- 训练目标相同。

该对照用于判断：

Sequential MTP 的收益究竟来自真实前一 Token 的条件信息，还是来自新增 Transformer 模块的容量。

## E2. 核心比较

第一主要比较：

M3 Sequential MTP vs M2 Parallel MTP。

第二主要比较：

M3 Sequential MTP vs M4 参数匹配 Parallel MTP。

第三主要比较：

M3 Sequential MTP vs M1 MLE。

第四主要比较：

M3 Sequential MTP vs M5 P48 最强固定权重 MTP。

不能只与冻结模型比较。

输出：

`reports/P49_experiment_design.md`

---

# 八、P49-F：训练预算和模型初始化

本阶段只执行 Seed 42 Pilot。

## F1. 初始化

所有新增训练臂从同一个 MatterGPT 基础 Checkpoint 开始。

新增 Sequential MTP 模块独立初始化。

M2、M3、M4 使用相同 Backbone 起点。

不能从已经训练好的 Parallel MTP 直接初始化 Sequential MTP，再声称结构机制产生了收益。

## F2. 训练数据

使用 P26 已审计的数据划分。

优先使用 P46 已经验证的形成能条件生成训练口径。

三个训练方法必须使用相同的：

- Crystal Group。
- 训练序列。
- 属性条件。
- 数据顺序。
- Optimizer。
- Learning Rate。
- Batch Size。
- Gradient Accumulation。
- Precision。

不得重新划分数据来获得更好的结果。

## F3. 训练预算

参考 P46 实际训练配置。

预先冻结：

- 原始 Token 曝光量。
- Next Token 监督量。
- Future Token 监督量。
- Optimizer Updates。
- 训练 GPU Hours。

Sequential MTP 额外增加了一个 Transformer Module。

必须同时报告：

1. Equal Original Token Exposure。
2. Equal Optimizer Updates。
3. Approximate Equal GPU Hours。

主要比较优先保证相同原始 Token 曝光量。

等 GPU 时间结果作为重要效率对照。

不能只匹配更新次数而忽略 Sequential MTP 的额外计算量。

## F4. 训练进度

建议检查点：

- 0%。
- 25%。
- 50%。
- 75%。
- 100%。

统一评价：

- Next Token NLL。
- Future Token NLL。
- Long Sequence NLL。
- EOS NLL。
- Endpoint NLL。
- Periodic Label NLL。

不同辅助目标的总 Loss 不能直接横向比较。

输出：

`reports/P49_training_results.md`

---

# 九、P49-G：SLICES 专用机制分析

本阶段不提前新增复杂算法，但必须利用 SLICES 的结构特征分析 Sequential MTP 的收益来源。

重点检查以下位置：

1. 节点声明。
2. 第一端点 U。
3. 第二端点 V。
4. 周期平移标签。
5. EOS。
6. 长距离节点引用。
7. 完整边事件。

### G1. 分位置预测能力

分别报告：

- Next Token Accuracy。
- Future Token Accuracy。
- Top-1。
- Top-5。
- NLL。

比较：

Parallel MTP 与 Sequential MTP。

### G2. 节点引用距离

根据当前前缀，统计节点声明位置与后续端点引用位置之间的 Token 距离。

分组：

- 短距离。
- 中距离。
- 长距离。

具体分桶依据 P43/P46 实际分布预先确定。

研究：

Sequential MTP 是否特别改善需要引用较早节点的预测位置。

### G3. 完整边预测

将完整边记录视为一个分析单元。

统计：

- U 命中率。
- V 命中率。
- 周期标签命中率。
- 完整边 Exact Match。

如果 Sequential MTP 只改善普通 Token 预测，却没有改善结构事件相关位置，需要如实报告。

### G4. 重要边界

这些分层分析只能解释机制。

不能仅凭某一类 Token 的准确率提高就认定完整晶体生成收益成立。

输出：

`reports/P49_structural_prediction_analysis.md`

---

# 十、P49-H：生成评价

这是本阶段最重要的验收。

### H1. 请求规模

单 Seed Pilot：

每个主要训练方法、每种解码方式至少 500 条请求。

工程冒烟32条，不计入正式请求。

如果训练资源确实受限，允许在读取正式结果前统一降到300条。

不再使用96条或128条作为最终结论。

### H2. 对照模型

重点生成：

- M1 MLE。
- M2 Parallel MTP。
- M3 Sequential MTP。
- M4 参数匹配 Parallel MTP。
- M5 P48 W3，如果历史配置兼容。

M0 Frozen MatterGPT 作为独立参考。

### H3. 配对请求

所有方法使用：

- 相同目标形成能。
- 相同晶系。
- 相同 Sampling Seed。
- 相同 Sampling 参数。
- 相同 C0/C2 规则。
- 相同重构后端。
- 相同 StructureMatcher。

每个请求使用唯一 Request ID。

失败样本全部保留。

### H4. 主要生成指标

分别报告 C0 和 C2：

1. SLICES Syntax Validity。
2. Parser Success。
3. CIF Reconstruction Success。
4. Reasonable Structure Rate。
5. Reasonable Unique Structures。
6. Training-set-excluded Unique Structures。
7. EOS Error Rate。
8. Node Coverage Failure。
9. Long Sequence Closure Success。
10. Geometric Diversity。
11. Formation Energy Proxy MAE。
12. Target Hit Rate。
13. Reasonable Unique Structures / Minute。

所有 C0 使用 P28 修复后的首 EOS 读取。

所有 C2 使用 P30 冻结版本。

### H5. 新颖性

必须报告：

\[
R_{\mathrm{novel}}
=
\frac{N_{\mathrm{reasonable,unique,outside\ train}}}
{N_{\mathrm{all\ requests}}}
\]

同时报告：

- 训练集完全匹配。
- 几何近邻。
- 训练集外合理唯一结构。
- 结构簇数量。

不能仅通过不同字符串判断新颖性。

### H6. 形成能评价

使用冻结 P0 代理模型。

明确标记代理预测。

不能称为 DFT 验证。

报告代理适用范围、有效样本数和选择偏差。

输出：

`reports/P49_generation_results.md`

---

# 十一、P49-I：成本与效率评价

Sequential MTP 增加了一个辅助 Transformer Module。

必须报告：

- 参数量。
- 训练 FLOPs。
- 训练 GPU Hours。
- 峰值显存。
- 有效监督 Token/s。
- Next Token NLL。
- Future Token NLL。

推理阶段关闭辅助模块。

因此理论上不会增加正常自回归推理的模型计算路径，但仍需实测。

端到端吞吐必须固定：

- CPU Worker 数量。
- CPU 核数。
- 重构缓存。
- CIF 重构版本。
- StructureMatcher 配置。

分别报告：

1. GPU Token/s。
2. CPU 重构结构/秒。
3. 完整流水线合理唯一结构/分钟。

不能把 CPU 重构速度变化当作模型生成收益。

输出：

`reports/P49_compute_efficiency.md`

---

# 十二、P49-J：新颖性与论文贡献审计

必须明确：

Sequential MTP 本身已经有先行工作。

直接移植 DeepSeek-V3 的顺序式 MTP，不足以称为首次提出的新算法。

因此，本阶段的研究贡献分三个层次：

### Level A：Sequential MTP 在 SLICES 上的迁移

证明其相对 Parallel MTP 的性能差异。

属于领域适配与实证研究。

### Level B：Sequential MTP 对 SLICES 结构依赖的特殊收益

如果它能稳定改善：

- 远距离端点引用。
- 第二端点预测。
- 周期标签预测。
- 完整边恢复。

且这些收益能够转化为 C0/C2 生成质量提升，就具备更强的领域算法贡献。

### Level C：新的 SLICES 结构依赖预测机制

只有在 Level B 得到支持后，才研究下一步：

- 结构事件条件的顺序预测。
- 多阶段边事件预测。
- 结构依赖感知的辅助预测模块。

不能在本轮同时引入这些机制。

必须先证明 Sequential MTP 的基本价值。

输出：

`reports/P49_novelty_audit.md`

---

# 十三、P49-K：GO / STOP 判定

## GO：进入三个 Seed 正式实验

要求：

1. Sequential MTP 正确实现。
2. 因果性和 Teacher Forcing 审计通过。
3. 相对 Parallel MTP 有明确正向信号。
4. 相对参数匹配 Parallel MTP 有独立增益。
5. C0/C2 至少一个主要目标有实际改善。
6. 另一解码模式没有不可接受的退化。
7. 几何多样性通过护栏。
8. 训练集外结构没有明显减少。
9. 形成能代理评价没有严重退化。
10. 训练成本合理。

## CONDITIONAL GO

如果：

- Sequential MTP 在结构相关 Token 上有明确改善。
- 但生成样本量或统计区间不足。
- 没有严重护栏退化。

允许一次有限复核。

## STOP

如果：

- Sequential MTP 不优于 Parallel MTP。
- 参数匹配对照获得相同收益。
- 只改善辅助预测 Loss。
- 没有改善结构相关 Token。
- C0/C2 生成质量均没有正向信号。
- 训练成本抵消收益。
- 出现未来信息泄漏。

如果 STOP，结束当前 Sequential MTP 配置，不再无限增加 MTP Module 数量。

---

# 十四、P49-L：正式三 Seed 预案

仅在单 Seed Pilot 通过后执行。

正式 Seed：

43、44、45。

保留 Seed 42 作为开发结果。

正式比较：

- MLE。
- Parallel MTP K=2。
- 参数匹配 Parallel MTP。
- Sequential MTP K=2。

如果 P49 证明低权重 Parallel MTP 是强基线，正式实验必须加入该基线。

每个 Seed、每个实验臂、每种解码方式：

500条请求。

使用新的独立请求清单。

三个 Seed 分别训练。

不允许直接复制 Seed 42 权重作为三个独立 Seed。

必须报告：

- 单 Seed 结果。
- 跨 Seed 结果。
- 保守95% CI。
- 等计算成本比较。
- 生成质量。
- 结构多样性。
- 新颖性。
- 代理属性评价。

---

# 十五、资源与执行纪律

服务器：

compute-1。

优先使用空闲 GPU。

开始前：

```bash
nvidia-smi
lscpu
free -h
df -h
```

不得终止其他任务。

新目录：

`experiments/P49_sequential_mtp/`

执行顺序：

1. P45—P48 历史结果审计。
2. DeepSeek-V3 Sequential MTP 源码核查。
3. MatterGPT 架构兼容性。
4. CPU 数学正确性和因果测试。
5. 参数量与 FLOPs 估算。
6. GPU 短时 Benchmark。
7. 单 Seed 训练。
8. 统一验证。
9. C0/C2 生成。
10. 结构重构。
11. 多样性和新颖性分析。
12. 端到端成本。
13. GO/STOP 裁决。

预算必须根据实际 Benchmark 冻结。

不能虚构 GPU Hours。

不能因结果不理想无限扩大训练。

---

# 十六、交付物

建立：

`experiments/P49_sequential_mtp/`

生成：

1. `reports/P49_literature_and_source_audit.md`
2. `reports/P49_sequential_mtp_mathematics.md`
3. `reports/P49_architecture_implementation.md`
4. `reports/P49_causal_and_teacher_forcing_audit.md`
5. `reports/P49_experiment_design.md`
6. `reports/P49_compute_budget.md`
7. `reports/P49_training_results.md`
8. `reports/P49_structural_prediction_analysis.md`
9. `reports/P49_generation_results.md`
10. `reports/P49_diversity_novelty_analysis.md`
11. `reports/P49_compute_efficiency.md`
12. `reports/P49_novelty_audit.md`
13. `reports/P49_decision.md`
14. `reports/P49_experiment_summary.csv`

保存：

- 原始初始化 Checkpoint SHA256。
- Sequential MTP 新增参数。
- Model Config。
- Tokenizer。
- Vocabulary。
- 训练数据清单。
- 训练配置。
- 训练日志。
- 验证曲线。
- 因果性测试。
- 生成 Token ID。
- C0/C2 Sampling Config。
- CIF。
- StructureMatcher 结果。
- 几何指纹。
- 逐请求评价。
- 统计脚本。
- SHA256 清单。

---

# 十七、最终必须回答的问题

1. Sequential MTP 与 P45 Parallel MTP 的真实架构区别是什么？
2. DeepSeek-V3 的哪些模块能够复用？
3. MatterGPT 的哪些权重能够继承？
4. Sequential MTP 是否真正利用前一个未来 Token？
5. 是否存在 Teacher Forcing 造成的未来信息泄漏？
6. Sequential MTP 是否改善第二端点预测？
7. 是否改善周期标签预测？
8. 是否改善长距离节点引用？
9. 是否优于参数匹配 Parallel MTP？
10. 是否优于 P48 最强固定权重 MTP？
11. 是否改善 C0 合理唯一结构产出？
12. 是否改善 C2 合理唯一结构产出？
13. 是否保持几何多样性？
14. 是否增加训练集外合理唯一结构？
15. 是否改善形成能代理评价？
16. 是否提高端到端合理唯一结构/分钟？
17. 增加的训练成本是否值得？
18. 是否具备独立于标准 Sequential MTP 的 SLICES 专用算法改进空间？
19. 是否值得进入三个 Seed 正式实验？
20. 是否有资格成为计算机专业硕士毕业论文第二个核心算法候选？

---

# 十八、严格执行纪律

1. P14—P48 历史文件只读。
2. 不覆盖历史 Checkpoint。
3. 不修改 C0。
4. 不修改 C2。
5. 不修改 Tokenizer。
6. 不训练 K=3。
7. 不训练 EA1。
8. 不训练 CA-MTP。
9. 不训练 GP-MTP。
10. 不训练 S-MTP。
11. 不引入 Mamba。
12. 不引入 VAE。
13. 不引入 D3。
14. 不新增 Graph Bias。
15. 不新增 Pointer Head。
16. 不使用未经认证的旧 Alex 数据。
17. 不使用未来 Token 构造原始 Backbone 当前隐藏状态。
18. 不将 Teacher Forcing 错误解释为信息泄漏。
19. 不将辅助 NLL 改善等同于生成收益。
20. 不将已有 Sequential MTP 直接宣称为原创。
21. 不只与冻结模型比较。
22. 必须设置参数匹配 Parallel MTP。
23. 必须报告训练成本。
24. 所有生成失败保留在分母。
25. 所有 C0 使用 P28 修复后的首 EOS 读取。
26. 所有代理评价明确标记。
27. 不通过调整采样参数制造收益。
28. 不根据中间生成结果修改预注册门槛。
29. 如果 Sequential MTP 没有优于强 Parallel MTP，停止当前路线。

**本阶段最高优先级：验证未来 Token 之间的条件依赖建模是否比独立未来 Token 预测更适合 SLICES，并将结构相关 Token 的改善最终落实到真实晶体生成质量。**

现在开始执行 P49 单 Seed Pilot，而不是只输出研究计划。