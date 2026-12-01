# P89 + P92：FixedCoverage 独立复验与结构化 Transformer 架构创新探索

# 一、总体研究目标

项目目录：

`@PROJECT_ROOT@`

硕士论文：

《基于深度学习的材料逆向生成》

当前研究目标：

形成两个具有实际收益、计算机算法深度和可复现性的核心创新点。

第一创新点候选：

**C2：Dynamic Endpoint Reference and Closure-Budget Constrained Decoding。**

第二创新点：

尚未确定。

当前最强训练基线：

- D20000 MLE。
- Standard K2 Parallel MTP。
- FixedCoverage（P88 单 Seed 正向结果，等待独立复验）。

当前最强推理方案：

- Frozen MatterGPT + C2。
- Frozen MatterGPT + C2 + Temperature 1.08。

本轮开展两条独立研究路线：

### 路线 A：P89 FixedCoverage 三 Seed 独立复验

验证 P88 固定结构角色监督覆盖是否真正具有跨训练 Seed 的生成收益。

### 路线 B：P92 结构化 Transformer 架构创新

不再主要研究 MTP、MoE、通用 Attention 和普通 Residual。

转向 SLICES 自身的序列结构，研究：

1. Hierarchical Transformer：分层结构事件建模。
2. Pointer/Reference Attention：显式节点引用注意力。
3. Factorized Event Prediction：结构事件分解预测。
4. Prefix-State Conditioned Transformer：前缀结构状态条件化。

本轮需要实际完成 P89 训练复验，以及 P92 文献、源码、架构原型和小规模 Pilot。

最终目标：

找到一种针对 SLICES 序列特性设计的 Transformer 架构，使其在 MatterGPT 上产生真实、可复现的自由生成收益。

---

# 二、历史研究成果与实验边界

首先恢复 P14—P91 的核心研究成果。

重点读取：

- P18：Graph Bias。
- P45—P55：MTP 及其改进。
- P57：GA-SRM 和结构记忆。
- P63：EML。
- P68：Conditional Transformer VAE。
- P70—P75：周期图、重构与结构事件分析。
- P82/P83：大规模数据与 K2。
- P85：ResFormer、Canon、DenseFormer、Gated Attention。
- P86：Transformer 大规模搜索。
- P87：AdaMTP、SATFormer、MegaEMA。
- P88：FixedCoverage、Structure-Aware MTP。
- P90：Attention、MoE、Normalization、Position 等组件。
- P91：DenseExperts、SwitchMoE、QK-Norm、Talking-Heads。

重点确认：

哪些模块真正完成了训练，哪些只是工程测试，哪些已经 STOP。

不能把工程测试当成完整模型训练。

不能将已停止的方法简单换名重新测试。

## 2.1 P88 结果

| 方法 | ALIGNN 联合产出 | P0 联合产出 | 库外合理唯一率 |
|---|---:|---:|---:|
| MLE | 52.00% | 31.00% | 83.33% |
| K2 | 57.33% | 34.00% | 88.00% |
| AdaMTP | 55.33% | 33.67% | 88.00% |
| Random-Matched | 51.67% | 32.67% | 84.67% |
| Type-Matched Random | 52.00% | 28.33% | 87.00% |
| FixedCoverage | 59.67% | 34.00% | 87.00% |
| Structure-Aware | 55.00% | 34.00% | 87.67% |

FixedCoverage 相对：

- Type-Matched Random：+7.67 pp。
- K2：+2.33 pp。
- MLE：+7.67 pp。

P88 只有 Seed 8801。

因此 FixedCoverage 还不是已确认的第二创新点。

## 2.2 P91 结果

| 方法 | ALIGNN 联合产出 |
|---|---:|
| MLE | 46.67% |
| K2 | 56.67% |
| DenseExperts | 46.00% |
| DenseWide | 48.00% |
| SwitchMass | 47.33% |
| SharedResidual | 45.33% |
| CausalSoft | 43.00% |
| QKNormLate | 44.67% |
| TalkPostLate | 49.00% |

P91 没有候选达到独立复验门槛。

因此本轮不重新训练相同的 MoE 和 Attention 配置。

---

# 三、路线 A：P89 FixedCoverage 三 Seed 独立复验

## A1. 研究目标

验证 P88 FixedCoverage 是否具有独立、稳定、可复现的训练收益。

核心问题：

1. 固定结构角色覆盖是否优于随机监督？
2. 是否优于标准 K2？
3. 是否能稳定提高合理唯一晶体产出？
4. 是否能够提高属性代理联合产出？
5. 是否需要牺牲库外新颖性？
6. 是否具有与 C2 互补的效果？

本轮不能通过修改监督配额来追求更好的结果。

必须直接复用 P88 已封存的 FixedCoverage 实现和配额。

## A2. 实验组

| 实验臂 | 方法 |
|---|---|
| A0 | D20000 MLE |
| A1 | Standard K2 |
| A2 | Original AdaMTP |
| A3 | Type-Matched Random |
| A4 | FixedCoverage |

共5个训练方法，每个3个独立 Seed。

总计15次训练。

A0-T Frozen Temperature 1.08 作为推理参考，不需要训练。

## A3. 新训练 Seed

使用：

- 8901。
- 8902。
- 8903。

开始前核实三个 Seed 未被 P14—P88 使用。

如果有重复，必须选择新的未使用 Seed，并记录原因。

所有实验臂使用：

- 相同预训练权重。
- 相同 D20000 数据。
- 相同数据划分。
- 相同 Tokenizer。
- 相同训练顺序。
- 相同 Batch Size。
- 相同优化器。
- 相同学习率。
- 相同训练预算。

不同实验臂采用各自冻结的训练目标。

## A4. FixedCoverage 实现

直接复用：

`experiments/P88_adamtp_structure_aware_mechanism/`

重点读取：

- FixedCoverage 源码。
- 逐 Batch Mask。
- 固定角色配额。
- Loss 归一化。
- 训练配置。
- Step1500 Checkpoint。
- Token Role Manifest。
- P88 预算匹配报告。

不得重新设计配额。

不得提高周期标签权重。

不得修改结构角色评分。

不得将 Structure-Aware 的前缀评分混入 FixedCoverage。

P89 的 FixedCoverage 必须与 P88 是同一算法配置。

如果发现历史实现错误：

单独记录，不能静默修复后仍称为相同算法。

## A5. 训练与选步

最大2000 Updates。

保存：

- Step0。
- Step250。
- Step500。
- Step1000。
- Step1500。
- Step2000。

使用统一独立开发集选步。

允许 Step0 被选中。

不允许根据正式测试结果选择 Checkpoint。

冻结每个训练 Seed 的最终模型 SHA256。

## A6. 正式生成请求

每个 Seed、每个训练臂：

500条全新 C2 正式请求。

正式请求：

\[
5\times3\times500=7500
\]

同一 Seed 下所有方法使用完全相同的 Request Manifest。

所有失败、超时和未决结构保留在分母。

冻结模型参考可以在对应请求组上进行推理，但不得将历史测试结果混入 P89 正式统计。

## A7. 核心指标

主指标：

\[
Y_{\mathrm{joint}}
=
\frac{
N_{\mathrm{reasonable,unique,novel,proxyhit}}
}{
N_{\mathrm{requests}}
}
\]

其中要求：

- 结构合理。
- 结构唯一。
- 共同参考库外。
- 命中 ALIGNN 形成能代理窗口。

主属性目标：

\[
E_f=-1.00\pm0.35\ \mathrm{eV/atom}
\]

辅助指标：

- 合理结构率。
- 合理唯一率。
- 共同库外合理唯一率。
- ALIGNN 联合产出。
- P0 联合产出。
- 代理 MAE。
- 训练集匹配率。
- 重复率。
- E2/E3 覆盖。
- 几何多样性。
- Validation NLL。
- 训练 Token 数量。
- 训练时间。
- 推理延迟。

ALIGNN 和 P0 均为代理评价器，不得称为真实 DFT 验证。

## A8. 预注册比较

主要机制比较：

FixedCoverage − Type-Matched Random。

主要应用比较：

FixedCoverage − K2。

辅助比较：

- FixedCoverage − MLE。
- FixedCoverage − AdaMTP。

重点要求：

1. 三个 Seed 分别报告。
2. 三个 Seed 的方向一致性。
3. Seed 级均值和标准差。
4. Seed 级95%区间。
5. 请求组配对 Bootstrap。
6. 不将请求级区间冒充 Seed 级区间。

建议确认性 GO：

- FixedCoverage 相对 Type-Matched Random 平均提高至少3 pp。
- 三个 Seed 均为正向。
- Seed 级统计支持收益。
- P0 没有明确反向结果。
- 库外合理唯一率通过非劣护栏。
- 相对 K2 不存在明显性能退化。

如果平均收益存在，但 Seed 级区间过宽：

CONDITIONAL GO。

不能直接确立第二创新点。

---

# 四、路线 B：P92 结构化 Transformer 架构创新搜索

## B1. 研究动机

MatterGPT 将 SLICES 作为一维 Token 序列进行自回归生成。

但 SLICES 实际上具有明确的结构层次：

1. 元素与节点声明。
2. 周期边事件。
3. U/V 端点引用。
4. 周期标签。
5. 全局晶体结构。

普通 Transformer 需要从一维序列中自行学习这些结构关系。

这引出四个值得研究的问题：

1. 是否需要分层建模局部结构事件与全局晶体信息？
2. 是否需要显式建模节点声明和后续端点引用之间的依赖？
3. 是否需要将结构事件预测分解为不同的条件子任务？
4. 是否需要将当前已解析的结构状态融入 Transformer 表示？

本轮主要研究：

**让 Transformer 从普通文本序列建模转向结构化晶体序列建模。**

注意：

这里不是重新引入 Graph Bias 或外部记忆。

必须与 P18、P57、P73—P75 的历史机制明确区分。

## B2. 候选一：Hierarchical Event Transformer

暂定名称：

**HET：Hierarchical Event Transformer for SLICES。**

研究目标：

将 Token、局部结构事件和全局结构信息分层建模。

参考研究方向：

- Hierarchical Transformers。
- Segment-Level Transformer。
- Document-Level Hierarchical Attention。
- Event-Based Sequence Modeling。
- Hierarchical Autoregressive Models。

首先检索至少8篇相关论文。

核实其：

- 原始网络结构。
- 事件或 Segment 表示方法。
- 因果性。
- 训练目标。
- 官方代码。
- 预训练权重迁移方式。

### HET 架构设想

<box>
  Token Level：

  使用原始 MatterGPT Transformer 进行 Token 级自回归建模。

  Event Level：

  对已经完成的结构事件进行表示聚合。

  Global Level：

  使用第二级因果 Transformer 建模已经完成的结构事件之间的依赖。
</box>

结构示意：

SLICES Token：

`Token → Token → Token → Token`

局部事件：

`Node Event / Edge Event / Periodic Event`

全局事件序列：

`Event 1 → Event 2 → Event 3`

网络流程：

1. Token Transformer 生成局部 Hidden States。
2. 根据已经完成的事件边界构建事件表示。
3. Event Transformer 对历史已完成事件进行因果建模。
4. 当前 Token Decoder 读取已经完成事件的表示。
5. 继续自回归生成。

核心公式可先考虑：

\[
e_j=\operatorname{Pool}(h_{a_j:b_j})
\]

\[
z_j=\operatorname{EventTransformer}(e_{\leq j})
\]

\[
h_t'=
\operatorname{TokenDecoder}
(h_{\leq t},z_{<j})
\]

其中：

- \(e_j\) 为结构事件表示。
- \(z_j\) 为事件级 Hidden State。
- \(a_j,b_j\) 为事件在序列中的位置。
- 当前事件未完成时，不允许使用未来 Token 构造完整事件表示。

### HET 的因果要求

这是最重要的约束。

推理时只能访问：

- 已生成 Token。
- 已完成结构事件。
- 当前部分生成事件。
- 当前 Parser 状态。

禁止：

- 使用未来边事件。
- 使用未来周期标签。
- 使用完整 CIF。
- 使用完整未来图。
- 使用真实目标晶体的全局统计作为当前输入。

必须实现严格的 Prefix-Only Event Encoder。

### HET 与历史方法的区别

必须与以下方法比较：

- P18 Graph Bias。
- P57 GA-SRM。
- P85 Canon。
- P86 Depth-Attention。
- P90 CoPE/FIRE。

HET 的研究重点是分层自回归信息组织，不是简单增加一个 Graph Bias。

如果其本质与历史 P57 的外部记忆机制高度重叠，则标记 DUPLICATE，不进入正式训练。

## B3. 候选二：Pointer/Reference Attention

暂定名称：

**PRA：Pointer Reference Attention for SLICES Generation。**

这是我认为最有针对性的架构方向之一。

SLICES 中存在一个特殊现象：

前面声明节点，后续边事件需要引用之前声明的节点。

普通 Transformer 通过隐式 Attention 学习这种关系。

Pointer Attention 则可以显式读取此前声明节点的 Hidden States。

### 核心机制

在当前位置 \(t\)：

\[
q_t=W_qh_t
\]

对于此前已经声明的节点位置 \(j\)：

\[
k_j=W_kh_j
\]

计算引用分数：

\[
s_{t,j}=
\frac{q_t^\top k_j}{\sqrt d}
\]

得到 Pointer Distribution：

\[
p_{\mathrm{ptr}}(j)
=
\operatorname{Softmax}(s_{t,j})
\]

再将其映射为合法节点 Token 的概率分布。

可以研究：

\[
p(x_t)
=
\lambda_t p_{\mathrm{vocab}}(x_t)
+
(1-\lambda_t)p_{\mathrm{ptr}}(x_t)
\]

其中：

- \(p_{\mathrm{vocab}}\)：原始 MatterGPT 输出分布。
- \(p_{\mathrm{ptr}}\)：历史节点声明位置的 Pointer Distribution。
- \(\lambda_t\)：可学习融合门。

实际设计必须考虑：

同一个节点可能在序列中有多个相关表示位置。

必须建立明确的：

- Node ID。
- Declaration Position。
- Endpoint Token。
- Pointer Index。
- Tokenizer 映射。

不能将 Token ID 和节点 ID 混为一谈。

### PRA 的研究问题

1. Pointer 是否改善长距离端点引用？
2. Pointer 是否降低无效节点引用？
3. Pointer 是否改善 C0 自由生成？
4. Pointer 在 C2 下是否仍有独立收益？
5. Pointer 是否减少对 C2 动态合法集合的依赖？
6. Pointer 是否提高结构生成的可解释性？

### PRA 与历史方法的区别

必须对照：

- P18 Graph Bias。
- P57 GA-SRM。
- C2 动态端点引用。
- 普通 Transformer Attention。

不能只是将历史节点 Hidden States 拼接到模型输入。

必须体现可学习的历史节点选择和 Pointer Distribution。

C2 仍然保留，Pointer 不允许越过 C2 的合法节点集合。

如果 Pointer 只在 C2 已经完全限制候选后起到重复筛选作用，则需要证明其仍然具有独立生成收益。

## B4. 候选三：Factorized Event Prediction Transformer

暂定名称：

**FEPT：Factorized Event Prediction Transformer。**

研究目标：

将复杂结构 Token 的预测分解为多个具有条件依赖的预测子任务。

普通 MatterGPT：

\[
p(x_t\mid x_{<t},c)
\]

Factorized Prediction 可以针对不同结构位置采用：

\[
p(e_t)
=
p(r_t\mid x_{<t})
p(v_t\mid r_t,x_{<t})
\]

其中：

- \(r_t\)：结构角色。
- \(v_t\)：角色对应的实际 Token 或节点值。

对于端点 Token，可以研究：

\[
p(\text{endpoint})
=
p(\text{node index}\mid x_{<t})
\]

对于周期标签：

\[
p(\text{periodic label}\mid
\text{endpoint},x_{<t})
\]

注意：

这些公式是候选概率分解，不代表必须一次性预测完整边事件。

必须保持原始自回归生成顺序。

不能将未来 U/V 端点作为当前模型输入。

### FEPT 的研究问题

1. 结构角色预测是否能够改善具体 Token 预测？
2. 节点索引和周期标签是否适合不同输出 Head？
3. 因子化 Head 是否改善长距离引用？
4. 是否减少无效候选？
5. 是否能够提高 C0 和 C2 的联合产出？

### FEPT 与 C2 的区别

C2 是推理阶段的合法 Token 约束。

FEPT 是模型内部的条件概率建模。

必须验证：

在相同 C2 合法集合和解码预算下，FEPT 是否仍然具有额外收益。

如果它只是将 C2 已经完成的合法集合选择再次实现为一个 Head，则不构成独立创新。

## B5. 候选四：Prefix-State Conditioned Transformer

暂定名称：

**PSCT：Prefix-State Conditioned Transformer。**

研究目标：

将当前前缀已经确定的结构状态编码为 Transformer 的条件信息。

例如：

- 已声明节点数。
- 已完成边数。
- 当前端点引用阶段。
- 已覆盖周期轴数量。
- 当前结构事件是否完整。

只允许使用当前位置之前可以确定的信息。

可以构建：

\[
s_t=\operatorname{ParserState}(x_{<t})
\]

\[
h_t'=
h_t+
W_s\operatorname{Embed}(s_t)
\]

也可以研究将状态输入到：

- Attention Gate。
- FFN Gate。
- Adapter。
- Conditional Normalization。

但必须注意：

P18 Graph Bias 和 P57 GA-SRM 已经研究过相关机制。

必须证明 PSCT 与历史模块存在本质区别。

不能只是把 Graph Bias 换成一个 Parser State Embedding。

---

# 五、P92-C：文献与源码搜索

至少检索30篇论文。

其中：

| 研究家族 | 论文数量目标 |
|---|---:|
| Hierarchical Transformer | 8 |
| Pointer Network / Copy Mechanism | 6 |
| Structured Output Prediction | 6 |
| Prefix-State / Parser-Conditioned Modeling | 5 |
| 其他相关方法 | 5 |

重点核查：

1. Hierarchical Autoregressive Transformer。
2. Segment-Level Attention。
3. Event-Based Sequence Modeling。
4. Pointer Networks。
5. Pointer-Generator Networks。
6. Copy Mechanisms。
7. Entity Linking Attention。
8. Structured Prediction Networks。
9. Factorized Output Models。
10. Conditional Computation based on Parser State。

每篇论文必须记录：

- 完整标题。
- 作者。
- 年份。
- 发表地点。
- 原始论文。
- 官方代码。
- 数学公式。
- 原始网络结构。
- 原始实验收益。
- 模型规模。
- 训练方式。
- 是否支持预训练迁移。
- 对 MatterGPT 的适配性。
- 与 P14—P91 历史实验的区别。
- 可能存在的失败原因。

必须阅读方法章节和消融实验。

不得仅根据论文摘要选择。

不得编造论文、代码或实验结果。

对没有官方代码的方法，可以研究原始论文并实现，但必须标记 REIMPLEMENTATION，而不是官方复现。

---

# 六、P92-D：统一架构工程合同

所有架构必须优先复用 MatterGPT 原始预训练权重。

但不能强制所有架构函数保持。

### D1. 函数保持

优先使用：

- 零初始化新增残差。
- 单位门控。
- 恒等投影。
- 原始 Transformer 主路径。
- 逐渐引入新增模块。

验证：

\[
f_{\mathrm{new}}(x;\theta_0)
\approx
f_{\mathrm{MatterGPT}}(x)
\]

### D2. 不可函数保持的架构

对于：

- Pointer Head。
- Hierarchical Event Transformer。
- Factorized Output Head。

允许新增参数和辅助路径。

必须保留原始语言模型输出作为主路径。

记录初始 Logits 差异和新模块初始贡献。

### D3. 因果性

所有方法必须通过：

- Prefix-Only 测试。
- 完整415 Token。
- KV Cache。
- 增量解码。
- Padding。
- EOS。
- C0。
- C2。
- 无未来 Token 泄漏。

特别检查：

Pointer Attention 只能访问此前已经声明的节点。

Hierarchical Transformer 只能读取已完成事件和当前部分事件。

Prefix-State 只能使用已生成 Token。

Factorized Prediction 不能直接读取未来结构标签。

### D4. 训练正确性

必须验证：

- Forward。
- Backward。
- 新增参数梯度。
- Checkpoint 保存恢复。
- 原始模型权重加载。
- 混合精度。
- 显存。
- 训练吞吐。

---

# 七、P92-E：第一轮实际 Pilot

本轮先进行四种候选的独立工程实现。

如果历史去重和论文核查通过，选择最多三个方法开展实际 Pilot。

优先顺序：

1. Pointer/Reference Attention。
2. Hierarchical Event Transformer。
3. Factorized Event Prediction。

PSCT 作为备选。

### E1. 训练数据

统一使用 D20000。

不修改：

- 训练划分。
- Tokenizer。
- 属性条件。
- 预训练权重。
- 最大415 Token。

### E2. 训练组

| 方法 | 训练目标 |
|---|---|
| MLE | 原始 MLE |
| K2 | 强训练基线 |
| Pointer Attention | MLE |
| Hierarchical Transformer | MLE |
| Factorized Prediction | MLE |
| Prefix-State Transformer | MLE，若通过准入 |

新增架构不自动使用 K2。

首先确认架构本身是否产生独立收益。

如果 P89 FixedCoverage 通过三 Seed 复验，可以在下一阶段作为独立训练目标组合。

### E3. Seed

第一轮使用一个新 Seed：

9201。

开始前核实未被历史训练使用。

### E4. 训练预算

最多2000 Updates。

保存：

- Step0。
- Step250。
- Step500。
- Step1000。
- Step1500。
- Step2000。

统一开发集选步。

允许 Step0 被选中。

正式测试前冻结 Checkpoint。

### E5. 请求预算

每个方法：

- 200条开发请求。
- 300条全新正式 C2 请求。

同一实验 Seed 使用相同 Request Manifest。

所有失败进入分母。

如果预算不足，必须在正式请求冻结前统一缩小所有方法请求数。

不能根据中途结果选择性调整。

### E6. 正式指标

主要指标：

\[
Y_{\mathrm{joint}}
=
\frac{
N_{\mathrm{reasonable,unique,novel,proxyhit}}
}{
N_{\mathrm{requests}}
}
\]

评价：

- 合理率。
- 合理唯一率。
- 共同库外合理唯一率。
- ALIGNN 联合产出。
- P0 联合产出。
- 代理形成能 MAE。
- 训练集匹配率。
- 重复率。
- E2/E3 覆盖。
- 几何多样性。
- Validation NLL。
- 推理延迟。
- 计算成本。

ALIGNN/P0 为代理评价器。

不将代理结果称为真实 DFT。

---

# 八、P92-F：针对不同架构的专属机制评价

### F1. Hierarchical Transformer

重点统计：

- 每个结构事件的表示质量。
- Event Embedding。
- Token-to-Event 信息传递。
- Event-to-Event Attention。
- 不同层级的梯度。
- 不同事件长度的生成表现。
- 结构事件完成率。
- C0/C2 生成差异。

特别验证：

分层结构建模是否真正提供普通 Transformer 没有的额外信息。

### F2. Pointer/Reference Attention

重点统计：

- Pointer Accuracy。
- Top-1 Reference Accuracy。
- Top-k Reference Recall。
- 远距离节点引用准确率。
- Pointer Distribution Entropy。
- 节点声明与引用位置的注意力。
- C0/C2 差异。
- 无效节点引用率。

对照：

- 普通 MatterGPT。
- 普通 Attention。
- C2。
- Pointer + C2。

### F3. Factorized Prediction

重点统计：

- 结构角色预测准确率。
- Endpoint Prediction Accuracy。
- Periodic Label Accuracy。
- 因子化各 Head 的 NLL。
- 输出分布。
- C2 合法集合内概率。
- 生成事件完整性。

必须证明因子化输出优于普通语言模型 Head，而不是仅仅重复语法规则。

### F4. Prefix-State Conditioned Transformer

重点统计：

- Parser State 表示。
- 状态嵌入范数。
- 不同状态下的输出差异。
- 结构事件预测准确率。
- 长距离引用准确率。
- C0/C2 差异。

必须与 P18 Graph Bias、P57 GA-SRM 做机制对照。

---

# 九、P92-G：组合研究

本轮不直接堆叠四种新架构。

如果单独方法获得收益，后续可以研究：

1. Pointer Attention + Hierarchical Transformer。
2. Pointer Attention + Factorized Prediction。
3. Hierarchical Transformer + Factorized Prediction。
4. Prefix-State + Pointer Attention。
5. FixedCoverage + Pointer Attention。
6. FixedCoverage + Hierarchical Transformer。

其中 FixedCoverage 必须等待 P89 的独立复验结果。

每个组合采用2×2实验：

| 实验 | 模块A | 模块B |
|---|---|---|
| A0 | OFF | OFF |
| A1 | ON | OFF |
| A2 | OFF | ON |
| A3 | ON | ON |

计算交互效应：

\[
I_{AB}=Y_{AB}-Y_A-Y_B+Y_0
\]

报告：

- 单独 A 收益。
- 单独 B 收益。
- 组合收益。
- 交互效应。
- 参数量。
- FLOPs。
- 显存。
- 推理延迟。

不能仅因为组合模型分数最高就认定协同。

---

# 十、P92-H：第一轮筛选规则

本轮是单 Seed Pilot。

不直接认定论文创新点。

建议保留满足以下条件的方法：

1. 相对 MLE 的 ALIGNN 联合产出提高至少3 pp。
2. 请求级配对区间支持正向收益，或存在多项一致正向证据。
3. P0 没有明显反向结果。
4. 共同库外合理唯一率下降不超过2 pp。
5. 结构合理率没有明显退化。
6. 新增参数和计算成本可接受。
7. 与历史架构存在清楚机制区别。

效率型方法单独评价：

如果生成质量不劣于预设2 pp界值，且实际推理或训练成本降低至少20%，可以保留为效率创新候选。

不能将单纯 NLL 改善认定为生成收益。

最多保留两个候选进入下一轮三 Seed 复验。

---

# 十一、P89 与 P92 的组合决策

两条路线分别统计。

不能混合训练配置。

如果 P89 FixedCoverage 通过：

允许在后续将其与 P92 有效架构组合。

如果 P89 不通过：

停止将 FixedCoverage 作为已确认的第二创新点候选，但保留历史结果。

如果 P92 找到有效架构：

优先对该架构开展三 Seed 复验。

如果 P89 和 P92 均出现收益：

再进行跨机制组合实验。

不能因为 P89 有收益，就认为 P92 也已经验证。

不能因为 P92 有收益，就自动将 FixedCoverage 加入模型。

---

# 十二、服务器和资源

服务器：

`compute-2`

优先物理 GPU：

0、6。

共享模式。

允许和其他任务共享。

不得独占 GPU。

不得终止其他进程。

不得修改其他任务配置。

本轮总 GPU 预算上限：

**8 GPU·h。**

建议预算：

| 阶段 | GPU预算 |
|---|---:|
| P89 三 Seed 训练 | 2.5 |
| P89 正式生成 | 1.0 |
| P92 架构原型与测试 | 0.5 |
| P92 第一轮 Pilot | 3.0 |
| 预留 | 1.0 |
| 合计 | 8.0 |

这是预算上限，不是必须消耗的额度。

P92 文献检索、源码分析、结构解析和架构设计优先使用 CPU。

P89 和 P92 使用独立目录、独立日志、独立配置。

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

如果 GPU 资源不足：

优先保证 P89 完整三 Seed 复验。

P92 先完成 CPU 文献与工程准备，随后执行 Pilot。

不得因为预算不足而只训练表现最好的候选。

不自动申请额外 GPU 预算。

---

# 十三、交付目录

P89：

`experiments/P89_fixedcoverage_multiseed_validation/`

P92：

`experiments/P92_structured_transformer_architecture/`

P14—P91 全部历史文件只读。

### P89 报告

1. `reports/P89_protocol.md`
2. `reports/P89_training_results.md`
3. `reports/P89_generation_results.md`
4. `reports/P89_equal_budget_results.md`
5. `reports/P89_mechanism_analysis.md`
6. `reports/P89_final_decision.md`
7. `reports/P89_experiment_summary.csv`

### P92 报告

1. `reports/P92_original_mattergpt_audit.md`
2. `reports/P92_literature_catalog.md`
3. `reports/P92_history_deduplication.md`
4. `reports/P92_hierarchical_transformer.md`
5. `reports/P92_pointer_attention.md`
6. `reports/P92_factorized_prediction.md`
7. `reports/P92_prefix_state_transformer.md`
8. `reports/P92_causality_and_initialization.md`
9. `reports/P92_training_results.md`
10. `reports/P92_generation_results.md`
11. `reports/P92_candidate_ranking.md`
12. `reports/P92_combination_recommendation.md`
13. `reports/P92_final_decision.md`
14. `reports/P92_experiment_summary.csv`

所有产物保存：

- 论文。
- 官方源码。
- Git Commit。
- Checkpoint。
- 配置。
- 训练日志。
- Token Role Manifest。
- Event Manifest。
- SLICES。
- CIF。
- ALIGNN/P0。
- 结构匹配。
- Bootstrap。
- GPU/CPU 资源账本。
- SHA256SUMS。

---

# 十四、最终必须提供的结果

## 表一：P89 三 Seed

| 方法 | Seed8901 | Seed8902 | Seed8903 | Mean±SD | 相对MLE |
|---|---:|---:|---:|---:|---:|
| MLE | | | | | |
| K2 | | | | | |
| AdaMTP | | | | | |
| Type-Matched Random | | | | | |
| FixedCoverage | | | | | |

## 表二：P89 核心对照

| 比较 | ALIGNN差值 | 请求级95%CI | Seed级结果 | P0差值 | 决策 |
|---|---:|---|---|---:|---|
| FixedCoverage−MLE | | | | | |
| FixedCoverage−K2 | | | | | |
| FixedCoverage−AdaMTP | | | | | |
| FixedCoverage−Type-Matched Random | | | | | |

## 表三：P92 架构结果

| 方法 | 选定Step | 合理唯一率 | 库外唯一率 | ALIGNN联合产出 | P0联合产出 |
|---|---:|---:|---:|---:|---:|
| MLE | | | | | |
| K2 | | | | | |
| Hierarchical Transformer | | | | | |
| Pointer Attention | | | | | |
| Factorized Prediction | | | | | |
| Prefix-State Transformer | | | | | |

## 表四：计算成本

| 方法 | 总参数 | 新增参数 | 训练GPU·h | 推理延迟 | 峰值显存 |
|---|---:|---:|---:|---:|---:|
| MLE | | | | | |
| K2 | | | | | |
| HET | | | | | |
| Pointer | | | | | |
| FEPT | | | | | |
| PSCT | | | | | |

## 表五：第二创新点最终候选

| 方法 | 实际收益 | 独立机制 | 与C2互补性 | 计算成本 | 是否值得三Seed复验 |
|---|---|---|---|---|---|
| FixedCoverage | | | | | |
| HET | | | | | |
| Pointer Attention | | | | | |
| FEPT | | | | | |
| PSCT | | | | | |

---

# 十五、最终必须回答的问题

1. FixedCoverage 能否跨三个训练 Seed 复现？
2. FixedCoverage 是否超过 Type-Matched Random？
3. FixedCoverage 是否具有与 K2 竞争的能力？
4. FixedCoverage 是否损害库外合理唯一率？
5. SLICES 是否适合 Hierarchical Transformer？
6. Hierarchical Event Modeling 是否提供独立信息？
7. Pointer Attention 是否改善长距离节点引用？
8. Pointer Attention 是否超过普通 Attention？
9. Pointer 是否与 C2 存在机制互补？
10. Factorized Prediction 是否改善结构事件预测？
11. Factorized Prediction 是否只是重复 C2 的合法性规则？
12. Prefix-State 是否与 P18/P57 历史方法重复？
13. 哪个架构真正改善自由生成？
14. 哪个架构只改善 NLL？
15. 哪个架构能够在相同计算预算下获得收益？
16. 哪些组件可以组合？
17. 哪些组合具有正向交互？
18. 第二创新点最值得选择哪一个？
19. 是否有足够证据开展三 Seed 复验？
20. 是否有足够依据进入硕士论文核心贡献？

---

# 十六、研究纪律

- 不修改 P88 的 FixedCoverage 配额。
- 不修改 P91 的 STOP 裁决。
- 不覆盖 P14—P91 历史结果。
- 不重新训练 P85—P91 已经完成的相同配置。
- 不修改 C2。
- 不修改 Tokenizer。
- 不修改 D20000。
- 不修改形成能目标。
- 不修改共同参考库。
- 不使用伪标签。
- 不使用未来 Token。
- 不使用完整未来图。
- 不使用未来事件摘要。
- 不将 Parser 的未来状态输入模型。
- Pointer 只能引用已经声明的节点。
- Hierarchical Event Encoder 只能读取已经完成的事件和当前部分事件。
- Factorized Prediction 必须保持自回归因果性。
- 不把 Graph Bias 改名为 Pointer Attention。
- 不把外部记忆改名为 Hierarchical Transformer。
- 不把普通多 Head 输出改名为 Factorized Prediction。
- 不将请求级区间当作训练 Seed 级区间。
- 不仅凭 NLL 宣称生成能力提升。
- 不将代理属性预测称为真实 DFT。
- 不把单 Seed Pilot 直接写成已确认创新点。
- 不隐瞒计算开销。
- 不隐瞒工程失败。
- 不超过8 GPU·h。
- 不独占 GPU。
- 不终止其他任务。
- 全部阴性结果保留。

---

# 十七、开始执行

现在正式启动 P89 和 P92。

## 第一阶段：P89 正式复验

1. 恢复 P88 FixedCoverage 原始实现。
2. 冻结训练协议。
3. 使用三个新训练 Seed。
4. 完成15个训练运行。
5. 独立开发选步。
6. 完成7500条全新 C2 正式请求。
7. 完成 ALIGNN/P0。
8. 完成 Seed 级统计。
9. 输出 FixedCoverage 最终裁决。

## 第二阶段：P92 结构化 Transformer 搜索

与 P89 并行开展 CPU 工作：

1. MatterGPT 原始架构审计。
2. 至少30篇相关论文检索。
3. Hierarchical Transformer 文献核查。
4. Pointer/Reference Attention 文献核查。
5. Factorized Prediction 文献核查。
6. Prefix-State Transformer 文献核查。
7. P14—P91 历史机制去重。
8. Token Role 与结构事件 Parser 核查。
9. 设计四种架构原型。
10. 完成因果性与权重迁移测试。

## 第三阶段：P92 实际 Pilot

根据源码和工程检查，选择最多三个方法开展真实训练。

优先：

1. Pointer Attention。
2. Hierarchical Event Transformer。
3. Factorized Prediction。

统一 D20000、MLE 初始化、Seed 9201、独立开发集和全新正式请求。

每个方法最大2000 Updates。

不等待 DFT。

## 第四阶段：结果整合

分别报告 P89 和 P92。

只有通过独立收益筛选的方法，才进入下一阶段三 Seed 复验。

如果 P89 FixedCoverage 通过，可以在后续将其与 P92 的有效架构组合。

如果 P89 不通过，保留 K2 为训练基线。

如果 P92 全部失败，不能为了形成第二创新点而强行组合失败模块。

## 第五阶段：第二创新点决策

最终比较：

- C2。
- K2。
- FixedCoverage。
- Hierarchical Transformer。
- Pointer Attention。
- Factorized Prediction。
- 有效的组件组合。

选择具有实际收益、独立机制、明确创新性和可复现性的方案。

不要预先确定第二创新点必须是 MTP、MoE 或某个具体架构。

**本轮真正的研究目标是：一方面确认固定结构监督是否有效，另一方面探索 SLICES 特有的结构层次、节点引用和事件预测是否需要一种不同于普通文本 Transformer 的网络架构。**

不要只输出研究计划。

必须实际完成预算内的 P89 训练复验和 P92 可执行架构 Pilot。

所有结果以实际训练、自由生成和独立评价为准。