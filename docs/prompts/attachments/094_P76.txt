# P76：结构—属性双向学习 Transformer
# Bidirectional Structure-Property MatterGPT

## 一、研究目标

项目目录：

`@PROJECT_ROOT@`

毕业论文：

《基于深度学习的材料逆向生成》

本人为计算机专业硕士研究生，因此算法创新必须主要围绕：

- Transformer。
- 深度学习。
- 多任务学习。
- 多模态信息融合。
- 条件生成。
- 表征学习。
- 训练目标与网络结构。

不要求达到顶级会议的创新程度。

允许复现已有成熟算法，并针对 SLICES、MatterGPT 和晶体逆向生成进行有实际收益的改进。

但必须具有独立算法机制、可复现收益、公平基线及消融实验。

### 当前论文研究定位

第一核心算法候选：

**C2：动态端点引用与闭合预算约束解码。**

P72 已确认：

| 指标 | C0 | C2 |
|---|---:|---:|
| 请求数量 | 1500 | 1500 |
| 合理结构 | 500 | 1247 |
| 合理唯一结构 | 492 | 1237 |
| 合理唯一产出率 | 32.80% | 82.47% |
| 固定492个合理唯一结构的E2覆盖 | 492 | 492 |

C2 的主要贡献是提高固定请求预算下的合理唯一晶体产出，而非提高单个合理结构的拓扑覆盖能力。

P73—P75 已经完成：

- C2 剩余失败机制归因。
- 多分量重构接口。
- EOS 终止合同修补。
- GFN-FF 数值守卫。
- 几何可辨识性分析。

上述工作统一归入 C2 的端到端工程完善。

停止纯周期图几何重构方向。

不再继续围绕 C2 进行没有明确机制依据的多样性算法探索。

第二核心算法候选：

**BSP-MatterGPT：结构—属性双向学习 Transformer。**

本轮核心研究问题：

**通过同时训练结构生成与结构属性预测任务，能否使 MatterGPT 学习更有效的结构—属性关系，从而提高材料逆向生成的目标属性控制能力？**

---

# 二、参考论文与开源项目

首先阅读以下论文与官方代码。

## 2.1 SPMM

论文：

Bidirectional Generation of Structure and Properties Through a Single Molecular Foundation Model

Nature Communications, 2024.

论文地址：

https://www.nature.com/articles/s41467-024-46440-3

官方代码：

https://github.com/jinhojsk515/SPMM

重点研究：

- Structure Encoder。
- Property Encoder。
- Cross-modal Fusion。
- Next Word Prediction。
- Next Property Prediction。
- Structure-Property Matching。
- Property Masking。
- 双向生成。
- 多任务损失。

重点理解：

SPMM 如何通过同时学习分子结构和属性，提高条件生成能力。

## 2.2 BiSP-GP

论文：

Generative Pretraining for Drug Molecule Design with Bidirectional Structure-Property Optimization

Communications Chemistry, 2026.

论文地址：

https://www.nature.com/articles/s42004-026-02093-5

官方代码：

https://github.com/xmubiocode/BiSP-GP

重点研究：

- 连续属性离散化。
- Property Tokenization。
- 结构与属性共享序列空间。
- Property-to-Structure。
- Structure-to-Property。
- Bidirectional Generative Pretraining。
- Cross-modal Decoder。

## 2.3 ALIGNN

官方代码：

https://github.com/usnistgov/alignn

预训练权重：

https://figshare.com/projects/ALIGNN_models/126478

用于建立独立于 MatterGPT 和 P0 的属性预测参考。

重点检查：

- Formation Energy per Atom。
- Band Gap。
- 训练数据库。
- 数据版本。
- 计算协议。
- 预训练权重来源。
- 推理输入要求。

注意：

ALIGNN 只是候选独立代理评价器。

不能直接将 ALIGNN 预测称为真实 DFT 结果。

## 2.4 复现要求

实际阅读论文和源码。

记录：

- Git Commit。
- 许可证。
- 环境依赖。
- 模型结构。
- 损失函数。
- 训练流程。
- 数据需求。
- 权重可用性。
- 与 MatterGPT 的区别。

如果官方权重或数据无法下载：

标记 BLOCKED。

不能使用自己随机初始化的模型冒充官方预训练模型。

优先复现算法核心机制，不需要重新完成数千万分子的全量预训练。

第一版 BSP-MatterGPT 是基于上述机制的轻量晶体适配，不得宣称已经完整复现 SPMM 或 BiSP-GP。

---

# 三、P76-0：历史实验与数据审计

首先读取：

- P20：多视图对比学习。
- P21：属性条件编码。
- P26—P27：结构数据与预训练。
- P42：同组成结构属性分析。
- P45—P52：K2 Parallel MTP。
- P63：EML。
- P64：WiSE-FT。
- P65：属性评价可靠性。
- P68：Conditional Transformer VAE。
- P72：固定预算拓扑覆盖。
- P75：重构工程完善。

必须查明：

1. MatterGPT 当前属性条件的实际输入方式。
2. 属性是否通过连续向量、Embedding 或特殊 Token 注入。
3. 原始模型是否已经包含结构到属性预测任务。
4. P20 是否出现属性或组成捷径。
5. P21 是否验证过连续属性编码。
6. K2 的训练目标、Checkpoint 和训练预算。
7. P65 属性代理评价存在什么问题。
8. 当前有多少具有真实属性标签的晶体。
9. 当前有多少只有结构、没有属性标签的数据。
10. 是否具备独立的同组成、不同结构及属性样本。

特别注意：

不能把以前失败的属性编码、对比学习或结构匹配方法重新命名后当作新算法。

必须明确本轮双向学习与 P20、P21、P68 的机制差异。

输出：

`reports/P76_historical_mechanism_audit.md`

---

# 四、P76-A：建立独立属性评价体系

这是本轮第一道准入门。

如果属性评价不可信，就不能证明属性条件生成算法有效。

## A1. 数据集审计

复用现有：

- MatterGPT 原始训练数据。
- SLICES 数据。
- CIF 数据。
- P26 结构数据。
- P65 属性评价数据。
- 已有独立外部材料数据库。
- 已有 DFT 标签和计算结果。

分别统计：

| 数据类型 | 数量 | 形成能标签 | 带隙标签 | 数据来源 |
|---|---:|---:|---:|---|
| 训练集 | | | | |
| 验证集 | | | | |
| 测试集 | | | | |
| 外部独立评价集 | | | | |
| 无标签结构数据 | | | | |
| 同组成不同结构组 | | | | |

检查：

- CIF 重复。
- StructureMatcher 等价结构。
- SLICES 等价视图。
- 周期图等价。
- 训练集与测试集泄漏。
- 公开预训练预测器的潜在训练暴露。

不能只按 SLICES 字符串去重。

严格结构划分优先。

额外建立 Composition-held-out 敏感性测试。

MatterGPT 和外部预测器的完整预训练数据如果无法确认，必须明确说明未知暴露风险。

## A2. 属性定义统一

形成能必须检查：

- eV/atom 单位。
- 元素参考态。
- 计算方法。
- 交换关联泛函。
- 能量修正。
- 数据库版本。
- 是否为弛豫后结构。

带隙必须检查：

- DFT Band Gap。
- 实验 Band Gap。
- 计算方法。
- 金属零带隙。
- 非零带隙。

不同计算协议的标签不能直接混合。

如果无法完成跨数据库标定，分别评价，不强行构建统一标签。

本轮优先验证形成能。

带隙作为独立次要任务，不让带隙评价问题阻塞形成能方向。

## A3. 建立属性评价基线

至少比较：

- P0：原始属性代理模型。
- C1：Composition-only Baseline。
- C2-Eval：官方 ALIGNN 预训练预测器。
- C3-Eval：已有其他可信结构属性预测器，如果实际可用。

评价器必须冻结。

不使用 P76 生成模型自身的属性预测头评价生成质量。

不使用生成结果调优评价器。

避免模型通过学习评价器缺陷获得虚假的属性命中收益。

## A4. 评价器性能

分别统计：

- MAE。
- RMSE。
- R²。
- Spearman。
- Pearson。
- 预测偏差。
- 目标窗口命中准确率。
- 目标窗口误判率。
- 不同组成下的误差。
- 外部测试集误差。
- 评价覆盖率。

所有预测器使用相同的独立评价结构。

标签缺失和预测失败必须单独统计。

## A5. 同组成属性排序测试

这是最重要的机制测试之一。

对相同约分化学式、不同三维结构的样本组，比较：

\[
\Delta y=y(S_1)-y(S_2)
\]

与：

\[
\Delta \hat y=\hat y(S_1)-\hat y(S_2)
\]

统计：

- 同组成 Pairwise Ranking Accuracy。
- Kendall Tau。
- Spearman。
- 属性差值 MAE。
- 不同真实属性差值区间的排序正确率。

必须排除：

- 同一个结构的重复表示。
- 不同计算协议导致的虚假属性差值。
- 标签差异小于合理数值误差的样本对。

Composition-only Baseline 无法区分相同组成下的不同构型。

如果结构评价器不能可靠超过这一基线，就不能证明它具有同组成结构辨别能力。

## A6. 属性评价准入门

在正式查看生成实验前冻结评价门槛。

建议分为两个等级。

### A-GO：允许开展属性生成 Pilot

满足：

1. 至少一个独立结构评价器可以正常运行。
2. 在兼容计算协议的独立标签集上，优于 Composition-only Baseline。
3. MAE 和目标窗口误判率能够支持预定属性窗口。
4. 评价器不参与生成模型训练。
5. 目标属性条件位于训练数据支持范围内。

如果同组成数据仍然不足：

允许标记为 CONDITIONAL GO，开展整体属性代理控制 Pilot。

但禁止宣称已证明同组成结构属性控制能力。

### A-STOP：不允许开展正式属性生成训练

如果：

- 独立预测器不可用。
- 标签计算口径不兼容。
- 属性预测误差过大。
- 结构预测器无法超过简单组成基线。
- 目标窗口命中评价不可靠。

则暂停正式训练，保存证据并提出最小数据补充方案。

不得为了放行训练而放宽属性窗口。

### 真实属性验证边界

即使 A-GO，也只表示评价器适合开展代理指标 Pilot。

两个代理模型一致，不等于真实形成能正确。

真正的逆向生成收益仍需在后续通过独立计算或实验标签验证。

本轮优先复用现有真实标签，不启动大规模 DFT。

输出：

- `reports/P76_data_and_label_audit.md`
- `reports/P76_independent_evaluator.md`
- `reports/P76_same_composition_property_test.md`
- `reports/P76_A_admission_decision.md`

---

# 五、P76-B：BSP-MatterGPT 第一版模型

只有 P76-A 达到 GO 或 CONDITIONAL GO，才启动正式单 Seed Pilot。

## B1. 原始 MatterGPT

原始任务：

\[
p_\theta(S\mid c)
=
\prod_{t=1}^{T}
p_\theta(s_t\mid s_{<t},c)
\]

其中：

- \(S\)：SLICES 序列。
- \(c\)：目标属性条件。
- \(s_t\)：第 t 个结构 Token。

原始训练损失：

\[
L_{\mathrm{gen}}
=
-\sum_{t=1}^{T}
\log p_\theta(s_t\mid s_{<t},c)
\]

如果原始代码使用其他归一化方式，以实际实现为准。

## B2. 双向结构属性学习

增加反向任务：

\[
S\rightarrow \hat c
\]

同一个共享 Transformer Backbone，同时执行：

任务一：

\[
c\rightarrow S
\]

任务二：

\[
S\rightarrow c
\]

生成方向保持原始 MatterGPT 接口。

反向方向使用完整 SLICES 序列进行属性预测。

第一版采用最小修改：

- 保留原始 Transformer Backbone。
- 保留原始 Tokenizer。
- 保留原始生成 Head。
- 新增轻量 Property Prediction Head。
- 共享主体参数。
- 通过任务类型标记或明确的输入模式区分两种任务。

不要直接重建一个大型多模态 Transformer。

首先证明双向任务本身是否有效。

## B3. 属性预测 Head

建议：

\[
h_S=\mathrm{Pool}(f_\theta(S))
\]

\[
\hat c=g_\phi(h_S)
\]

其中：

- \(f_\theta\)：共享 Transformer。
- \(h_S\)：完整结构表示。
- \(g_\phi\)：轻量 MLP 属性预测 Head。

优先采用完整序列最后一个合法位置的 Hidden State。

也可以采用 Masked Mean Pooling，但必须在开发阶段冻结一种主要方案。

禁止使用 Padding 位置作为结构表示。

特别检查：

因果 Transformer 的中间 Token 不具备未来结构信息。

因此不能直接假设任意位置均能够表示完整晶体。

## B4. 防止属性标签泄漏

反向属性预测任务中：

绝对禁止输入待预测的真实属性。

必须确认：

- 目标属性 Token 被移除或替换为固定无信息占位符。
- 真实属性 Embedding 不进入 Backbone。
- 属性 Head 不读取生成方向已包含属性条件的 Hidden State。
- Batch 中其他样本的条件不会通过 Mask 泄漏。
- 归一化统计只使用训练集。
- 不使用测试属性进行训练或参数选择。

执行泄漏单元测试：

保持 SLICES 不变，修改被预测标签或原始属性条件。

如果反向预测结果随隐藏标签变化：

说明存在泄漏，停止训练并修复。

## B5. 属性预测损失

形成能和带隙分别归一化：

\[
\tilde y_j
=
\frac{y_j-\mu_j}{\sigma_j}
\]

其中均值与标准差只从训练集计算。

第一版优先采用 Huber Loss：

\[
L_{\mathrm{prop}}
=
\frac{\sum_j m_j\operatorname{Huber}
(\hat y_j,y_j)}
{\sum_j m_j}
\]

其中：

\(m_j\) 表示该属性标签是否存在。

缺失属性不参与损失。

零带隙是真实标签，不能当作缺失数据。

实际实现需处理整个 Batch 无有效属性标签的情况。

## B6. 总训练损失

第一版 BSP：

\[
L_{\mathrm{BSP}}
=
L_{\mathrm{gen}}
+
\lambda_p L_{\mathrm{prop}}
\]

优先开发阶段测试：

\[
\lambda_p\in\{0.1,0.3,1.0\}
\]

只允许有限开发实验。

根据验证集损失尺度、梯度范数和生成能力选择一个权重。

正式测试集不得用于选权重。

必须记录：

- Generation Loss。
- Property Loss。
- 两个任务的梯度范数。
- 梯度余弦相似度。
- 总梯度。
- Backbone 参数变化。
- Property Head 参数变化。

如果两个任务出现明显梯度冲突：

记录现象，不立即引入 PCGrad、GradNorm 或其他新算法。

首先确认基础双向学习是否有效。

---

# 六、P76-C：SPMM 风格结构—属性匹配

这是第二级候选机制。

只有基础 BSP 完成工程验证，并且存在可用的可靠负样本，才允许进入。

## C1. 结构属性匹配任务

输入：

- 晶体 SLICES。
- 候选属性条件。

输出：

\[
q_\psi(S,c)
\]

表示结构与属性条件的匹配程度。

训练损失：

\[
L_{\mathrm{match}}
=
\operatorname{BCE}(q_\psi(S,c),z)
\]

其中：

- 正匹配：真实结构和兼容属性。
- 负匹配：结构和明确不兼容的属性。

总损失：

\[
L
=
L_{\mathrm{gen}}
+
\lambda_p L_{\mathrm{prop}}
+
\lambda_m L_{\mathrm{match}}
\]

## C2. 负样本设计

不能直接把随机交换属性的所有结构当作负样本。

因为不同结构可能具有相同或接近的形成能。

必须设置：

1. 可靠属性差值门槛。
2. 标签噪声容差。
3. 相同计算协议。
4. 同组成难负样本。
5. 属性分布匹配。

优先选择：

相同组成、不同结构，并且真实属性存在明确差异的样本。

如果可靠同组成负样本不足：

停止 C2-Eval Matching Track。

不能为了补足数据大量使用组成差异极大的简单负样本。

## C3. 组成捷径检查

建立：

- Composition-only Matching。
- Structure-aware Matching。

如果仅凭组成就可以获得接近完整模型的匹配准确率：

说明匹配任务可能主要学习组成捷径。

此时不将匹配损失作为正式第二算法候选。

## C4. 与 P20 区分

必须说明：

- P20 的正负样本构造。
- P20 失败原因。
- 本轮新增了什么信息。
- 是否存在新的难负样本机制。
- 是否具有独立验证能力。

如果没有实质机制区别：

不重复训练匹配损失。

本轮 A4 可以根据上述条件直接 STOP。

---

# 七、P76-D：正式单 Seed 对照实验

## D1. 实验臂

| 实验臂 | 方法 | 是否训练 |
|---|---|---|
| A0 | Frozen MatterGPT + C2 | 否 |
| A0-T | Frozen MatterGPT + C2 + Temperature 1.08 | 否 |
| A1 | Standard Conditional MLE | 是 |
| A2 | K2 Parallel MTP | 是 |
| A3 | BSP：MLE + Property Prediction | 是 |
| A4 | BSP + Structure-Property Matching | 条件放行 |

其中：

A3 是本轮主要候选。

A4 是 SPMM 风格扩展，不强制启动。

A2 是重要训练基线，不能仅与弱 MLE 比较。

## D2. 训练公平性

所有训练臂：

- 相同初始 MatterGPT Checkpoint。
- 相同训练数据划分。
- 相同生成任务样本。
- 相同 Tokenizer。
- 相同最大序列长度。
- 相同优化器配置。
- 相同学习率计划。
- 相同生成任务 Batch 预算。
- 相同训练 Seed。
- 相同验证协议。

新增辅助任务产生的额外 Forward 和 Backward 必须计入训练成本。

分别进行：

1. Equal Generation Exposure。
2. Equal GPU Compute。

如果两种预算不能完全同时满足，分别报告，不隐瞒额外训练成本。

冻结主要训练预算后，不允许因为 A3 表现较差而单独增加训练步数。

## D3. 建议训练预算

首先完成：

- Forward Smoke Test。
- Backward Smoke Test。
- 小 Batch Overfit。
- 属性泄漏单元测试。
- Checkpoint 保存恢复。
- C0/C2 推理兼容性。

开发阶段：

100—300 Updates。

正式单 Seed：

每个训练臂 2000 Updates，优先沿用 P45/P46 的实际训练配置。

保存：

- Step 0。
- Step 250。
- Step 500。
- Step 1000。
- Step 1500。
- Step 2000。

如果实际 Benchmark 表明超出资源预算，在正式启动前统一降低各训练臂预算。

不能从正式测试结果中选取最优 Checkpoint。

主 Checkpoint 选择规则由验证集提前确定。

## D4. 属性标签随机化对照

如果 A3 出现明确正向结果，再运行一个有限的机制对照：

A3-Shuffled。

使用与 A3 相同的：

- 网络结构。
- 参数量。
- 辅助任务计算。
- 训练预算。

但在训练集内随机打乱结构与属性的对应关系，保持属性边际分布。

如果 A3 与 A3-Shuffled 收益接近：

说明收益可能来自额外训练、正则化或计算预算，而非真实结构属性双向学习。

---

# 八、P76-E：材料逆向生成正式评价

## E1. 统一解码

所有主要实验臂使用原始冻结 C2。

保持：

- Temperature。
- Top-k。
- Top-p。
- 最大长度。
- 随机请求组。
- Parser。
- CIF 重构协议。
- 合理性标准。
- StructureMatcher。

本轮不同时修改 C2。

P75 的 EOS 补丁和重构接口完善另行保留。

不能只给新模型使用修补后的解码器。

A0-T 作为独立强推理参考。

## E2. 生成任务

优先复用 P15/P30/P64 已经使用的形成能目标条件。

包括：

- 多个训练分布支持范围内的目标形成能。
- 不同形成能区间。
- 相同目标属性的重复生成。
- 不同目标属性的配对生成。

建议每臂：

500 条正式生成请求。

其中至少覆盖多个形成能目标。

具体条件和每个目标的请求数量在正式评测前冻结。

带隙和联合属性任务只有在各自评价器通过准入门后才增加。

## E3. 主要指标

主要指标不是单独的属性预测 MAE。

而是：

**相对参考库新颖、合理、唯一且命中目标属性窗口的结构产出率。**

定义：

\[
Y_{\mathrm{joint}}
=
\frac{
N_{\mathrm{reasonable,unique,novel,hit}}
}{
N_{\mathrm{requests}}
}
\]

所有请求进入分母。

必须报告：

- 合理率。
- 合理唯一率。
- 严格参考库外合理唯一率。
- 扩展参考库外合理唯一率。
- 属性评价覆盖率。
- 条件属性命中率。
- 全请求联合产出率。
- 平均目标属性绝对误差。
- 目标条件响应能力。
- 几何多样性。
- GPU 推理时间。
- CPU 重构时间。

如果命中由独立代理计算，指标名称必须明确带有 Proxy。

不能称为真实属性命中率。

## E4. 新颖性

复用 P65 已审计参考库。

分别报告：

- 已知训练暴露参考库。
- 1,903 个旧参考结构。
- 23,583 个扩展已审计参考结构。

不得将扩展参考库全部称为 MatterGPT 的训练数据。

所有新颖性结论限制在指定参考库范围内。

## E5. 独立评价器交叉验证

分别使用：

- P0。
- ALIGNN。
- 其他已通过 P76-A 的评价器。

各自独立计算结果。

主要评价器必须在生成正式结果出现之前冻结。

不得事后选择对 A3 最有利的评价器。

如果不同评价器产生相反结论：

标记属性收益 INCONCLUSIVE。

---

# 九、P76-F：属性条件控制机制分析

这是论文中非常重要的计算机算法实验。

## F1. 目标条件响应

对多个目标属性：

\[
c_1,c_2,\ldots,c_m
\]

分别生成结构，使用冻结独立评价器预测属性。

研究：

\[
c_{\mathrm{target}}
\rightarrow
\hat c_{\mathrm{generated}}
\]

统计：

- 条件响应斜率。
- Spearman。
- Pearson。
- 目标属性 MAE。
- 不同目标下的生成属性分布。
- 条件区分能力。

模型能够预测属性，不代表生成过程已经学会控制属性。

必须直接评价条件到结构的生成任务。

## F2. 属性条件交换

使用独立标签测试集中的真实结构。

比较：

- 正确属性条件。
- 随机交换属性条件。
- 相同组成、不同属性的条件。
- 无信息属性条件。

计算条件生成 NLL。

定义：

\[
\Delta_{\mathrm{condition}}
=
L_{\mathrm{wrong}}
-
L_{\mathrm{correct}}
\]

如果正确条件与错误条件几乎没有区别：

说明模型可能忽略属性输入。

如果 A3 相比 A1 更能区分正确条件和错误条件：

提供双向学习改善属性条件利用的机制证据。

但不能把 Teacher-forced NLL 改善直接当作生成成功率提升。

## F3. 同组成控制

若原始 SLICES 支持合法完整节点声明前缀，复用 P71 的 Composition-Anchored Continuation 协议。

固定：

- 化学组成。
- 节点数量。
- 节点声明前缀。

改变：

- 目标形成能。

比较：

- 生成周期图。
- 独立属性评价结果。
- 目标条件响应。

不得输入目标 CIF 的边、坐标或完整结构。

如果同组成标签或独立评价能力不足：

只做探索性诊断。

不能声称已实现同组成多晶型的精确属性控制。

## F4. 表征分析

对 A1、A2、A3 的结构 Hidden State，进行冻结 Linear Probe。

比较：

- 形成能预测。
- 带隙预测。
- 同组成属性排序。
- 组成预测。
- 节点数量预测。

必须确认 A3 的表征是否学到了超出组成信息的结构属性关系。

Linear Probe 使用独立训练与测试划分。

不能在整个数据集拟合后再报告测试性能。

## F5. 梯度机制

记录：

\[
g_{\mathrm{gen}}=\nabla_\theta L_{\mathrm{gen}}
\]

\[
g_{\mathrm{prop}}=\nabla_\theta L_{\mathrm{prop}}
\]

计算：

\[
\cos(g_{\mathrm{gen}},g_{\mathrm{prop}})
\]

分析：

- 梯度是否冲突。
- 辅助任务是否提供独立信号。
- 哪些 Transformer Layer 受到影响。
- 属性任务是否导致原始结构生成能力下降。

这些结果用于决定后续是否研究多任务梯度优化。

本轮不预先引入 PCGrad。

---

# 十、P76-G：统计与 GO / STOP 标准

本轮属于单 Seed Pilot。

不能据此宣称训练结果跨 Seed 稳定。

主要比较：

A3 vs A1。

同时必须比较：

A3 vs A2。

A3 vs A0。

A3 vs A0-T。

使用配对 Request Group Bootstrap。

建议 2000 次。

去重与联合产出指标必须在重抽样过程中保持原始集合语义。

报告请求级区间，不将其解释为训练 Seed 区间。

## G1. GO

建议在正式测试前冻结以下实用收益门槛：

1. A3 相比 A1 的代理联合产出率至少提高 3 个百分点。
2. 配对请求组 95% 区间下界大于0。
3. 相比 K2 和强冻结基线具有竞争力。
4. 独立评价器没有明显相反结论。
5. 属性条件响应出现改善。
6. 不能仅靠组成变化解释全部属性收益。
7. 合理唯一产出率下降不超过预先锁定的2个百分点。
8. 严格参考库外合理唯一率无明显退化。
9. 等 GPU 计算预算下仍具有实际收益。

满足上述条件：

允许进入 P77 三 Seed 独立复验。

仍然不能直接宣称真实形成能得到改善。

## G2. CONDITIONAL GO

如果：

- A3 相比 A1 有改善。
- 但不能超过 K2。
- 或统计区间跨零。
- 或同组成评价能力不足。
- 或多个独立代理的结论尚不一致。

则只允许针对最关键的不确定性进行一次有限复核。

不启动大规模超参数搜索。

## G3. STOP

如果：

- 属性预测 MAE 改善，但生成属性命中没有改善。
- A3 的收益完全可以由组成基线解释。
- A3 与 A3-Shuffled 表现接近。
- 属性收益伴随显著新颖性下降。
- 等计算预算下优势消失。
- 辅助任务导致生成能力明显退化。
- 独立评价器无法支持属性控制结论。

停止当前 BSP 实现。

不能因为方法名称看起来有创新就继续投入 GPU。

STOP 仅针对本轮具体实现，不自动否定全部双向生成算法。

## G4. 真实属性验证

如果 P76 得到 GO：

P77 必须设计独立生成候选的真实属性验证。

可优先考虑已有可用的 DFT 计算环境和统一形成能计算协议。

在评测前冻结候选抽样方式。

不得只选择代理预测结果最好的结构做真实计算。

本轮不直接启动 P77。

---

# 十一、P76-H：服务器和资源配置

服务器：

`compute-1`

指定物理 GPU：

**GPU 0、1、2、3。**

共享模式。

允许与其他任务共同使用。

不得独占 GPU。

不得终止其他用户进程。

不得修改其他任务配置。

## H1. 启动检查

```bash
hostname
nvidia-smi
nvidia-smi -L
nvidia-smi pmon -c 1
lscpu
free -h
df -h
```

核实：

- GPU 物理编号。
- CUDA_VISIBLE_DEVICES 映射。
- 当前显存占用。
- 其他 GPU 进程。
- CPU 负载。
- 磁盘空间。
- 共享文件系统。
- 历史 Checkpoint 可用性。

## H2. 资源预算

本轮建议 GPU 总预算上限：

**4 GPU·h。**

包括：

- 独立属性预测器推理。
- 模型开发测试。
- 单 Seed 训练。
- 正式生成评测。

不包含之前已经完成的历史实验。

先执行 Benchmark。

优先保证：

1. P76-A 独立属性评价。
2. A1 MLE。
3. A2 K2。
4. A3 BSP。
5. A0/A0-T 强冻结基线评价。
6. A3-Shuffled。
7. A4 Matching。

如果预算不足：

优先取消 A4 和非必要扩展任务。

如果 A3 有收益但缺少必要机制对照，只能给出条件性结论。

不得超过预算无限追加实验。

## H3. 并行执行

CPU：

- 历史数据审计。
- CIF 去重。
- 属性标签审计。
- 同组成分组。
- 源码阅读。
- 结构重构。
- 统计分析。

GPU：

- 预训练属性预测器推理。
- A1/A2/A3 训练。
- 正式生成。

多个实验臂可以根据实际显存空闲情况并行。

所有进程支持断点续传。

不等待空闲卡而无期限阻塞整个研究。

---

# 十二、P76-I：交付文件

新建：

`experiments/P76_bidirectional_structure_property_mattergpt/`

P14—P75 历史文件全部只读。

目录：

```text
P76_bidirectional_structure_property_mattergpt/
├── README.md
├── related_work/
├── manifests/
├── data_audit/
├── evaluators/
├── src/
├── configs/
├── checkpoints/
├── training/
├── generation/
├── reconstruction/
├── mechanism/
├── statistics/
├── figures/
├── reports/
├── logs/
└── SHA256SUMS
```

必须生成：

1. `reports/P76_historical_mechanism_audit.md`
2. `reports/P76_related_work_and_adaptation.md`
3. `reports/P76_data_and_label_audit.md`
4. `reports/P76_independent_evaluator.md`
5. `reports/P76_same_composition_property_test.md`
6. `reports/P76_A_admission_decision.md`
7. `reports/P76_model_and_training_protocol.md`
8. `reports/P76_leakage_and_regression_tests.md`
9. `reports/P76_training_results.md`
10. `reports/P76_inverse_generation_results.md`
11. `reports/P76_condition_response_and_representation.md`
12. `reports/P76_final_decision.md`
13. `reports/P76_experiment_summary.csv`

同时保存：

- 参考论文与源码版本。
- 数据划分 Manifest。
- 训练配置。
- 网络结构源码。
- 属性预测器权重来源。
- 训练 Checkpoint。
- 原始训练日志。
- 各项损失。
- 梯度诊断。
- 全部生成请求。
- 原始 SLICES。
- CIF。
- 属性预测结果。
- 新颖性匹配结果。
- Bootstrap。
- GPU/CPU 资源账本。
- 输入输出 SHA256。

不需要为每一个小指标单独生成冗余报告。

所有重要结果必须能够通过冻结代码和输入重新生成。

---

# 十三、最终结果表

## 表一：独立属性评价器

| 方法 | 本地测试MAE | 外部测试MAE | 同组成排序 | 目标窗口准确率 | 是否放行 |
|---|---:|---:|---:|---:|---|
| Composition-only | | | | | |
| P0 | | | | | |
| ALIGNN | | | | | |
| 其他独立模型 | | | | | |

## 表二：训练结果

| 方法 | Generation Loss | Property MAE | 验证NLL | GPU·h |
|---|---:|---:|---:|---:|
| A1 MLE | | | | |
| A2 K2 | | | | |
| A3 BSP | | | | |
| A4 BSP-Matching | | | | |

## 表三：逆向生成核心结果

| 方法 | 合理唯一率 | 严格库外唯一率 | Proxy命中率 | Proxy联合产出率 | 几何多样性 |
|---|---:|---:|---:|---:|---:|
| Frozen+C2 | | | | | |
| Frozen+C2+T1.08 | | | | | |
| MLE | | | | | |
| K2 | | | | | |
| BSP | | | | | |
| BSP-Matching | | | | | |

## 表四：机制诊断

| 方法 | 条件响应斜率 | 正确/错误条件NLL差 | 同组成排序 | 梯度冲突比例 |
|---|---:|---:|---:|---:|
| MLE | | | | |
| K2 | | | | |
| BSP | | | | |
| BSP-Shuffled | | | | |

## 表五：等计算预算结果

| 方法 | 实际训练GPU·h | 合理唯一率 | Proxy联合产出率 | 相对强基线收益 |
|---|---:|---:|---:|---:|
| MLE | | | | |
| K2 | | | | |
| BSP | | | | |

---

# 十四、最终必须回答的问题

1. SPMM 和 BiSP-GP 的哪些机制能够迁移到 MatterGPT？
2. 本轮双向学习与过去 P20/P21 的方法有什么本质区别？
3. 当前独立属性评价器是否可信？
4. 结构预测器是否超过 Composition-only Baseline？
5. 是否能够区分同组成不同结构的属性？
6. BSP 是否真正改善了 Transformer 的结构表征？
7. 属性预测任务是否帮助结构生成任务？
8. 两个任务是否存在梯度冲突？
9. BSP 是否提高了属性条件利用能力？
10. BSP 是否提高目标形成能控制能力？
11. 是否提高新颖合理唯一属性命中的联合产出？
12. 收益是否超过标准 MLE？
13. 收益是否超过 K2 Parallel MTP？
14. 是否优于 Frozen MatterGPT + C2 + Temperature 1.08？
15. 等计算预算下收益是否仍然成立？
16. 收益是否来自真实结构属性配对，而非额外训练？
17. 是否存在组成捷径？
18. Structure-Property Matching 是否有必要？
19. 是否影响原有结构生成能力和新颖性？
20. 是否值得进入 P77 三 Seed 复验？
21. 是否具备第二核心算法的研究潜力？
22. 后续需要哪些独立真实属性验证？

---

# 十五、严格执行纪律

1. P14—P75 全部历史文件只读。
2. 不修改正式 C2。
3. 不修改历史合理性标准。
4. 不修改 StructureMatcher 阈值。
5. 不修改正式测试集。
6. 不使用测试属性选择 Checkpoint。
7. 不使用真实目标属性作为反向预测输入。
8. 不使用训练模型自身的 Property Head 作为独立评价器。
9. 不将代理预测称为真实 DFT。
10. 不将不同计算协议的属性直接混合。
11. 不将缺失属性当作零值。
12. 不将真实零带隙当作缺失。
13. 不将组成变化自动认定为结构属性控制能力。
14. 不将属性预测改善直接等同于逆向生成改善。
15. 不将代理命中改善直接等同于真实属性命中改善。
16. 不将额外计算预算带来的收益称为算法收益。
17. 不只与弱 MLE 比较。
18. 不重复已 STOP 的 P20/P21 机制。
19. 不擅自开展大规模预训练。
20. 不启动大规模 DFT。
21. 不擅自启动 P77。
22. 不独占 GPU。
23. 不终止其他任务。
24. 不为了获得 GO 修改门槛。
25. 所有阴性结果、失败和超时完整保留。

---

# 十六、开始执行

现在开始执行 P76。

使用：

`compute-1`

物理 GPU：

0、1、2、3。

共享模式。

首先完成 SPMM、BiSP-GP 官方源码阅读和 MatterGPT 历史机制审计。

随后恢复现有材料属性标签，部署独立 ALIGNN 评价器，并与 P0 和 Composition-only Baseline 进行公平比较。

如果属性评价通过准入门，立即启动 A1、A2、A3 单 Seed 小规模训练。

优先验证最简单的：

\[
L_{\mathrm{generation}}
+
\lambda L_{\mathrm{property}}
\]

不要一开始就堆叠 Cross-Attention、对比学习、复杂匹配网络或多个辅助损失。

如果基础双向结构属性学习具有实际收益，再开展 Matching、连续属性序列化和多任务梯度优化。

不要只输出研究计划。

必须实际执行源码审计、数据审计、独立评价器验证，以及准入范围内的正式训练和生成评测。

最终明确给出 GO、CONDITIONAL GO 或 STOP。

本轮目标不是增加一个属性预测 Head，而是验证：

**共享 Transformer 的结构—属性双向学习，能否真正提高材料逆向生成的属性条件利用能力，并在相同计算预算下提高新颖、合理、唯一且符合目标属性的晶体产出。**

如果成立，将其作为第二核心算法候选，进入独立多 Seed 复验与真实属性验证。