# P104：等价表示感知 Transformer 小规模训练验证

# Equivalence-Aware Transformer Pilot

## 一、研究目标

项目：

`@PROJECT_ROOT@`

硕士论文：

《基于深度学习的材料逆向生成》

当前研究定位：

| 方法 | 定位 |
|---|---|
| C2 | 第一创新点候选：动态约束解码 |
| K2 | 强训练基线：Parallel MTP |
| PRA | SLICES 结构化生成任务适配 |
| REVA | 第二创新点候选：等价表示增强 |
| ECML | 等价类边际似然研究候选 |
| Rollout-Aware | 暂缓 |

### P103 已有结论

P103 最终裁决为 STOP，未有候选直接进入 P104 训练。

但发现了明确的序列化敏感性：

238 个同结构配对，在序列长度和 Token 频次完全一致的情况下，仅改变边事件顺序：

| 指标 | 结果 |
|---|---:|
| 原始序列 NLL | 1.0331 |
| 等价重排 NLL | 3.6917 |
| 配对差值 | +2.6586 nats/token |
| 95% CI | [2.5441, 2.7679] |

历史等价视图：

- 1,734 个训练结构组。
- 6,904 条合格替代序列。
- 11 对同周期图但未通过三维互配的历史视图，继续隔离。
- 精确身份键未发现跨划分泄漏。
- 全库几何近重复尚未完成核查。

### 本轮核心假设

普通 MLE 主要学习给定的一种 SLICES 序列化方式。

但一个周期晶体可能对应多个合法的边事件排列。

如果训练过程中随机使用这些合法等价视图，模型可能学习更稳定的结构级生成规律，而不是过度依赖某一种边排列顺序。

研究假设：

\[
\boxed{
\text{Equivalence-Aware Training}
\rightarrow
\text{Reduced Serialization Sensitivity}
\rightarrow
\text{Improved Structural Generation}
}
\]

这三个环节都必须分别验证。

不能仅凭 NLL 下降就认定自由生成质量提高。

本轮以 REVA 为主要研究方向。

Canonical Serialization 作为可选对照。

ECML 只进行数学与计算可行性分析。

不启动 SACL。

不启动 Rollout-Aware Training。

不重新开展通用 Transformer 架构搜索。

---

# 二、历史数据与代码恢复

首先恢复以下实验。

## 2.1 P103

目录：

`experiments/P103_equivalence_rollout_transformer/`

重点读取：

- `reports/P103_equivalence_definition.md`
- `reports/P103_equivalent_dataset_audit.md`
- `reports/P103_equivalence_sensitivity.md`
- `reports/P103_equivalence_aware_algorithm_design.md`
- `reports/P103_literature_review.md`
- `reports/P103_final_decision.md`

恢复：

- 1,734 个结构组。
- 6,904 条替代序列。
- 238 对等价重排样本。
- 11 对三维互配失败样本。
- 等价关系验证脚本。
- 周期图证书。
- 原始 NLL 统计。
- 数据划分 Manifest。

不得重新生成全部历史等价视图。

优先复用已封存数据。

## 2.2 D20000

恢复：

- D20000 原始监督数据。
- Material ID。
- Structure ID。
- 原始 SLICES。
- 形成能标签。
- 原始训练/验证/测试划分。
- 数据 SHA256。

## 2.3 MatterGPT

恢复：

- 原始预训练 Checkpoint。
- 原始 MLE 配置。
- Tokenizer。
- Parser。
- 训练代码。
- 数据归一化参数。
- 训练 Seed。
- 原始优化器配置。

优先寻找尚未进行 D20000 全量微调的共同初始 Checkpoint。

不得直接将已经在完整 D20000 上训练的 Checkpoint 当作三个实验臂的共同初始权重，再声称实现了独立数据划分。

如果只能找到已经训练过的权重：

必须进行训练暴露审计，并明确研究结论的适用范围。

## 2.4 P96

恢复：

`experiments/P96_component_aware_reconstruction/`

使用通过验收的重构后端。

## 2.5 P81—P83

恢复历史 D20000 MLE/K2 结果，用于建立强基线。

历史 K2 只作为参考，不与本轮不同训练合同下的 MLE/REVA 结果混合计算确认性统计。

## 2.6 历史数据保护

P14—P103 全部只读。

禁止：

- 覆盖原始 SLICES。
- 修改历史 CIF。
- 修改训练划分。
- 修改历史 Checkpoint。
- 修改 Tokenizer。
- 修改 C2。
- 修改 K2。
- 修改共同参考库。
- 修改 P96 后端。

新实验全部写入 P104 独立目录。

---

# 三、P104-A：严格等价视图准入

这是本轮第一道门。

不能将所有随机变换都当作合法等价视图。

## A1. 等价关系分级

继续使用 P103 的三层定义。

### Level 1：序列化等价

不同 SLICES 经过 Parser 后得到相同的规范化周期图。

### Level 2：周期图等价

保持：

- 元素标签。
- 节点身份映射。
- 有向边语义。
- 多重边。
- 自环。
- 周期位移。
- 周期轴信息。
- 周期子群。

### Level 3：三维晶体等价

使用 P96 冻结的 StructureMatcher 合同核验：

- 晶胞。
- 原子种类。
- 周期坐标。
- 晶格等价。
- 原子排列。
- 周期结构匹配。

不同等级必须分别记录。

主要训练视图必须至少通过 Level 2。

能够通过 Level 3 的样本单独标记。

不能将周期图等价直接称为三维几何唯一。

## A2. 主要实验变换：边事件顺序置换

P103 已经证明边事件顺序变化会造成明显 NLL 差异。

因此本轮主要研究：

**保持节点声明部分不变，仅对语法允许的边事件顺序进行随机置换。**

要求：

- 节点声明顺序不变。
- Node ID 不变。
- Endpoint Token 不变。
- 周期位移不变。
- 边数量不变。
- 自环不变。
- 多重边不变。
- Token 序列长度不变。
- Token 频次完全一致。

这是最干净的 REVA 主实验。

它可以尽量排除：

- Token 分布变化。
- 序列长度变化。
- 节点编号变化。
- 词表频次变化。

## A3. 扩展变换

在主要实验之外，研究：

- 节点重新编号。
- 节点声明顺序变化。
- 节点和边联合置换。
- 周期代表元变化。

但这些必须独立验证。

不能直接混入主要 REVA 实验。

如果扩展变换不能通过严格周期图认证，禁止使用。

## A4. 11 对异常视图

P103 中未通过三维互配的11对视图继续隔离。

必须核查：

- 是否周期图本身不同。
- 是否存在节点映射错误。
- 是否存在周期位移转换错误。
- 是否只是结构匹配参数问题。
- 是否存在不同三维多晶型。

没有明确结论前，不得加入训练数据。

## A5. 数据准入

建立：

`manifests/P104_equivalence_admission.csv`

每条记录包含：

- Structure ID。
- Material ID。
- Original SLICES。
- Alternative SLICES。
- Original SHA256。
- Alternative SHA256。
- Transformation Type。
- Parser Result。
- Periodic Graph Certificate。
- Level 2 Result。
- Level 3 Result。
- Token Length。
- Token Frequency Hash。
- Node Mapping。
- Edge Mapping。
- 训练划分。
- 最终准入状态。

只有通过冻结准入规则的样本才能进入 REVA。

输出：

`reports/P104_equivalence_admission.md`

---

# 四、P104-B：训练数据泄漏与权重审计

这是第二道门。

## B1. 结构级数据分组

所有等价视图按照以下身份分组：

1. Material ID。
2. Structure ID。
3. 规范化周期图指纹。
4. 可用时的三维结构指纹。

同一个结构的：

- 原始 SLICES。
- 所有替代 SLICES。
- 所有随机边顺序。
- 所有节点置换。
- 所有周期表示。

必须进入同一个数据划分。

## B2. 全库近重复检查

P103 只确认精确身份键没有跨划分泄漏。

本轮必须进一步检查：

- 完全相同周期图。
- 等价周期图。
- 等价三维结构。
- 相同组成的不同结构。
- 同一结构的多个序列化视图。

至少核查训练、验证、测试之间的结构级重叠。

如果无法完成全库三维近重复：

必须明确标记限制。

不能声称已经完全排除几何泄漏。

## B3. 预训练权重暴露

确认初始 Checkpoint 是否见过：

- D20000 训练结构。
- 本轮验证结构。
- 本轮测试结构。
- P103 的238对诊断结构。

如果预训练暴露不明：

记录为 UNKNOWN。

不能将后续结果描述为完全未见结构泛化。

## B4. 训练权重

每个 Structure ID 应有相同的基础采样权重。

REVA 不能因为某个结构拥有更多等价视图而增加其训练权重。

主要方案：

每次结构被采样时，从其合法等价视图集合中均匀随机抽取一条。

每个结构组在每个 Epoch 中获得相同次数的抽样机会。

不能一次性将全部6,904条替代序列简单追加到训练数据中，否则会造成部分结构被过度重复曝光。

输出：

`reports/P104_data_leakage_and_weight_audit.md`

---

# 五、P104-C：重新复核序列化敏感性

这是本轮正式训练之前的基线诊断。

使用 CPU 复核 P103 的238对样本。

如果历史 NLL 足够完整，直接复算。

如果缺少完整概率记录：

不得重新运行模型 Forward。

## C1. NLL 指标

对同一结构的不同等价视图：

\[
NLL(s_i\mid c)
=
-\sum_t\log p_\theta(s_{i,t}\mid s_{i,<t},c)
\]

同时报告：

- 完整序列 NLL。
- 每 Token NLL。
- 每结构等价视图 NLL 均值。
- 每结构等价视图 NLL 方差。
- 视图间最大差值。

## C2. 配对敏感性

主要指标：

\[
\Delta NLL(G)
=
NLL(s_{\mathrm{reordered}})
-
NLL(s_{\mathrm{original}})
\]

分别按以下维度分组：

- 节点数量。
- 边数量。
- 序列长度。
- 周期轴数量。
- 元素种类数量。
- 图复杂度。

检查 P103 的差异是否由少数结构主导。

## C3. 结构规模控制

虽然238对样本的长度和 Token 频次完全一致，但仍然需要按结构复杂度分层。

避免将结构规模与序列化敏感性混淆。

## C4. 输出

`reports/P104_baseline_sensitivity_recheck.md`

如果 P103 的敏感性无法复现：

停止正式训练，重新检查历史评价。

---

# 六、P104-D：REVA 算法设计

这是本轮主要算法。

## D1. 原始 MLE

原始训练：

\[
L_{\mathrm{MLE}}
=
-\sum_t\log p_\theta(s_t\mid s_{<t},c)
\]

每个 Structure ID 使用原始序列。

## D2. REVA

对每个结构 \(G\)，建立合法等价视图集合：

\[
\mathcal E(G)
=
\{s_1,s_2,\ldots,s_n\}
\]

训练时随机选择：

\[
s'\sim q(s'\mid G)
\]

训练目标：

\[
L_{\mathrm{REVA}}
=
-\mathbb E_{s'\sim q(s'\mid G)}
\left[
\log p_\theta(s'\mid c)
\right]
\]

其中 q 是经过严格验证的等价视图采样分布。

主要实验使用均匀采样。

每个结构每次被访问只采样一个等价视图。

不增加每个结构的总抽样次数。

## D3. 重要限制

REVA 不要求所有等价视图的 Token 预测完全一致。

不同序列化顺序对应不同的合法下一 Token。

正确目标是：

**让模型能够合理学习不同合法序列化路径，而不是强迫不同位置的 Token 分布相同。**

因此：

不对未对齐的 Token 位置直接施加 KL 一致性损失。

不对不同节点位置直接施加 Hidden State MSE。

不将不同序列的第 t 个 Token 默认视为相同结构事件。

## D4. 等价视图采样

主要训练阶段：

- 每个结构组等权。
- 每次访问随机抽取一个合法边排列。
- 原始序列必须保留在候选集合中。
- 不允许只采样困难或高 NLL 视图。
- 不允许根据测试集结果改变采样分布。

随机种子独立记录。

## D5. Loss Normalization

主实验保持原始 MLE 的损失归一化方式。

因为主要视图变换保持 Token 长度和频次不变，可以直接比较同等 Token 预算下的训练效果。

如果个别扩展视图长度发生变化：

不能混入主实验。

必须单独报告。

输出：

`reports/P104_reva_algorithm_definition.md`

---

# 七、P104-E：Canonical Serialization 对照

Canonical Serialization 作为次要对照。

它与 REVA 的核心区别：

- REVA：训练时接触多个等价视图。
- Canonical：每个结构只使用一种确定性规范序列。

## E1. 规范化算法

使用经过验证的周期图规范化实现。

要求：

- 相同等价周期图得到一致规范结果。
- 保留元素标签。
- 保留边方向。
- 保留多重边和自环。
- 保留周期位移。
- 保留周期子群。
- 规范化过程可复现。

## E2. 规范序列生成

将规范化周期图转换成有效 SLICES。

必须经过：

- Parser。
- 周期图认证。
- 节点映射检查。
- P96 必要的结构身份检查。

如果规范化无法稳定产生有效 SLICES：

Canonical 实验臂标记 BLOCKED。

不能用不合法的伪规范序列进行训练。

## E3. 规范化风险

重点检查：

- 是否产生过长序列。
- 是否偏向特定节点编号。
- 是否降低结构多样性。
- 是否产生不均匀 Token 分布。
- 是否增加 C2 解码难度。

Canonical 只作为对照，不预设优于 REVA。

输出：

`reports/P104_canonical_serialization.md`

---

# 八、P104-F：ECML 数学和计算可行性

ECML 不进入第一轮训练。

先完成理论分析。

目标：

\[
P_\theta(G\mid c)
=
\sum_{s\in\mathcal E(G)}
P_\theta(s\mid c)
\]

损失：

\[
L_{\mathrm{ECML}}
=
-\log P_\theta(G\mid c)
\]

但完整等价类可能非常大。

必须研究：

1. 有限等价视图近似。
2. Monte Carlo 估计。
3. Importance Sampling。
4. 视图采样偏差。
5. 等价视图数量差异。
6. LogSumExp 数值稳定性。
7. 计算复杂度。
8. 梯度估计偏差。

特别注意：

如果从 q(s|G) 采样视图，简单计算：

\[
-\log\left(
\frac{1}{K}\sum_i P_\theta(s_i\mid c)
\right)
\]

并不自动等于完整等价类边际似然。

必须分析采样分布 q 和目标等价类分布之间的关系。

如果无法构造合理估计器：

ECML 仅保留为理论研究，不进入 P104 训练。

输出：

`reports/P104_ecml_feasibility.md`

---

# 九、P104-G：小规模训练实验

只有 A—F 的数据准入和算法检查全部通过后，才允许启动 GPU Pilot。

## G1. 实验臂

主实验：

| 实验臂 | 方法 | 目的 |
|---|---|---|
| A0 | MLE | 原始训练基线 |
| A1 | REVA | 等价视图随机增强 |
| A2 | Canonical MLE | 规范序列对照，前提是规范化通过 |

ECML 不训练。

如果 Canonical 不通过准入：

只保留 MLE 和 REVA。

## G2. 初始化

三个训练 Seed：

- 10401。
- 10402。
- 10403。

每个 Seed 内：

MLE、REVA 和 Canonical 使用相同的初始化权重。

使用相同的模型结构。

使用相同的 Tokenizer。

使用相同的属性条件输入。

使用相同的 C2。

使用相同的优化器和训练配置。

禁止给 REVA 增加模型参数。

## G3. 训练数据

使用 D20000 中经过审计的训练结构。

所有等价视图必须按 Structure ID 分组。

不能将同一个晶体的不同视图拆到训练和测试。

如果预训练 Checkpoint 已经暴露部分测试结构：

如实标记。

## G4. 训练预算

每个 Seed、每个实验臂：

最多1000次更新。

如果工程冒烟显示资源不足：

在正式训练前统一缩减所有实验臂的更新预算。

不允许只缩减某个方法。

主要公平口径：

- 相同训练 Token 预算。
- 相同结构组采样次数。
- 相同优化器更新数。

由于所有主实验视图保持长度和 Token 频次一致，能够较好地匹配训练曝光。

同时记录：

- 实际 Token 数。
- CUDA 更新时间。
- GPU 时间。
- 峰值显存。
- 实际训练样本曝光次数。

## G5. 训练过程

每个 Seed 独立运行。

每个实验臂保存：

- Step 0。
- Step 250。
- Step 500。
- Step 750。
- Step 1000。

使用独立开发集选择最终 Checkpoint。

不能使用正式生成测试集选步。

## G6. GPU 资源

服务器：

`compute-2`

优先物理 GPU：

0、6。

共享模式。

GPU 总预算上限：

**2.0 GPU·h。**

训练前先实测单次更新耗时。

如果估算总预算超过2.0 GPU·h：

必须统一减少所有实验臂的更新次数。

不能自动申请额外预算。

不能独占 GPU。

不能终止其他任务。

输出：

`reports/P104_training_results.md`

---

# 十、P104-H：等价表示能力评价

这是本轮第一个主要评价维度。

对每个测试结构准备多个经过验证的等价视图。

同一个结构的全部视图必须在同一个测试分区。

## H1. Teacher-Forced NLL

统计：

- 原始视图 NLL。
- 等价重排视图 NLL。
- 每 Token NLL。
- 完整序列 NLL。
- 每结构 NLL 方差。
- 最大 NLL 差值。

## H2. 序列化敏感性

定义：

\[
S(G)=
\operatorname{Var}_{s\in\mathcal E_{\mathrm{test}}(G)}
\left[
\frac{NLL(s)}{|s|}
\right]
\]

报告：

- MLE。
- REVA。
- Canonical。

注意：

测试等价视图数量不足时，不能把样本方差解释为完整等价类方差。

## H3. 视图覆盖

统计：

- 训练中接触的不同等价视图数量。
- 测试时未见过的边排列数量。
- 训练视图重复率。
- 视图多样性。
- 不同结构的视图覆盖。

## H4. 概率质量

研究模型是否将概率从某一种固定边排列扩展到其他合法等价排列。

如果有足够数据，估计：

- 原始序列概率。
- 已知等价视图概率。
- 有限等价类概率下界。

不能把有限视图概率之和直接称为完整结构概率。

---

# 十一、P104-I：自由生成评价

这是本轮最重要的结果。

NLL 改善不是最终目标。

必须开展自由生成。

## I1. 统一生成合同

所有方法使用：

- 相同 C2。
- 相同属性目标。
- 相同 Temperature。
- 相同 Top-k。
- 相同 Top-p。
- 相同最大415 Token。
- 相同 EOS。
- 相同采样 Seed。
- 相同 P96 后端。
- 相同合理性阈值。
- 相同共同参考库。

主目标：

形成能：

`-1.00 ± 0.35 eV/atom`

## I2. 请求规模

三个训练 Seed。

每个 Seed、每个实验臂300条正式请求。

如果有三个实验臂：

\[
3\times3\times300=2700
\]

条正式请求。

如果 Canonical 不通过准入：

则使用：

\[
3\times2\times300=1800
\]

条正式请求。

所有请求必须使用新的 Request ID。

不能复用 P92—P103 的正式生成请求。

正式请求 Manifest 必须在生成前冻结。

## I3. 主要指标

第一主要终点：

合理唯一结构产出率：

\[
Y_{\mathrm{valid}}
=
\frac{N_{\mathrm{reasonable,unique}}}
{N_{\mathrm{requests}}}
\]

第二主要终点：

共同库外合理唯一结构产出率：

\[
Y_{\mathrm{novel}}
=
\frac{N_{\mathrm{reasonable,unique,novel}}}
{N_{\mathrm{requests}}}
\]

其他指标：

- CIF 成功率。
- 原生周期图通过率。
- E2 覆盖。
- E3 覆盖。
- 组成多样性。
- 节点数量分布。
- 边数量分布。
- EOS 失败率。
- 重复率。
- ALIGNN 联合产出。
- P0 联合产出。

所有失败保留在分母。

只有 P96 的 UNIQUE_CIF 可以进入合理唯一结构统计。

PARAMETERIZED_FAMILY 和 UNDERDETERMINED 不计为唯一 CIF。

## I4. 计算效率

报告：

- 训练时间。
- 训练 GPU·h。
- 推理延迟。
- P50。
- P95。
- 峰值显存。
- 每 GPU 分钟合理唯一结构。
- 每 GPU 分钟库外合理唯一结构。

不能只报告质量提升而忽略训练和推理成本。

---

# 十二、P104-J：三 Seed 统计

三个训练 Seed：

10401、10402、10403。

必须分别报告：

- 每个 Seed 的结果。
- 三 Seed 均值。
- 标准差。
- Seed 级配对差。
- Seed 级95%区间。
- 三 Seed 收益方向。

主要比较：

REVA − MLE。

次要比较：

Canonical − MLE。

如果 Canonical 不存在：

只报告 MLE 和 REVA。

请求级 Bootstrap 作为辅助。

不能将2700条请求视为2700个独立训练 Seed。

不能将一个结构的多个等价视图视为多个独立晶体。

---

# 十三、P104-K：预注册裁决

本轮不再设置强制3个百分点收益门槛。

但必须满足以下条件。

## GO

- 等价视图全部通过严格准入。
- REVA 降低序列化敏感性。
- 三个 Seed 的自由生成结果方向一致。
- 合理唯一率有正向证据。
- 共同库外合理唯一率没有明显退化。
- 没有明显增加重复结构。
- 计算成本合理。

允许进入 P105 三 Seed 独立复验或更大规模验证。

## CONDITIONAL GO

- NLL 敏感性明显改善。
- 自由生成有正向信号。
- 但统计区间较宽，或者结构新颖性存在轻微退化。

只允许进行一次针对性复核。

## STOP

出现以下情况之一：

- REVA 只降低 NLL 方差，但自由生成没有收益。
- 结构合理唯一率没有改善。
- 库外合理唯一率明显下降。
- 收益来自增加训练曝光而不是等价视图机制。
- 训练成本显著增加。
- 视图质量无法得到严格保证。

则停止 REVA 路线。

## BLOCKED

如果：

- 等价视图数据不足。
- 全库泄漏无法排除。
- 规范化实现不可靠。
- 初始 Checkpoint 暴露无法核实。
- GPU 预算不足。

则保留未完成状态，不得包装成成功。

---

# 十四、P104-L：资源与服务器约束

服务器：

`compute-2`

物理 GPU：

0、6。

共享模式。

不得独占 GPU。

不得终止其他任务。

不得修改其他任务配置。

GPU 预算上限：

**2.0 GPU·h。**

预算安排：

| 阶段 | GPU预算 |
|---|---:|
| 训练冒烟 | 0.1 |
| MLE/REVA/Canonical Pilot | 1.3 |
| 自由生成 | 0.4 |
| 预留 | 0.2 |
| 合计 | 2.0 |

如果 CPU 审计阶段未通过：

不启动 GPU。

如果 Canonical 不通过准入：

不为它消耗 GPU。

如果估算总预算超限：

正式训练前统一缩减实验臂预算。

启动前检查：

```bash
hostname
nvidia-smi
nvidia-smi -L
nvidia-smi pmon -c 1
lscpu
free -h
df -h
```

所有任务支持断点续传。

GPU 0、6 仅共享使用。

---

# 十五、P104-M：交付目录

新建：

`experiments/P104_equivalence_aware_transformer_pilot/`

目录：

```text
P104_equivalence_aware_transformer_pilot/
├── manifests/
│   ├── P104_equivalence_admission.csv
│   ├── P104_structure_identity_manifest.csv
│   ├── P104_training_manifest.csv
│   └── P104_generation_manifest.csv
├── src/
│   ├── equivalence_sampler.py
│   ├── equivalent_view_validator.py
│   ├── canonical_serializer.py
│   ├── reva_training.py
│   └── evaluation.py
├── reports/
│   ├── P104_equivalence_admission.md
│   ├── P104_data_leakage_and_weight_audit.md
│   ├── P104_baseline_sensitivity_recheck.md
│   ├── P104_reva_algorithm_definition.md
│   ├── P104_canonical_serialization.md
│   ├── P104_ecml_feasibility.md
│   ├── P104_training_results.md
│   ├── P104_equivalence_invariance_results.md
│   ├── P104_generation_results.md
│   ├── P104_three_seed_statistics.md
│   ├── P104_compute_efficiency.md
│   ├── P104_final_decision.md
│   └── P104_next_stage_recommendation.md
├── data/
├── checkpoints/
├── generated/
├── cif/
├── logs/
├── figures/
└── SHA256SUMS
```

所有历史实验只读。

所有新增数据、模型和报告生成 SHA256。

---

# 十六、最终必须提供的结果表

## 表一：等价数据准入

| 指标 | 数量 |
|---|---:|
| 原始结构组 | 1,734 |
| 历史替代序列 | 6,904 |
| 通过 Level 2 | |
| 通过 Level 3 | |
| 隔离视图 | |
| 可用于 REVA | |

## 表二：序列化敏感性

| 方法 | 原始视图 NLL | 重排视图 NLL | NLL差 | 每结构方差 |
|---|---:|---:|---:|---:|
| MLE | | | | |
| REVA | | | | |
| Canonical | | | | |

## 表三：自由生成

| 方法 | Seed10401 | Seed10402 | Seed10403 | Mean±SD |
|---|---:|---:|---:|---:|
| MLE | | | | |
| REVA | | | | |
| Canonical | | | | |

分别填写：

- 合理唯一率。
- 库外合理唯一率。
- CIF 成功率。
- E2/E3 覆盖。
- ALIGNN 联合产出。
- P0 联合产出。

## 表四：公平计算预算

| 方法 | 训练Token | 结构曝光 | 更新数 | GPU时间 | 推理时间 |
|---|---:|---:|---:|---:|---:|
| MLE | | | | | |
| REVA | | | | | |
| Canonical | | | | | |

## 表五：最终研究裁决

| 方向 | 序列化敏感性改善 | 自由生成收益 | Seed稳定性 | 成本 | 决策 |
|---|---|---|---|---|---|
| REVA | | | | | |
| Canonical | | | | | |
| ECML | | | | | |

---

# 十七、最终必须回答的20个问题

1. 1,734个结构组中有多少具有严格有效的等价视图？
2. 6,904条替代序列有多少通过周期图认证？
3. 有多少同时通过三维结构身份验证？
4. 全库几何近重复检查是否完成？
5. 238对 NLL 差异是否能够复现？
6. 序列化敏感性是否随结构复杂度增加？
7. REVA 是否降低等价视图之间的 NLL 方差？
8. REVA 是否提高未见过边排列的 Teacher-Forced 概率？
9. REVA 是否提高自由生成合理唯一率？
10. REVA 是否提高库外合理唯一率？
11. REVA 是否改变结构多样性？
12. REVA 是否仅仅增加训练曝光？
13. 等价视图数量不同是否造成训练权重偏差？
14. Canonical Serialization 是否降低序列化敏感性？
15. Canonical 是否损失生成多样性？
16. ECML 是否存在可行的有限视图估计器？
17. REVA 与 C2 是否具有独立算法机制？
18. REVA 与 K2 是否能够合理组合？
19. REVA 是否值得进入 P105 独立复验？
20. 是否有充分证据将 REVA 作为论文第二创新点候选？

---

# 十八、研究纪律

- 不修改 P103 的 STOP 裁决。
- 不重新启动 NIAM。
- 不重新启动 RCRQ。
- 不重新启动 ICRA。
- 不重新启动几何可识别性 Transformer。
- 不修改 C2。
- 不修改 K2。
- 不修改 PRA。
- 不修改 Tokenizer。
- 不修改 D20000。
- 不修改训练数据划分。
- 不修改形成能目标。
- 不修改共同参考库。
- 不将相同组成当作结构等价。
- 不将周期图等价直接当作三维结构等价。
- 不允许破坏周期位移的变换。
- 不允许破坏节点身份映射。
- 不允许破坏多重边和自环。
- 不将 Token Shuffle 当作合法增强。
- 不将等价视图直接追加后导致结构权重不均。
- 不将有限视图概率和称为完整等价类概率。
- 不将 NLL 改善当作自由生成改善。
- 不将请求级 Bootstrap 当作 Seed 级统计。
- 不将代理属性预测称为真实 DFT。
- 不使用测试集选步。
- 不根据测试结果修改采样分布。
- 不删除失败请求。
- 不超过2.0 GPU·h。
- 不独占 GPU。
- 不终止其他任务。
- 保留全部阴性结果。

---

# 十九、开始执行

现在正式启动 P104。

服务器：

`compute-2`

优先物理 GPU：

0、6。

本轮 GPU 预算上限：

**2.0 GPU·h。**

### 第一阶段：CPU 数据准入

1. 恢复1,734个历史结构组。
2. 恢复6,904条替代序列。
3. 验证周期图等价。
4. 继续隔离11对三维互配失败视图。
5. 检查全库几何近重复。
6. 检查结构级数据泄漏。
7. 检查 Token 长度和频次。
8. 冻结 REVA 训练 Manifest。

如果主要等价视图无法通过准入：

停止正式训练。

### 第二阶段：CPU 基线复核

1. 复核238对序列化敏感性。
2. 分析不同结构规模。
3. 分析不同边排列。
4. 复核 NLL 计算。
5. 冻结主要评价指标。

### 第三阶段：算法准入

1. 确定 REVA 的采样规则。
2. 确定每个结构的采样权重。
3. 确定等 Token 预算。
4. 检查 Canonical Serializer。
5. 分析 ECML 数学可行性。
6. 冻结训练合同。

### 第四阶段：小规模训练

如果前面全部通过：

1. MLE 三 Seed。
2. REVA 三 Seed。
3. Canonical 三 Seed（仅当通过准入）。
4. 每臂最多1000次更新。
5. 使用相同初始权重。
6. 使用相同训练预算。
7. 独立开发集选步。

### 第五阶段：自由生成

1. 冻结模型。
2. 建立新 Request Manifest。
3. 统一 C2。
4. 统一 P96。
5. 进行配对自由生成。
6. 计算结构指标。
7. 计算代理属性指标。
8. 完成三 Seed 统计。

### 第六阶段：最终裁决

明确区分：

- 序列化敏感性是否降低。
- 结构等价是否正确。
- 自由生成是否改善。
- 库外结构是否保持。
- 计算成本是否合理。
- 是否存在数据泄漏。

如果 REVA 只改善 NLL 方差，没有改善自由生成：

STOP。

如果 REVA 改善自由生成，但结构新颖性明显下降：

CONDITIONAL GO。

如果 REVA 在三个 Seed 上具有稳定正向收益，且超过 MLE：

GO，进入 P105 独立复验。

如果数据或计算条件不足：

BLOCKED。

**最终目标：让 MatterGPT 从依赖一种固定 SLICES 序列化方式，转向能够学习同一周期晶体的多种合法结构表示，并通过自由生成证明这种表示学习真正提高了晶体生成能力。**