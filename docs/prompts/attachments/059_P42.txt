# P42：同组成多结构条件下的形成能可辨识性与残差生成可行性研究

## 一、研究目标

项目目录：

`@PROJECT_ROOT@`

毕业论文：

《基于深度学习的材料逆向生成》

研究视角：

计算机科学、深度学习、条件生成、表示学习、残差建模、数据可辨识性。

本阶段不训练完整 Transformer，不启动 GPU 训练，不修改 MatterGPT。

核心研究方向：

**Composition-conditioned Residual Generation（组成条件下的残差属性生成）**

### 1. 研究背景

P14—P41 已完成大量 MatterGPT 生成算法实验。

目前已经确认：

- MatterGPT 能够使用形成能作为连续属性条件。
- P40 发现形成能对节点数、边密度预测具有一定增量信息。
- 但控制元素组成后，形成能的增量预测价值明显下降。
- P41 的节点数和边密度粗结构计划没有通过生成验证。
- 目前形成能代理评价不能替代 DFT。
- P26 的形成能工程训练集有 1,847 个结构组。
- P26 的带隙工程训练集有 1,847 个结构组。
- P26 已获得 2,379 个可追溯的结构—双属性快照配对。
- 能逐标签核实原始计算任务、计算方法和修正过程的样本仍为 0。
- 旧 Alex 数据存在同文本异带隙冲突，未经认证的数据不得重新纳入。

目前最大的疑问是：

**MatterGPT 是否主要通过元素组成预测形成能，而没有充分学习相同组成内部不同晶体结构所对应的属性差异？**

本阶段必须先从数据层面回答这个问题。

### 2. 核心研究假设

H1：同一化学组成下存在多个不同晶体结构。

H2：这些结构之间存在可重复、可追溯的形成能差异。

H3：仅使用元素组成预测形成能，存在无法解释的残差。

H4：加入结构描述后，可以在控制元素组成、晶系和数据来源的情况下，解释一部分形成能残差。

H5：这种组成之外的结构信息可以转化为深度学习模型可利用的条件生成信号。

以上全部是待验证假设。

不能预先认定成立。

### 3. 本阶段的核心目标

回答五个问题：

1. 同组成不同结构的样本到底有多少？
2. 同一组成内部的形成能差异有多大？
3. 这些差异是否来自真实结构差异，还是数据来源、计算方法、标签冲突？
4. 组成之外的结构特征是否能够解释形成能残差？
5. 现有数据是否足以支持第二个计算机方向算法创新？

### 4. 执行范围

本阶段：

- 只做数据审计。
- 只做 CPU 统计分析。
- 只做传统机器学习可行性探针。
- 不训练 MatterGPT。
- 不修改 MatterGPT。
- 不训练新的深度学习模型。
- 不修改 C0/C2。
- 不重新生成材料结构。
- 不使用未经认证的旧 Alex 数据。

新目录：

`experiments/P42_composition_residual_identifiability/`

P14—P41 所有历史文件和 Checkpoint 只读。

---

# 二、P42-A：历史数据与来源审计

首先读取：

`experiments/P26_dataset_reconstruction/`

重点文件：

- `reports/P26_dataset_reconstruction.md`
- `reports/P26_property_distribution.md`
- `reports/P26_data_provenance.md`
- `reports/P26_bandgap_conflict_analysis.md`
- `reports/P26_test_leakage_audit.md`
- `reports/P26_pretraining_finetuning_design.md`
- `reports/P26_decision.md`

同时读取：

- P28 形成能代理模型审计。
- P40 条件数据审计。
- P40 形成能条件反事实实验。
- P41 粗结构计划数据审计。

### A1. 数据来源核查

逐条检查现有形成能数据的：

- Structure ID。
- Crystal Group ID。
- Reduced Formula。
- Composition。
- SLICES。
- CIF。
- Formation Energy。
- 数据来源。
- 原始来源记录。
- 快照版本。
- 计算方法。
- 计算修正。
- 计算任务标识。

必须区分：

1. 可追溯的数据库快照标签。
2. 有原始计算任务记录的标签。
3. 已核实计算方法与修正的标签。
4. 来源不明确或存在冲突的标签。

不能将数据库快照可追溯直接等同于 DFT 标签已经核实。

### A2. 历史冲突处理

P26 已发现旧 Alex 数据中存在 9,213 个相同文本对应不同带隙值的记录。

这些记录继续隔离。

不得通过：

- 求平均。
- 随机保留。
- 选择最接近目标值。
- 按模型预测值筛选。

等方式擅自解决冲突。

如果发现 P26 工程数据内部存在同一结构多标签冲突，必须独立列出。

### A3. 数据身份

建立三种不同身份：

- Crystal Identity：三维晶体结构身份。
- Composition Identity：化学组成身份。
- Serialization Identity：SLICES 字符串身份。

同一晶体不同 SLICES 表示不能当作不同结构。

同一组成的不同晶体结构不能被误合并为同一个结构。

输出：

`reports/P42_data_provenance_audit.md`

---

# 三、P42-B：同组成多结构数据规模审计

这是本阶段最重要的第一项分析。

## B1. 统一化学组成

对所有结构计算规范化 Reduced Formula。

例如：

- A2B4 → AB2。
- A4B2 → A2B。

具体元素排序和约分使用统一的化学式规范化函数。

不能只使用原始化学式字符串分组。

同时保留：

- 原始化学式。
- 规范化化学式。
- 元素种类数量。
- 原子数。
- 元素比例向量。

## B2. 同组成分组

按照规范化化学组成分组：

\[
G_c=\{S_1,S_2,\ldots,S_n\}
\]

对每个组成组统计：

- 独立晶体结构数量。
- 不同晶系数量。
- 不同空间群数量（如果数据可靠）。
- 不同节点数量。
- 不同 SLICES 序列数量。
- 形成能标签数量。
- 形成能来源数量。

重点识别：

只有一个结构的组成组。

有两个结构的组成组。

有三个及以上结构的组成组。

具有多个不同晶体结构且形成能标签均可追溯的组成组。

## B3. 结构等价性去重

必须使用 StructureMatcher 和 P26 冻结的结构匹配口径。

不能只依据：

- 化学式。
- 晶胞参数。
- SLICES 字符串。
- 空间群。

判断两个结构是否相同。

对于同一组成：

1. 进行结构等价性去重。
2. 保留独立结构 ID。
3. 保留不同来源的标签记录。
4. 检查是否存在同结构多标签。

## B4. 统计报告

输出：

| 指标 | 统计结果 |
|---|---:|
| 总训练结构组 | |
| 不同 Reduced Formula 数量 | |
| 至少有两个独立结构的组成数量 | |
| 至少有三个独立结构的组成数量 | |
| 同组成多结构总数 | |
| 具有可追溯形成能的多结构组 | |
| 标签来源一致的多结构组 | |
| 存在标签冲突的多结构组 | |
| 结构等价重复记录 | |

同时绘制：

- 每个组成对应的独立结构数量分布。
- 每个组成对应的形成能标签数量分布。
- 同组成不同结构的形成能范围分布。

输出：

`reports/P42_same_composition_statistics.md`

---

# 四、P42-C：同一组成内部的形成能差异分析

这一步需要区分真实结构差异与标签噪声。

## C1. 组内形成能统计

对于同一个化学组成：

\[
G_c=\{S_1,\ldots,S_n\}
\]

记录：

\[
E_c=\{E_1,\ldots,E_n\}
\]

计算：

\[
\mu_c=\frac{1}{n}\sum_i E_i
\]

\[
\sigma_c^2=
\frac{1}{n}\sum_i(E_i-\mu_c)^2
\]

以及：

\[
\Delta E_c=
\max_i E_i-\min_i E_i
\]

同时统计：

- 组内标准差。
- 组内极差。
- 中位绝对偏差。
- 不同结构对的形成能差。
- 不同标签来源之间的差异。

### 特别注意

不同结构之间的形成能差异不一定全部来自真实结构差异。

可能还受到：

- 不同计算方法。
- 不同计算修正。
- 不同数据库版本。
- 不同参考能。
- 不同计算任务。
- 结构优化程度。

影响。

因此必须尽可能按照数据来源分层。

## C2. 同来源结构比较

优先研究：

相同组成、相同数据来源、相同计算口径下的不同晶体结构。

如果缺少明确的计算方法信息，不得将它们称为同一 DFT 协议下的严格比较。

分别报告：

- 来源一致且计算口径可核查的组。
- 来源一致但计算方法不完整的组。
- 不同来源的组。
- 来源不明的组。

## C3. 形成能差异显著性

对每个组成组，计算：

\[
\Delta E_{ij}=|E_i-E_j|
\]

统计：

- 差异小于 0.01 eV/atom 的结构对。
- 差异在 0.01—0.05 eV/atom 的结构对。
- 差异在 0.05—0.10 eV/atom 的结构对。
- 差异大于 0.10 eV/atom 的结构对。

这些只是描述性分组，不代表物理显著性门槛。

必须另外根据标签来源和计算误差讨论其可靠性。

不能将所有不同数值都认定为有意义的属性差异。

## C4. 组内属性排序

对于每个具有多个独立结构的组成：

建立形成能排序：

\[
S_{(1)},S_{(2)},\ldots,S_{(n)}
\]

检查：

- 形成能排序是否稳定。
- 是否受到数据来源影响。
- 是否存在同结构标签不一致。
- 是否存在异常值。

输出：

`reports/P42_within_composition_energy_analysis.md`

---

# 五、P42-D：建立组成基线模型

这是判断结构信息是否有独立价值的关键。

不能只用一个简单线性回归就认定组成已经解释了全部形成能。

至少建立三类组成基线。

## D1. Baseline 0：全局均值

\[
\hat E_0=\bar E
\]

作为最低基线。

## D2. Baseline 1：元素组成预测器

输入：

- 元素种类。
- 元素比例。
- 原子数。
- 组成统计特征。

候选算法：

- Ridge Regression。
- Random Forest。
- Extra Trees。
- Gradient Boosting。
- XGBoost（如果环境已有）。

优先使用已有可用依赖。

不需要安装大型机器学习框架。

## D3. Baseline 2：组成 + 晶系

\[
\hat E_2=f(\mathrm{Composition},\mathrm{CrystalSystem})
\]

用于衡量晶系信息带来的增量。

## D4. Baseline 3：组成 + 晶系 + 结构规模

\[
\hat E_3=
f(\mathrm{Composition},\mathrm{CrystalSystem},N_{\mathrm{nodes}},L)
\]

其中 L 为序列长度。

该模型用于诊断。

不能将真实结构规模当作实际逆向生成时已知的条件。

## D5. 交叉验证

必须采用分组交叉验证。

至少设置两种评估协议：

### 协议 A：Composition-held-out

训练集与验证集的化学组成完全隔离。

测试模型对未见组成的泛化能力。

### 协议 B：Within-composition Structure-held-out

同一组成可以同时出现在训练和验证中，但具体晶体结构必须隔离。

该协议专门检验：

模型能否区分相同组成内部的不同结构。

注意：

这两种协议研究的是不同问题，不能混合报告。

同一结构不同 SLICES 表示必须归为同一个 Crystal Group。

### D6. 统计指标

- MAE。
- RMSE。
- R²。
- Spearman。
- Pearson。
- 95% CI。

按 Composition Group Bootstrap。

不能将同一组成内的多个结构对当作完全独立样本。

输出：

`reports/P42_composition_baseline.md`

---

# 六、P42-E：组成残差分析

这是本阶段的核心计算机研究问题。

## E1. 计算组成残差

使用交叉验证得到的 Out-of-Fold 组成预测：

\[
\hat E_{\mathrm{comp},i}
\]

定义：

\[
\boxed{
r_i=E_i-\hat E_{\mathrm{comp},i}
}
\]

必须使用 Out-of-Fold 预测。

不能使用模型在自身训练样本上的拟合值计算残差，否则会产生过度乐观偏差。

组成模型应在每个 Fold 的训练数据上拟合，再预测对应验证 Fold。

## E2. 残差分布

统计：

- 残差均值。
- 残差标准差。
- 残差范围。
- 不同组成的残差分布。
- 同组成不同结构的残差差异。
- 不同来源的残差差异。

重点判断：

组成模型是否已经解释了大部分形成能变化。

## E3. 结构特征增量预测

在组成基线基础上加入结构描述。

候选结构特征：

- 晶系。
- 空间群（仅在可靠时使用）。
- 节点数量。
- 边数量。
- 周期边比例。
- 配位统计。
- 晶格参数。
- 结构指纹。

必须区分：

**基础结构特征**与**推理时不可获得的结构真值特征**。

本阶段可以使用完整结构特征进行离线诊断，但不能直接声称这些特征可以用于逆向生成部署。

建立：

\[
\hat r_i=f_\phi(X_{\mathrm{structure},i})
\]

最终预测：

\[
\hat E_i=
\hat E_{\mathrm{comp},i}+\hat r_i
\]

比较：

- Composition-only。
- Composition + Crystal System。
- Composition + Structure Features。
- Composition + Structure Features + Residual Model。

### E4. 关键控制

必须检查：

1. 控制组成后，结构特征是否仍然有增量。
2. 控制晶系后，是否仍然有增量。
3. 控制序列长度后，是否仍然有增量。
4. 控制数据来源后，是否仍然有增量。
5. 控制节点数量后，哪些结构特征仍然有效。

不能仅依赖随机划分得到高 R²。

## E5. 重要统计限制

残差是由第一阶段预测器估计得到的，不是真实观测变量。

因此必须报告：

- OOF 预测方法。
- Fold 划分。
- 残差估计误差。
- Bootstrap 不确定性。
- 不同组成分组下的稳定性。

如果残差预测只在随机划分中有效，而在 Composition-held-out 或 Within-composition Structure-held-out 中失效，必须明确指出泛化边界。

输出：

`reports/P42_residual_identifiability.md`

---

# 七、P42-F：检查结构特征是否存在组成之外的信息

这一部分重点防止再次出现 P20 的元素组成捷径。

## F1. 结构特征候选

优先使用现有 P30/P40 已经计算过的结构特征。

不要为了提高预测效果引入大量未经审计的特征。

可以包括：

- 周期图结构统计。
- 节点度数分布。
- 边类型分布。
- 几何指纹。
- 配位数分布。
- 晶格参数。
- 结构对称性。

所有特征必须能够追溯到真实结构。

## F2. 特征消融

建立：

| 编号 | 输入 |
|---|---|
| F0 | Composition |
| F1 | Composition + Crystal System |
| F2 | Composition + Node Count |
| F3 | Composition + Edge Statistics |
| F4 | Composition + Geometric Fingerprint |
| F5 | Composition + All Reliable Structure Features |

分别比较形成能残差预测能力。

## F3. 特征捷径检查

特别检查：

- 结构指纹是否间接包含组成信息。
- 晶系是否与数据来源高度相关。
- 节点数量是否只是组成规模的替代变量。
- 序列长度是否与数据预处理规则相关。
- 某些来源是否只包含特定元素或晶系。

通过特征相关性和分层消融检查这些问题。

不能仅凭模型 Feature Importance 认定某个特征具有独立物理意义。

## F4. 结构检索探针

可以建立一个简单的结构检索任务：

给定相同组成的两个不同结构，判断它们的形成能残差是否能够通过结构距离区分。

比较：

- 随机预测。
- 仅组成。
- 结构指纹。
- 结构统计特征。
- 组合模型。

使用组内排序准确率和 Spearman 相关性。

该探针仅用于可辨识性分析，不作为生成算法。

输出：

`reports/P42_structure_residual_probe.md`

---

# 八、P42-G：明确逆向生成任务的条件设定

这里必须特别谨慎。

目前论文任务是材料逆向生成，输入目标属性，生成 SLICES。

如果加入 Composition 作为条件，任务定义会发生变化。

因此必须分开研究两种场景。

## G1. 场景 A：已知组成的条件生成

目标：

\[
P(S|\mathrm{Composition},E_f^{target})
\]

在已知化学组成的前提下，生成具有目标形成能的不同晶体结构。

该场景适合研究：

Composition-conditioned Residual Generation。

优点：

可以在相同组成内部研究结构差异。

缺点：

与原始仅输入目标形成能的任务不同。

必须明确作为子任务或扩展任务。

## G2. 场景 B：未知组成的逆向生成

目标：

\[
P(S|E_f^{target})
\]

组成不是已知条件，而是生成结果的一部分。

不能直接把真实组成输入模型。

可以研究：

\[
P(C|E_f^{target})
P(S|C,E_f^{target})
\]

即先生成或采样组成，再进行组成条件下的结构生成。

但这属于更复杂的两阶段生成任务。

本阶段只做理论设计和数据可行性分析，不进行训练。

## G3. 任务定义对照

最终必须回答：

1. 原始 MatterGPT 属于哪一种任务？
2. Composition-conditioned 版本是否改变了任务定义？
3. 是否可以作为原始逆向生成任务的合理扩展？
4. 是否需要单独报告已知组成和未知组成两个实验？
5. 是否会导致论文题目与实际方法不一致？

输出：

`reports/P42_inverse_generation_task_definition.md`

---

# 九、P42-H：Composition-conditioned Residual Generation 算法候选设计

只有 P42-E 和 P42-F 通过，才允许进入这一部分的算法方案设计。

本阶段不训练模型。

提出三个候选方案。

## H1. Residual Property Conditioning

先建立组成预测器：

\[
\hat E_{\mathrm{comp}}=f_\psi(C)
\]

计算目标残差：

\[
r^{target}
=
E_f^{target}
-
\hat E_{\mathrm{comp}}
\]

将残差作为额外条件：

\[
P_\theta(S|C,r^{target})
\]

核心问题：

模型能否学习组成之外的结构属性差异？

这是第一优先级候选。

## H2. Composition-conditioned Residual Adapter

保留 MatterGPT Backbone。

新增轻量残差条件编码器：

\[
h_r=E_\phi(r^{target})
\]

将其作为独立条件输入现有模型。

可以比较：

- 输入层条件融合。
- Conditional Layer Modulation。
- 轻量 Adapter。

但必须避免重复 P17 Cross-Attention 和 Gate。

本阶段只设计接口，不训练。

## H3. Joint Composition and Structure Generation

未知组成场景：

\[
P(C,S|E_f^{target})
=
P(C|E_f^{target})
P(S|C,E_f^{target})
\]

研究两个自回归生成阶段：

1. Composition Generator。
2. Structure Generator。

必须分析：

- 组成生成误差。
- 结构条件误差。
- 两阶段误差传播。
- 数据规模要求。
- 是否能够复用 MatterGPT 权重。

本阶段只进行可行性评估。

## H4. 创新性边界

必须检索：

- Residual Learning。
- Conditional Residual Generation。
- Composition-conditioned Molecular Generation。
- Disentangled Conditional Generation。
- Property-conditioned Crystal Generation。

明确区分：

- 原论文已有的残差建模。
- 已有分子生成应用。
- 已有晶体生成应用。
- 我们计划新增的计算机算法机制。

不能将普通残差条件输入直接称为原创。

输出：

`reports/P42_algorithm_proposals.md`

---

# 十、P42-I：候选创新方向量化排序

至少提出 15 个候选算法。

重点覆盖：

### 方向 A：条件残差建模

1. Residual Property Conditioning。
2. Composition-conditioned Residual Adapter。
3. Conditional Residual VAE。
4. Residual Latent Generation。
5. Residual-aware Conditional Transformer。

### 方向 B：表示解耦

6. Composition-Structure Disentanglement。
7. Conditional Factorized Latent Space。
8. Invariant Representation Learning。
9. Conditional Mutual Information Maximization。
10. Multi-view Structure Representation。

### 方向 C：检索增强生成

11. Composition-aware Retrieval Augmentation。
12. Residual-conditioned Retrieval。
13. Structure Prototype Memory。
14. Retrieval-guided Autoregressive Generation。

### 方向 D：层次化条件生成

15. Joint Composition and Structure Generation。

允许根据真实文献进一步增加候选。

对每个方案打分：

| 评价维度 | 权重 |
|---|---:|
| 计算机算法属性 | 25% |
| 公开代码和复现便利性 | 20% |
| 算力与实现难度 | 20% |
| 创新性与可解释性 | 15% |
| 实验可量化程度 | 15% |
| 毕业答辩适配性 | 5% |

重点展开前五名。

每个方案必须提供：

- 论文名称。
- 作者。
- 年份。
- 会议或期刊。
- arXiv 或正式论文链接。
- GitHub。
- 代码是否真实可访问。
- 是否提供训练脚本。
- 是否提供预训练权重。
- 原始算法。
- MatterGPT 迁移方案。
- 需要修改的网络模块。
- 是否需要重新训练。
- 预期算力。
- 消融实验。
- 失败风险。
- 停止条件。

不得编造论文、仓库和实验收益。

输出：

`reports/P42_top_candidates.md`

---

# 十一、P42-J：进入 P43 的门禁

本阶段必须根据真实数据结果作出决定。

## GO：进入 Residual Generation Pilot

必须满足：

1. 存在足够数量的同组成独立晶体结构。
2. 形成能标签没有明显来源冲突。
3. 同组成内部存在可重复的形成能差异。
4. 组成模型不能解释全部形成能差异。
5. 结构特征能够在控制组成后解释额外残差。
6. Within-composition Structure-held-out 验证存在稳定增量。
7. 结果不依赖单一数据来源。
8. 具有可实现的条件生成接口。

## CONDITIONAL GO

如果：

- 同组成多结构数据存在。
- 形成能差异存在。
- 但来源可靠性不足。

则只允许进行数据扩展和来源核查。

不允许训练新的条件生成模型。

## STOP

出现以下情况：

- 同组成多结构样本太少。
- 同组成形成能差异主要来自标签冲突。
- 结构特征无法解释组成残差。
- 结果仅在随机划分有效。
- Composition-held-out 与 Within-composition 验证均没有稳定证据。
- 形成能标签来源不足以支持研究结论。

如果 STOP，明确指出当前数据不适合研究组成残差生成。

不要为了获得 GO 结论更换统计口径。

---

# 十二、P42-K：执行纪律

1. P14—P41 历史文件只读。
2. 不覆盖历史 Checkpoint。
3. 不使用未经认证的旧 Alex 数据。
4. 不使用测试集拟合组成预测器。
5. 不使用测试集拟合残差模型。
6. 所有同结构等价 SLICES 归入同一个 Crystal Group。
7. Composition-held-out 与 Within-composition Structure-held-out 分开报告。
8. 所有残差使用 Out-of-Fold 预测计算。
9. 不将数据库快照标签称为已核实 DFT。
10. 不将代理模型预测称为真实形成能。
11. 不把相关性解释为因果关系。
12. 不把结构特征预测能力等同于结构条件生成能力。
13. 不将已知组成条件生成和未知组成逆向生成混为一谈。
14. 本阶段不训练完整 MatterGPT。
15. 不使用 GPU。
16. 不为了得到显著结果无限调整特征和模型。
17. 所有统计必须报告效应量、95% CI 和数据规模。
18. 如果数据可靠性不足，优先停止算法训练。

---

# 十三、P42-L：交付物

建立：

`experiments/P42_composition_residual_identifiability/`

生成：

1. `reports/P42_data_provenance_audit.md`
2. `reports/P42_same_composition_statistics.md`
3. `reports/P42_within_composition_energy_analysis.md`
4. `reports/P42_composition_baseline.md`
5. `reports/P42_residual_identifiability.md`
6. `reports/P42_structure_residual_probe.md`
7. `reports/P42_inverse_generation_task_definition.md`
8. `reports/P42_algorithm_proposals.md`
9. `reports/P42_top_candidates.md`
10. `reports/P42_novelty_audit.md`
11. `reports/P42_P43_execution_plan.md`
12. `reports/P42_decision.md`
13. `reports/P42_experiment_summary.csv`

保存：

- Crystal Group Manifest。
- Composition Group Manifest。
- Property Provenance Manifest。
- 同组成多结构清单。
- 标签冲突清单。
- OOF Prediction。
- Residual Dataset。
- 交叉验证划分。
- 统计脚本。
- SHA256 清单。

---

# 十四、最终必须回答的问题

1. 1,847 个训练结构中，有多少独立化学组成？
2. 有多少组成具有两个及以上独立晶体结构？
3. 有多少组成具有三个及以上独立晶体结构？
4. 同组成内部形成能差异有多大？
5. 这些差异有多少能够追溯到相同计算口径？
6. 组成模型能够解释多少形成能变化？
7. 控制组成后，结构特征能否预测形成能残差？
8. 该结果是否在两种交叉验证协议下都成立？
9. 是否存在组成之外的可学习结构信息？
10. 已知组成条件生成是否值得作为研究子任务？
11. 未知组成逆向生成是否需要两阶段生成？
12. Composition-conditioned Residual Generation 是否值得进入 GPU Pilot？
13. 是否有更适合当前数据规模的计算机算法？
14. 是否具备第二个毕业论文核心算法的实验基础？

---

# 十五、最终决策要求

最后必须明确选择：

- **P43-A：Residual Property Conditioning**
- **P43-B：Composition-aware Retrieval Augmentation**
- **P43-C：Disentangled Conditional Representation**
- **P43-D：数据扩展与标签核查**
- **STOP：当前数据不足以支持这些方向**

不允许全部 GO。

必须选择最有证据的一个主方向和最多一个备选方向。

如果数据无法支持组成内部的形成能残差学习，明确建议调整研究范围，不要继续堆叠网络结构。

**本阶段最高优先级：确认相同组成内部是否存在足够可靠、可重复、可学习的形成能结构差异。只有这一问题得到肯定回答，才启动 Composition-conditioned Residual Generation。**

现在开始执行 P42。