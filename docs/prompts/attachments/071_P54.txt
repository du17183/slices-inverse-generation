# P54：增量周期图关系预测深度验证
# Incremental Periodic Graph Relation Prediction

## 一、研究目标

项目目录：

`@PROJECT_ROOT@`

毕业论文：

《基于深度学习的材料逆向生成》

本阶段继续探索 MTP 的第二个算法创新点。

研究方向：

- Transformer Auxiliary Supervision
- Incremental Graph Completion
- Periodic Graph Representation
- Permutation-invariant Learning
- Serialization-invariant Learning
- Structured Autoregressive Generation

核心研究假设：

**当前 SLICES 前缀已经包含的部分周期图关系，能够为尚未生成的图关系提供额外预测信息。利用这些信息作为辅助监督，可能改善 Transformer 的结构化序列建模能力。**

P54 不直接训练完整 MatterGPT。

首先验证增量关系预测是否具备：

1. 足够的训练监督覆盖。
2. 跨等价序列化的一致性。
3. 超越组成和规模统计的独立预测价值。
4. 因果性。
5. 与已有 Pointer、Graph Bias 和 Graph Completion 方法的机制差异。
6. 可实现的置换不变关系预测目标。

本轮结束后必须明确是否允许 P55 GPU Pilot。

---

# 二、P53 已有结果与本轮研究边界

首先读取：

`experiments/P53_periodic_graph_relation_prediction/`

重点文件：

- `reports/P53_decision.md`
- `reports/P53_preregistered_cpu_gate.md`
- `reports/P53_relation_prediction_objective.md`
- `reports/P53_relation_loss_design.md`
- `reports/P53_relation_information_value.md`
- `reports/P53_cpu_probe_results.md`
- `reports/P53_causal_prefix_audit.md`
- `reports/P53_serialization_invariance.md`
- `reports/P53_candidate_architecture.md`
- `reports/P53_novelty_audit.md`

同时读取：

- `data/protocol.md`
- `data/input_sha256.json`
- `data/source_versions.json`
- `data/verification.json`
- `src/audit53.py`
- `src/prefix53.py`
- `src/probe53.py`
- `src/reports53.py`
- `src/contracts53.py`
- `src/sensitivity53.py`
- `src/r3_prior53.py`
- `src/verify53.py`

## 2.1 P53 已确认结果

| 指标 | 结果 |
|---|---:|
| 认证替代视图 | 7,788 |
| 唯一节点映射恢复 | 7,788/7,788 |
| 后缀扰动次数 | 142,645 |
| 后缀扰动导致输入变化 | 0 |
| 第8条边后基础 Macro AP | 0.6297 |
| 第8条边后图关系 Macro AP | 0.7648 |
| AP 增量 | +0.1351 |
| 95% CI | [+0.1205, +0.1501] |
| 预定早期事件共享已提交边 | 202/7,788 |
| 早期覆盖率 | 2.59% |
| 完整 R1 周期关系精确命中 | 0/235 |

P53 判定：

**CONDITIONAL GO，仅允许继续 CPU 验证，GPU Pilot 未放行。**

## 2.2 P54 要解决的核心问题

当前主要有三个障碍：

第一，关系预测的正向信号主要出现在第8条边之后。

第二，等价序列化之间的早期前缀匹配覆盖不足。

第三，完整周期图集合预测过于困难。

因此，本轮不再以完整周期图集合精确预测作为唯一目标。

研究重点收窄到：

**已声明节点之间尚未提交的增量周期边关系预测。**

但必须证明它不是 P35 Pointer Head 的简单扩展。

---

# 三、P54-A：历史脚本复现与数据完整性审计

首先执行 P53 已提供的三个后续 CPU 脚本：

1. `src/sensitivity53.py`
2. `src/r3_prior53.py`
3. `src/verify53.py`

执行前必须检查脚本实际代码，确认：

- 输入文件。
- 输出文件。
- 是否覆盖历史派生数据。
- 是否修改 P53 Manifest。
- 是否重新计算 StructureMatcher。
- 是否读取冻结测试集。
- 是否使用未来图信息构造当前输入。

特别注意：

P53 文档明确说明部分脚本会重写派生数据。

因此必须保护 P53 历史交付：

- P53 原目录只读。
- 在 P54 独立工作副本中运行。
- 不使用硬链接承载会被脚本修改的派生文件。
- 如需修改输出路径，复制脚本后修改输出根目录。
- 保存原始脚本 SHA256 和修改后的 Diff。
- 记录每次脚本运行的命令和环境。

运行前：

```bash
source src/env.sh
```

使用 P53 已核实的环境 Python。

所有脚本显式使用 CPU。

执行后核验 P53 历史输入和归档 SHA256 不变。

## A1. 复现 P53 结果

必须重新得到：

- 7,788 个认证替代视图。
- 142,645 次后缀扰动。
- R2 第8条边 Macro AP。
- R1 完整周期图关系精确命中率。
- 202/7,788 早期覆盖率。

如果结果不一致：

先定位数据、代码、统计或环境差异。

不得继续设计新算法。

输出：

`reports/P54_P53_reproduction.md`

`reports/P54_input_integrity_audit.md`

---

# 四、P54-B：不同生成进度下的增量关系预测

这是本轮第一项核心实验。

P53 主要分析第8条边之后的节点对补全。

P54 需要确认：

**关系预测能力究竟在什么生成阶段开始出现？**

## B1. 固定分析位置

预先冻结以下边数位置：

- 第4条完整边提交后。
- 第6条完整边提交后。
- 第8条完整边提交后。
- 第10条完整边提交后。

如果某个晶体没有达到指定边数：

标记为不适用。

不能将其记为负样本。

如果真实数据在这些位置覆盖不足，允许补充报告连续前缀进度分析，但不能事后挑选表现最好的位置作为主要结果。

## B2. 各阶段预测任务

在当前前缀：

\[
P_t=S_{\leq t}
\]

构造已提交图：

\[
G_t=(V_t,E_t)
\]

其中：

- \(V_t\)：已经声明的节点。
- \(E_t\)：已经完整提交的周期边。
- 每条边包含端点及周期平移信息。

定义已声明节点之间的候选关系：

\[
\mathcal C_t=
\{(u,v,\mathbf n)\}
\]

只保留当前已声明节点之间、且符合官方周期图关系定义的候选。

定义尚未提交关系：

\[
\mathcal R_t^{\mathrm{missing}}
=
\mathcal R_t^{\mathrm{target}}
\setminus E_t
\]

这里必须严格区分：

1. 当前已经提交的关系。
2. 当前尚未提交但最终存在的关系。
3. 当前候选中最终不存在的关系。

如果某条关系涉及尚未声明的节点：

不能强行作为当前节点对补全标签。

必须等到相应节点已经声明后，才进入节点对预测范围。

未声明节点相关关系单独统计覆盖率。

不能把尚未可预测的关系当成负样本。

## B3. 评价指标

每个边数阶段分别计算：

- Macro Average Precision。
- Micro Average Precision。
- Macro F1。
- Micro F1。
- Recall@K。
- Precision@K。
- PR-AUC。
- Calibration。
- Exact Set Match。
- 关系候选覆盖率。

重点比较：

- B0：组成、节点数、边数和长度。
- B1：Prefix 已提交图特征。
- B2：Prefix 图特征加周期平移统计。
- B3：完整图 Oracle。

B3 仅作为上限分析，不能当作实际模型能力。

## B4. 统计分析

以晶体为独立分组。

使用 Crystal Group Bootstrap。

不同等价 SLICES 视图不能被当成独立晶体样本。

对4、6、8、10条边四个主要位置进行多重比较控制。

使用 Holm 校正或预注册的其他方法。

必须分别报告样本覆盖和预测效果。

不能仅报告 AP。

输出：

`reports/P54_incremental_relation_stage_analysis.md`

`reports/P54_incremental_relation_stage_summary.csv`

---

# 五、P54-C：早期等价序列化覆盖率专项分析

P53 的早期覆盖率只有2.59%，是当前最主要的瓶颈。

本阶段必须弄清楚这个比例为什么这么低。

## C1. 原始定义复核

首先恢复 P53 原始早期匹配定义。

逐项检查：

- 什么叫相同的已提交边。
- 是否要求相同 Token 位置。
- 是否要求相同节点编号。
- 是否要求相同边顺序。
- 是否要求相同周期标签原始整数。
- 是否使用了完整 CIF 的节点映射。
- 是否存在未完成边事件。
- 是否因为不同 Prefix 长度而无法对齐。

不能直接认为2.59%意味着其他97.41%的序列化视图不能比较。

## C2. 规范化前缀图匹配

在不修改历史判定的前提下，新增一个独立的探索性分析。

对于两个等价序列化：

\[
G(S^{(1)})\cong G(S^{(2)})
\]

分别在相同结构事件进度下提取：

\[
G_t^{(1)},G_u^{(2)}
\]

使用已认证的节点映射和周期关系规范化方法比较：

\[
\operatorname{Canonicalize}(G_t^{(1)})
=
\operatorname{Canonicalize}(G_u^{(2)})
\]

重点处理：

- 节点重新编号。
- 边顺序变化。
- 边方向反转。
- 周期平移变换。
- 未完成边记录。
- 当前节点覆盖状态。

这里允许使用完整 CIF 生成的节点映射作为离线评价对齐工具。

但必须严格区分：

**离线评价对齐可以使用 Oracle 映射，未来图关系绝不能进入模型输入。**

## C3. 覆盖率统计

分别报告：

1. 原始 Token Prefix 完全一致率。
2. 相同已提交边数量的一致率。
3. 规范化部分图一致率。
4. 节点映射后关系一致率。
5. 周期关系规范化后一致率。
6. 4、6、8、10条边阶段的覆盖率。
7. 每个晶体的有效替代视图数量。

必须明确：

规范化前缀匹配提高覆盖率，不代表模型能够直接访问未来关系。

## C4. 不允许修改原准入门

P53 原定15%早期覆盖率门槛必须保留。

本轮新增的规范化匹配是新的诊断结果。

不能通过修改定义将原来2.59%的结果直接改写为通过。

如果规范化之后覆盖率仍然低于15%，本轮 GPU Pilot 仍然不放行。

输出：

`reports/P54_early_prefix_coverage.md`

`reports/P54_canonical_prefix_matching.md`

---

# 六、P54-D：增量周期关系目标设计

这是本轮最重要的算法设计部分。

不再以完整周期图集合为唯一监督目标。

研究一个更具体的目标：

**给定已经声明的节点和已经提交的边，预测这些节点之间尚未提交的周期关系。**

## D1. 关系表示

根据 P53 已验证的周期图接口：

\[
r=(u,v,\mathbf n)
\]

其中：

- \(u,v\)：规范节点标识。
- \(\mathbf n\)：周期平移关系。

必须继续使用 P53 已验证的基底变换和边方向规范化。

不能直接将不同晶胞基底下的原始平移整数视为相同标签。

## D2. 候选关系集合

对当前已声明节点：

\[
V_t=\{v_1,\ldots,v_m\}
\]

建立合法候选节点对。

研究：

\[
\mathcal C_t=
\{(u,v,\mathbf n)\}
\]

其中 \(\mathbf n\) 的候选范围必须从 P53 官方编码和真实数据分布中确定。

不能凭空扩大周期平移标签空间。

候选生成必须满足：

- 不重复当前已提交边。
- 保留合法多重边。
- 保留不同周期平移下的不同边。
- 正确处理边方向反转。
- 正确处理自环，如果官方表示允许。
- 不遗漏真实关系。

## D3. 三种预测目标

### R1：完整未来周期边集合

\[
\mathcal R_t^{\mathrm{future}}
\]

预测所有剩余周期边。

P53 已发现235个留出晶体中没有完整精确命中。

保留为困难上限，不作为第一主目标。

### R2：已声明节点对的增量补全

\[
\mathcal R_t^{\mathrm{missing}}
\subseteq\mathcal C_t
\]

只预测当前已声明节点之间尚未提交的关系。

这是本轮重点。

### R3：周期关系组合

研究：

- 两条边的共同邻接。
- 多条边形成的局部闭合路径。
- 节点对的多周期连接。
- 已提交关系与未提交关系之间的关联。

R3 不能只使用节点数、边数或普通闭合统计。

必须证明其提供了独立的关系信息。

## D4. 置换不变损失

研究集合预测：

\[
L_{\mathrm{set}}
=
D(
\hat{\mathcal R}_t,
\mathcal R_t^{\mathrm{missing}}
)
\]

候选方法：

- Multi-label Binary Cross Entropy。
- Set Prediction。
- Bipartite Matching。
- Permutation-invariant Loss。

必须比较各自的计算成本和标签歧义。

对于固定候选关系集合，普通 Multi-label BCE 可以作为简单强基线。

不能一开始就使用复杂 Hungarian Matching。

只有当预测槽位存在无序对应关系时，才需要进一步研究匹配损失。

## D5. 关键限制

不能将该任务退化为：

- 普通 U/V Pointer 分类。
- 当前边三元组分类。
- P35 结构化输出头的简单扩展。
- P19 合法端点归一化。
- P18 Graph Bias。

必须明确说明 PGRJP 的独立目标：

**对多个已声明节点之间尚未提交的周期边关系进行联合补全，并保持节点置换、边顺序和周期坐标变换下的等价性。**

输出：

`reports/P54_incremental_relation_objective.md`

`reports/P54_relation_candidate_space.md`

`reports/P54_relation_loss_comparison.md`

---

# 七、P54-E：独立信息量与强基线验证

本阶段不能仅依靠 P53 的第8条边 Macro AP 提升决定 GPU Pilot。

必须进一步控制简单特征。

## E1. 基础基线

建立：

B0：随机关系预测。

B1：节点对频率。

B2：元素组成和节点规模。

B3：节点度数与已提交边数。

B4：Prefix 图结构特征。

B5：Prefix 图结构加周期平移关系。

B6：完整图 Oracle。

B6 仅作为分析上限。

## E2. 额外控制变量

至少控制：

- 元素组成。
- 节点数量。
- 已提交边数。
- 序列长度。
- 晶系。
- 结构规模。
- 当前节点度数分布。

重点判断：

图关系特征是否仅仅在识别晶体大小、节点度数和组成。

## E3. 分组验证

使用固定 Crystal Group 划分。

不能让同一晶体的多个等价序列化视图跨训练和验证集。

主要分析采用 Grouped Cross-validation。

报告：

- Macro AP。
- Micro AP。
- Macro F1。
- Exact Set Match。
- PR-AUC。
- Calibration。
- Partial R²。
- Crystal-level Bootstrap CI。
- Permutation Test。

## E4. 主要研究问题

1. 当前图关系是否能够预测未提交关系？
2. 周期平移是否提供超越普通连接关系的信息？
3. 当前 Prefix 图状态是否超越节点度数和边数？
4. 预测关系的收益是否集中在后期？
5. 是否存在跨晶体稳定的预测信号？

如果增量关系特征在控制简单统计后没有独立收益，停止当前方向。

输出：

`reports/P54_independent_information_analysis.md`

---

# 八、P54-F：与 P35 Pointer Head 的机制区别

这一项必须单独完成。

P35 已经证明简单 Pointer 输出头明显弱于原始词表分类头。

P54 不能重新发明一个类似的输出头。

建立明确对照：

| 对比 | P35 | P54 候选 |
|---|---|---|
| 预测对象 | 当前单条边的端点及周期标签 | 多条未提交周期关系 |
| 预测范围 | 当前结构事件 | 当前已声明节点之间的增量关系 |
| 监督形式 | 分解式分类 | 关系集合联合补全 |
| 节点编号 | 原始引用空间 | 规范映射后的节点空间 |
| 边顺序 | 序列化顺序 | 置换不变 |
| 周期平移 | 当前边标签 | 多条关系的周期集合 |
| 推理路径 | 替换输出参数化 | 原始 LM Head 保持不变 |

以上是候选机制区别，必须用真实实现验证。

不能因为表格写法不同就认定具有独立创新。

重点回答：

1. P54 是否只是把 P35 的多个边预测组合起来？
2. P54 的集合损失是否具有真正的置换不变性？
3. P54 是否利用了跨等价序列化的一致性？
4. P54 是否能够预测多个尚未提交关系？
5. P54 是否保持原始自回归输出头？
6. P54 是否具有不同于 Graph Completion 的独立技术贡献？

如果本质上属于已有 Graph Completion 方法迁移，应准确定位为领域算法适配。

输出：

`reports/P54_P35_mechanism_difference.md`

`reports/P54_novelty_audit.md`

---

# 九、P54-G：因果性与标签隔离复核

继续使用 P53 已验证的 Prefix Parser。

定义：

\[
G_t=\operatorname{Parse}(S_{\leq t})
\]

当前模型输入只允许包含：

- 当前 Token Prefix。
- 已声明节点。
- 已提交完整边。
- 已确定周期标签。
- 当前可计算图状态。

未来关系集合只允许作为训练标签。

\[
\mathcal R_t^{\mathrm{future}}
\]

禁止将未来关系标签进入：

- Prefix Encoder。
- Node Memory。
- Attention K/V。
- 当前图状态。
- 候选关系构造的输入侧。
- 模型当前隐藏状态。

必须再次进行：

1. 后缀替换。
2. 后缀截断。
3. 后缀随机化。
4. 未完成边扰动。
5. EOS 扰动。
6. Padding 扰动。

要求当前 Prefix 特征和关系输入保持不变。

如果使用完整 CIF 生成离线标签，必须将其与模型输入分开保存。

输出：

`reports/P54_causal_audit.md`

`reports/P54_label_input_separation.md`

---

# 十、P54-H：下一阶段最小网络设计

只有 CPU 验证通过，才允许形成 GPU Pilot 方案。

候选结构：

```text
                    SLICES Prefix
                          |
                          v
                 MatterGPT Transformer
                          |
                          v
                     Hidden State
                          |
               +----------+----------+
               |                     |
               v                     v
         Original LM Head       Relation Predictor
               |                     |
               v                     v
          Next Token Loss      Incremental Relation Loss
               |                     |
               +----------+----------+
                          |
                          v
                    Joint Training
```

候选训练目标：

\[
L=
L_{\mathrm{NTP}}
+
\lambda_{\mathrm{rel}}L_{\mathrm{incremental}}
\]

但 P54 不确定 \(\lambda_{\mathrm{rel}}\)。

不进行 Loss 权重搜索。

只设计最小可行结构。

优先：

- 复用 MatterGPT Backbone。
- 复用原始 LM Head。
- 新增轻量 Relation Predictor。
- 训练时使用未来关系标签。
- 推理时关闭 Relation Predictor。
- 保留原始 C0/C2 解码路径。

如果无法设计真正置换不变且因果正确的关系目标，不允许进入 GPU。

输出：

`reports/P54_minimal_architecture.md`

---

# 十一、P54-I：GPU Pilot 准入门槛

本阶段不使用 GPU。

但必须冻结 P55 的准入标准。

## GO

必须同时满足：

1. 关系标签能够可靠提取。
2. 节点映射和周期变换正确。
3. 因果性通过。
4. 原有15%早期覆盖率门槛通过。
5. 第4、6、8、10条边的关系预测结果具有可解释性。
6. R2 相对简单统计基线具有独立预测增量。
7. R3 或周期平移关系能够提供额外信息。
8. 关系预测目标不是 P35 Pointer 的简单多标签改写。
9. 关系损失具有可实现的置换不变形式。
10. 有足够的训练和验证晶体组。
11. 训练计算成本可接受。

GO 只允许进入单 Seed GPU Pilot。

不代表算法创新成立。

## CONDITIONAL GO

如果：

- 第8条边之后关系预测确实有效。
- 因果性通过。
- 等价图关系映射可靠。
- 但早期覆盖率仍然不足。

只允许研究更明确的后期增量关系监督。

必须重新定义适用场景并重新预注册。

不能降低原15%门槛。

不能把后期关系预测结果冒充早期生成能力。

## STOP

如果：

- R2 收益主要来自节点数量和度数。
- R3 无独立信息。
- 周期关系不能跨序列化一致。
- 早期覆盖率仍然不足。
- 与 P35 Pointer 实质重复。
- 置换不变损失不可行。
- 出现未来信息泄漏。

停止当前 PGRJP 方案。

---

# 十二、P54-J：执行环境与资源纪律

服务器：

`compute-2`

本轮严格 CPU Only。

GPU 使用目标：

**0 GPU·h。**

不得：

- CUDA。
- GPU Forward。
- GPU Backward。
- GPU Inference。
- 完整 MatterGPT 训练。
- 新结构生成。
- DFT。

允许：

- Python。
- PyTorch CPU。
- NumPy。
- SciPy。
- Pandas。
- NetworkX。
- pymatgen。
- SLICES 官方 Parser。
- StructureMatcher。
- 轻量 CPU 分类器。
- Grouped Cross-validation。

开始前：

```bash
nvidia-smi
lscpu
free -h
df -h
```

不得影响其他训练任务。

P14—P53 全部历史文件只读。

新建目录：

`experiments/P54_incremental_periodic_relation/`

所有输出进入 P54。

不能覆盖 P53 派生结果。

---

# 十三、P54-K：交付物

建立：

`experiments/P54_incremental_periodic_relation/`

生成：

1. `reports/P54_P53_reproduction.md`
2. `reports/P54_input_integrity_audit.md`
3. `reports/P54_incremental_relation_stage_analysis.md`
4. `reports/P54_incremental_relation_stage_summary.csv`
5. `reports/P54_early_prefix_coverage.md`
6. `reports/P54_canonical_prefix_matching.md`
7. `reports/P54_incremental_relation_objective.md`
8. `reports/P54_relation_candidate_space.md`
9. `reports/P54_relation_loss_comparison.md`
10. `reports/P54_independent_information_analysis.md`
11. `reports/P54_P35_mechanism_difference.md`
12. `reports/P54_causal_audit.md`
13. `reports/P54_label_input_separation.md`
14. `reports/P54_novelty_audit.md`
15. `reports/P54_minimal_architecture.md`
16. `reports/P54_preregistered_gpu_gate.md`
17. `reports/P54_decision.md`
18. `reports/P54_experiment_summary.csv`

保存：

- P53 脚本复现记录。
- P53 输入 SHA256。
- 周期图关系三元组。
- 节点映射。
- Prefix State。
- 增量关系候选。
- Future Relation Target。
- 不同边数阶段的数据清单。
- 等价前缀匹配结果。
- CPU 探针预测结果。
- Grouped CV 结果。
- Crystal-level Bootstrap。
- Permutation Test。
- 统计脚本。
- 所有输入输出 SHA256。

---

# 十四、最终必须回答的问题

1. P53 的 R2 AP 收益能否在多个边数阶段复现？
2. 关系预测从第几条边开始出现稳定信息？
3. 第8条边后的收益是否依赖特定晶体？
4. 早期覆盖率为什么只有2.59%？
5. 规范化部分图匹配能否提高覆盖率？
6. 不同等价序列化是否能得到相同的增量关系目标？
7. 未来节点尚未声明时如何处理其关系？
8. 未提交边关系能否形成可靠监督？
9. 周期平移是否提供超越普通连接关系的信息？
10. R2 是否超越节点度数和边数基线？
11. R3 是否提供额外关系信息？
12. 关系集合预测是否需要 Hungarian Matching？
13. 简单 Multi-label BCE 是否已经足够？
14. 是否与 P35 Pointer Head 实质不同？
15. 是否与 P18、P19、P20 机制重复？
16. 是否存在未来信息泄漏？
17. 是否通过原15%早期覆盖门槛？
18. 是否允许进入 P55 GPU Pilot？
19. 是否具备独立算法创新潜力？
20. 如果失败，下一条 MTP 算法路线是什么？

---

# 十五、严格执行纪律

1. P14—P53 历史文件全部只读。
2. 不覆盖 P53 派生结果。
3. 不修改原始数据划分。
4. 不修改 C0。
5. 不修改 C2。
6. 不修改 Tokenizer。
7. 不启动 GPU。
8. 不训练完整 Transformer。
9. 不生成新 SLICES。
10. 不开展 DFT。
11. 不扩大材料数据库。
12. 不使用未经认证的旧 Alex 数据。
13. 不使用未来图关系作为当前模型输入。
14. 不使用最终 CIF 作为 Prefix Encoder 输入。
15. 不把尚未声明节点的关系当作负样本。
16. 不把原始周期平移整数直接跨基底比较。
17. 不把序列化字符串相同当作图关系等价。
18. 不把完整图 Oracle 当成模型预测结果。
19. 不将节点数、边数和组成统计包装成周期图关系创新。
20. 不简单重复 P35 Pointer Head。
21. 不简单重复 P18 Graph Bias。
22. 不简单重复 P20 Contrastive Learning。
23. 不降低 P53 预注册的15%覆盖率门槛。
24. 不因为第8条边表现好而只保留第8条边结果。
25. 不把 CPU Probe 当作完整模型训练。
26. 不把关系预测 AP 改善直接等同于生成收益。
27. 不为了寻找第二个创新点强行 GO。
28. 所有失败和歧义样本完整归档。
29. 所有输入和输出 SHA256 可复核。

---

# 十六、最终研究目标

当前第一核心算法候选：

**SLICES 动态端点引用与闭合预算约束解码。**

标准 K=2 MTP：

保留为已有三 Seed 局部生成收益的训练方法。

第二核心算法尚未确定。

P54 希望研究：

**面向 SLICES 的增量周期图关系联合预测，让 Transformer 在学习 Token 自回归生成的同时，学习当前已声明节点之间尚未提交的周期图关系。**

本阶段必须先证明：

- 关系监督覆盖足够。
- 等价序列化目标一致。
- 周期图关系有独立信息。
- 因果边界正确。
- 与已有 Pointer 预测机制有实质区别。

只有这些条件通过，才进入 P55 单 Seed GPU Pilot。

如果早期覆盖率仍然不足，允许将研究范围收窄为后期增量关系补全，但必须重新明确适用范围，不能声称改善完整序列的早期生成。

**现在开始执行 P54，首先复现 P53 的三个 CPU 后续脚本，再完成不同边数阶段的增量关系分析。不要启动 GPU。**