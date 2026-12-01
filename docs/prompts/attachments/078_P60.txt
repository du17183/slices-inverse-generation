# P60：GenMol / MDLM 复现与结构感知离散扩散生成
# Structure-aware Discrete Diffusion Refinement for SLICES

## 一、研究目标

项目目录：

`@PROJECT_ROOT@`

毕业论文：

《基于深度学习的材料逆向生成》

计算机研究方向：

- Discrete Diffusion Models。
- Masked Diffusion Language Models。
- Bidirectional Transformer。
- Structured Sequence Generation。
- Iterative Refinement。
- Fragment Remasking。
- Conditional Generation。

当前第一核心算法候选：

**C2：动态端点引用与闭合预算约束解码。**

已有训练方法：

**标准 K=2 Parallel MTP。**

第二核心算法尚未确定。

本阶段研究：

**Structure-aware Discrete Diffusion Refinement（SDDR，结构感知离散扩散精修生成）。**

核心思想：

1. 使用 MatterGPT + C2 生成初始 SLICES。
2. 使用结构事件解析器识别节点声明、边端点和周期标签。
3. 选择部分完整结构事件进行遮蔽。
4. 使用双向离散扩散模型重新生成被遮蔽的部分。
5. 保持未遮蔽结构事件不变。
6. 通过多轮局部重新生成探索新的周期图结构。
7. 经过 SLICES 合法性验证、CIF 重构和结构去重，获得合理且新颖的晶体结构。

主要研究问题：

**能否通过结构依赖感知的离散扩散重新生成，在相同推理计算预算下，缓解 C2 约束解码造成的结构多样性损失，并增加训练集外合理唯一结构？**

本阶段允许复现成熟开源算法，再针对 SLICES 进行合理修改。

不要求从零发明全新的扩散理论。

但必须通过强基线和消融证明新增机制具有独立收益。

---

# 二、为什么重新研究去噪生成？

首先读取以下历史实验：

- P20：多视图对比学习。
- P27：普通自监督预训练。
- P30：C2 约束解码。
- P31：DPP。
- P32：DBS。
- P34：MAP-Elites。
- P39：EOS 分支。
- P43：结构事件表示。
- P44：完整事件去噪预训练。
- P46：K=2 MTP。
- P54：周期图关系预测。
- P57：GA-SRM。
- P58：自适应计算分配。
- P59：拓扑条件几何流。

## 2.1 P30 的核心问题

P30 中：

- C0 合理唯一结构：83/300。
- C2 合理唯一结构：246/300。
- C2 显著提高了结构产出。
- 但 C2 几何平均距离只有 C0 的77.7%。
- 几何多样性护栏未通过。

本阶段重点解决这一已经存在的研究问题。

## 2.2 与 P44 的区别

P44 完整事件去噪已判定 STOP。

但 P44 的研究是：

先训练去噪恢复任务，再迁移到因果 Transformer 自回归生成。

本阶段不同：

| 研究内容 | P44 | P60 |
|---|---|---|
| 去噪模型 | 因果 Transformer | 双向扩散 Transformer |
| 去噪作用 | 辅助预训练 | 直接生成 |
| 推理方式 | 从左到右生成 | 多轮遮蔽恢复 |
| 已生成结构 | 通常不可修改 | 可以局部重新生成 |
| 研究目标 | 改善原始 GPT | 改善结构探索能力 |

P60 不要求去噪学习能力迁移到原始自回归模型。

而是直接使用扩散模型完成推理阶段的结构修改。

不能因为 P44 失败就直接否定本阶段。

也不能因为 P44 的恢复能力较好就预先认定 P60 有效。

## 2.3 与 P59 的区别

P59 研究固定周期图下的连续几何流，已经 STOP。

P60 直接在离散 SLICES Token 空间进行局部重新生成：

- 不需要 SLI2Cry 与参考 CIF 的严格原子配对。
- 不需要学习连续晶格流。
- 不需要解决晶胞基底之间的几何插值。
- 不需要新增 DFT 标签。

允许被遮蔽边事件发生变化，因此本阶段不要求完整原始周期图保持不变。

只要求未遮蔽事件保持不变，最终新周期图满足冻结的结构合法性标准。

输出：

`reports/P60_historical_mechanism_audit.md`

---

# 三、P60-A：复现成熟离散扩散算法

首先实际核查以下论文和官方代码。

## A1. MDLM

论文：

Simple and Effective Masked Diffusion Language Models。

NeurIPS 2024。

论文入口：

https://arxiv.org/abs/2406.07524

官方 GitHub：

https://github.com/kuleshov-group/mdlm

重点阅读：

- Masked Discrete Diffusion。
- Forward Corruption Process。
- Absorbing Mask State。
- Noise Schedule。
- Reverse Denoising。
- SUBS Parameterization。
- Diffusion Training Objective。
- Sampling Algorithm。
- Transformer Backbone。
- Attention Mask。
- Sequence Length。
- EOS。
- Padding。
- 条件生成接口。

必须从真实源码定位这些模块。

不能只根据论文摘要自行编写一个普通 Masked Language Model，再称为 MDLM。

必须区分：

- 普通随机 Mask Prediction。
- BERT MLM。
- Masked Discrete Diffusion。
- MDLM 的训练目标和反向采样过程。

## A2. GenMol

论文：

GenMol: A Drug Discovery Generalist with Discrete Diffusion。

ICML 2025。

论文入口：

https://proceedings.mlr.press/v267/lee25o.html

官方 GitHub：

https://github.com/NVIDIA-BioNeMo/genmol

重点核查：

- SAFE 分子表示。
- Discrete Diffusion。
- Fragment Remasking。
- Fragment-constrained Generation。
- Iterative Molecular Editing。
- Sampling Schedule。
- 结构优化任务。
- 原始训练代码。
- 自定义数据集接口。
- 模型权重。

特别研究：

GenMol 如何选择重新遮蔽的分子片段。

如何保持未修改片段。

如何恢复新的结构。

如何控制修改比例。

如何进行多轮重新生成。

必须核实 GenMol 的真实扩散目标与 MDLM 的关系。

不能默认二者采用完全相同的训练和采样公式。

## A3. Block Diffusion

论文：

Block Diffusion: Interpolating Between Autoregressive and Diffusion Language Models。

ICLR 2025。

官方 GitHub：

https://github.com/kuleshov-group/bd3lms

本阶段只作为备选调研。

重点研究：

- Block 内部扩散。
- Block 之间自回归。
- 可变长度生成。
- KV Cache。
- Event-level Block。

暂不训练 Block Diffusion。

## A4. 其他相关工作

检索：

- Discrete Diffusion for Molecular Generation。
- Graph Diffusion。
- Masked Generative Modeling。
- Diffusion Language Model Inpainting。
- Fragment-based Molecular Generation。
- Grammar-constrained Diffusion。
- Structure-constrained Discrete Diffusion。
- Event-level Masked Generation。

重点寻找是否已有：

**根据图结构依赖选择多个相关结构事件进行联合重新遮蔽的扩散生成方法。**

记录：

- 论文名称。
- 作者。
- 年份。
- 正式论文链接。
- GitHub。
- Commit Hash。
- 许可证。
- 训练代码。
- 采样代码。
- 权重可用性。
- 可以直接复用的模块。

如果官方仓库不可访问，明确标记未核实。

不编造来源。

输出：

`reports/P60_mdlm_source_audit.md`

`reports/P60_genmol_source_audit.md`

`reports/P60_related_work_audit.md`

---

# 四、P60-B：现有数据与事件表示

## B1. 使用已有数据

优先使用 P26/P27/P43 已审计的数据：

| 数据 | 历史规模 |
|---|---:|
| 无标签 SLICES 语料 | 24,668 |
| 额外 MP-20 结构组 | 22,821 |
| 形成能工程训练结构 | 1,847 |
| 监督训练和验证来源序列 | 2,141 |

实际数量、包含关系和划分以原始 Manifest 为准。

不得重复计数。

不使用未经认证的旧 Alex 数据。

不新增 DFT 数据。

## B2. 数据隔离

保持 Crystal Group 隔离。

所有同一晶体的等价 SLICES 序列化必须进入同一数据划分。

检查：

- 训练集。
- 无标签预训练集。
- 验证集。
- 历史测试集。
- 当前生成评价请求。

禁止将验证或测试晶体通过另一种序列化重新放入无标签训练语料。

新颖性评价必须尽可能包含扩散模型实际接触过的全部结构，而不只是1,847条监督训练结构。

如果部分外部预训练结构无法完成结构匹配，明确报告新颖性评价覆盖范围。

## B3. 结构事件解析

复用 P43 已通过无损回环的 Event Parser。

事件包括：

- 节点声明。
- 完整边事件。
- 第一端点 U。
- 第二端点 V。
- 周期平移标签。
- EOS。

真实事件定义以 P43 源码为准。

不能假定所有边事件固定为三个 Token。

必须保存：

- Event ID。
- Event Type。
- Start Token。
- End Token。
- Node Reference。
- Periodic Label。
- Original Token IDs。

## B4. 扩散专用 MASK Token

原始 MatterGPT Tokenizer 和 Vocabulary 保持只读。

如果离散扩散模型需要新增 MASK Token：

允许在独立扩散模型中建立兼容的扩展词表。

必须保证：

- 原有 SLICES Token ID 不变。
- MASK 不会进入最终 SLICES。
- Padding 与 MASK 严格区分。
- EOS 正确处理。
- 不修改原始 MatterGPT 词表。

GenMol 的 SAFE 预训练权重不能直接当作 SLICES 可用权重。

优先复用其训练与采样机制，而非不兼容的分子模型参数。

输出：

`reports/P60_dataset_audit.md`

`reports/P60_event_representation.md`

`reports/P60_tokenizer_compatibility.md`

---

# 五、P60-C：标准 MDLM 的最小实现

这是第一项 GPU 训练任务。

先复现成熟算法，不提前引入自定义结构依赖机制。

## C1. 原始模型

建立一个小型双向 Diffusion Transformer。

优先复用 MDLM 官方：

- Backbone。
- Noise Schedule。
- Loss。
- Masking Process。
- Reverse Sampler。

模型规模根据实际数据和资源确定。

可以参考 MatterGPT 的 Hidden Dimension 和层数，但不能假定其原始因果权重可以直接迁移到双向模型。

如果使用 MatterGPT 初始化，必须建立同初始化的公平对照，并明确 Attention 机制发生了什么变化。

第一版只选择一种初始化方案。

## C2. Forward Corruption

设原始 SLICES 为：

\[
S_0=(s_1,\ldots,s_T)
\]

通过离散遮蔽过程构造：

\[
S_t\sim q_t(S_t|S_0)
\]

其中部分 Token 被替换为 MASK。

具体遮蔽概率和时间调度完全依据 MDLM 原始论文与代码。

## C3. Reverse Denoising

模型学习：

\[
p_\theta(S_0|S_t,t,c)
\]

其中：

- \(S_t\)：带 MASK 的结构序列。
- \(t\)：扩散时间。
- \(c\)：可用属性条件。
- \(S_0\)：完整监督目标。

损失必须使用 MDLM 实际训练公式。

不能简单用普通交叉熵替代全部扩散目标。

## C4. 条件生成

优先使用无标签语料学习 SLICES 结构分布。

无标签阶段不允许伪造形成能。

如果采用后续条件微调：

- 使用 P26 已审计监督数据。
- 使用真实可追溯的目标属性。
- 三个扩散对照采用相同条件微调预算。
- 推理时使用生成请求指定的目标条件。

必须比较无标签训练与条件微调带来的实际成本。

## C5. 推理

优先实现固定长度局部 Inpainting。

给定一个已有 SLICES：

- 保留未遮蔽 Token。
- 对遮蔽位置执行多轮扩散恢复。
- 最终输出完整 SLICES。

本轮不强行支持：

- 节点数量变化。
- 任意序列长度变化。
- 插入额外边事件。
- 删除任意边事件。

这些需要额外长度建模，暂不纳入第一版。

输出：

`reports/P60_mdlm_implementation.md`

`reports/P60_diffusion_objective.md`

---

# 六、P60-D：结构事件级重新遮蔽

这是本阶段第一个 SLICES 适配方向。

## D1. 标准随机 Token 遮蔽

从初始 SLICES 中随机选择部分 Token 进行遮蔽。

作为标准 MDLM 基线。

记录：

- 被遮蔽 Token 数量。
- 遮蔽位置。
- 遮蔽比例。
- 扩散时间。
- 去噪步数。

## D2. 普通完整事件遮蔽

通过 Event Parser 识别完整边事件。

随机选择若干完整事件进行遮蔽。

例如：

```text
原始结构：

Node declarations
Edge A
Edge B
Edge C
Edge D
EOS
```

遮蔽后：

```text
Node declarations
Edge A
[MASK EVENT B]
Edge C
[MASK EVENT D]
EOS
```

通过离散扩散重新生成事件 B 和事件 D。

注意：

MASK EVENT 只是概念示意。

实际实现必须使用真实 Token Span。

不能增加一个未经训练的 Event MASK Token，然后假设它能够恢复任意长度事件。

## D3. 固定长度编辑合同

第一版必须确保：

- 节点声明不变。
- 元素组成不变。
- 节点编号空间不变。
- 未遮蔽边事件逐 Token 不变。
- 被遮蔽事件保持预定槽位长度。
- EOS 位置保持。
- 最终不存在 MASK。

如果真实 SLICES 的合法事件长度不固定，需要确定哪些事件可以安全进行固定长度重生成。

无法支持的样本必须保留在覆盖率统计中。

不能静默删除。

## D4. 训练与推理的区别

第一轮优先使用同一个标准 MDLM Checkpoint，分别测试：

- 随机 Token Remasking。
- 完整事件 Remasking。
- 依赖感知事件 Remasking。

这样可以直接比较不同编辑策略，而不增加不同模型训练造成的混杂因素。

如果标准 MDLM 对整事件遮蔽存在明显分布偏移，再考虑独立的事件遮蔽训练对照。

但必须预注册，并明确相关遮蔽过程是否改变了标准 MDLM 的概率模型和训练目标。

不能在改变前向腐蚀分布后仍声称完全复现原始 MDLM。

输出：

`reports/P60_event_remasking_design.md`

`reports/P60_fixed_length_editing_contract.md`

---

# 七、P60-E：依赖感知事件重新遮蔽

这是本阶段潜在的独立算法创新。

英文：

**Dependency-aware Event Remasking（DER）。**

## E1. 研究动机

普通事件遮蔽随机选择完整边事件。

但是 SLICES 中不同边事件并不是独立的。

例如：

- 多条边可能共享同一个节点。
- 同一节点对可能具有多个周期连接。
- 局部连接关系可能涉及多个相关事件。

因此，重新生成结构时，联合修改存在依赖关系的事件，可能比随机选择互不相关的事件更合理。

这只是待验证假设。

## E2. 构建事件依赖图

设结构事件集合：

\[
\mathcal E=\{e_1,e_2,\ldots,e_K\}
\]

构建事件依赖图：

\[
G_E=(\mathcal E,\mathcal A)
\]

其中事件之间的候选连接依据：

- 是否共享已知节点。
- 是否属于同一节点对的多重周期边。
- 是否具有实际可解析的局部连接关系。

第一版只选择一种简单依赖定义。

优先：

**两个完整边事件共享至少一个节点。**

不要同时加入度数、周期路径、图谱距离、能量、复杂拓扑分数等大量变量。

## E3. 依赖感知遮蔽

随机选择一个种子边事件。

然后沿事件依赖图选择其他关联事件。

形成遮蔽集合：

\[
M_{\mathrm{dep}}
=
\operatorname{SelectConnectedEvents}(G_E,k)
\]

其中 \(k\) 是预先冻结的事件遮蔽数量。

重新生成：

\[
S'=\operatorname{Denoise}(S,M_{\mathrm{dep}},c)
\]

研究：

在遮蔽事件数相同的情况下，选择具有结构依赖的事件，是否能够提高新的合理结构产出和几何多样性。

## E4. 防止结构信息泄漏

推理时允许使用待编辑的初始 SLICES 选择遮蔽位置。

因为初始结构已经生成，是合法可用信息。

但是遮蔽后：

- 不向模型提供被遮蔽事件的真实 Token。
- 不向模型提供被遮蔽边的真实端点作为隐藏条件。
- 不将原始被遮蔽边直接输入辅助 Graph Encoder。
- 不使用参考 CIF 决定正确修改结果。
- 不使用最终重构质量选择遮蔽集合。

如果未来将完整事件依赖用于训练遮蔽策略，需要额外检查 Mask Pattern 是否泄漏被遮蔽目标。

## E5. 与普通事件遮蔽的公平比较

DER 和随机事件 Remasking 必须匹配：

- 遮蔽事件数量。
- 遮蔽 Token 总数量。
- 遮蔽比例。
- 去噪步数。
- 重新生成轮数。
- 初始结构。
- 模型权重。
- Sampling Seed。
- 总推理预算。

增加一个匹配对照：

在相似节点度数、事件长度和位置范围内随机选择事件，但不要求事件之间具有连接关系。

用于排除：

DER 只是倾向于遮蔽某些高频事件或高度数节点。

## E6. 与 P54 的区别

P54 是因果 Prefix 下的未来图关系预测。

DER 是完整初始结构上的局部生成编辑。

允许访问所有未被遮蔽的结构事件。

因此不需要 P54 所要求的不同等价序列化早期 Prefix 对齐。

但不能将 P54 的弱基线图关系预测收益作为 DER 有效的证据。

输出：

`reports/P60_dependency_aware_remasking.md`

`reports/P60_dependency_control_design.md`

---

# 八、P60-F：合法性和 C2 兼容性

这是本阶段的工程硬门槛。

## F1. 原始 C2 的限制

C2 是从左到右的增量约束解码。

离散扩散可以同时恢复多个非连续位置。

因此不能直接把原始 C2 Mask 应用于任意带 MASK 的序列。

禁止：

- 将 MASK 当作已经提交的普通 Token。
- 使用未恢复的未来端点推断当前合法集合。
- 让原始 Parser 提前读取未知位置。
- 将完整结构合法性冒充增量因果合法性。

## F2. 第一版处理

本轮优先采用：

1. MatterGPT + C2 生成初始结构。
2. 离散扩散局部编辑。
3. 检查最终序列是否完全恢复。
4. 重新从头执行冻结 Parser 和完整 C2 合法性回放。
5. 执行 CIF 重构。
6. 执行合理性和去重评价。

不修改原始 C2。

不能假定扩散过程自动保证合法。

## F3. 硬保留检查

对所有未遮蔽位置：

\[
S'_j=S_j,\quad j\notin M
\]

必须逐 Token 验证。

如果未遮蔽 Token 发生变化：

该编辑记为合同失败。

## F4. 失败处理

如果编辑候选：

- 无法恢复全部 MASK。
- 无法解析。
- 违反冻结合法性规则。
- 无法重构。
- 产生不合理结构。

必须记录失败。

允许实际部署策略保留原始 C2 候选作为回退。

但是：

- 不能把回退的原始候选计为扩散成功。
- 原始结构只能计算一次唯一性。
- 失败编辑的计算成本必须计入。
- 原始和编辑候选的总产出必须使用相同集合级去重。

## F5. 不提前开发复杂约束扩散

如果普通扩散生成存在大量非法输出，先评估失败类型。

不能在同一轮同时加入：

- 复杂 Grammar Diffusion。
- 新的 C2。
- 图约束投影。
- 强化学习。
- 属性引导。
- 多种重新遮蔽规则。

后续是否开发约束扩散由本轮证据决定。

输出：

`reports/P60_diffusion_c2_compatibility.md`

`reports/P60_editing_correctness.md`

---

# 九、P60-G：正式实验矩阵

建立以下实验臂。

| 编号 | 方法 | 研究目的 |
|---|---|---|
| B0 | 原始 MatterGPT + C2 | 基础结构产出 |
| B1 | C2 等预算独立重新采样 | 排除额外计算收益 |
| B2 | 自回归局部续写 | 排除普通重新生成收益 |
| B3 | MDLM 随机 Token Remasking | 标准扩散对照 |
| B4 | GenMol 风格完整事件 Remasking | 结构化编辑对照 |
| B5 | 依赖感知事件 Remasking | 核心改进 |
| B6 | 事件长度、度数匹配的随机 Remasking | 排除结构选择偏差 |

## G1. B0/B1

使用冻结 MatterGPT。

优先使用 P46 K=2 Checkpoint。

同时保留冻结原始 MatterGPT 作为参考，避免只选择一个相对较弱的 C2 基线。

B1 必须在相同属性条件下进行独立 C2 采样。

它不使用原始结构的局部编辑机制。

B1 是本轮最重要的实际部署对照。

必须回答：

与其花时间训练和运行扩散模型，直接用 C2 多生成一些结构是否更好？

## G2. B2

从初始 SLICES 的某个合法 Prefix 开始重新续写。

尽可能匹配待修改 Token 数量和计算预算。

注意：

普通自回归续写无法像双向扩散一样保留任意后缀。

因此 B2 是实际可用的局部生成对照，不是完全相同条件信息的 Inpainting 对照。

不得混淆这一点。

如果预算允许，可以额外复用 P44 的因果去噪模型，构造能够访问未遮蔽上下文的恢复对照。

但必须明确其训练目标和数据是否兼容。

## G3. B3—B6

优先共享同一个标准 MDLM Checkpoint。

只改变 Remasking Policy。

这样能够直接验证：

- 完整事件遮蔽是否优于随机 Token 遮蔽。
- 依赖感知选择是否优于随机完整事件选择。
- 收益是否只是来自节点度数或遮蔽位置差异。

如果这些比较没有收益，不直接启动新的扩散架构训练。

---

# 十、P60-H：训练方案

本阶段不再仅凭冻结 Backbone CPU Probe 决定算法是否有效。

工程正确性通过后，必须执行预算内的端到端训练。

## H1. 单训练 Seed

使用 Seed 42 作为开发 Pilot。

不提前启动三个训练 Seed。

## H2. 训练数据

优先使用 P26/P27 的无标签 SLICES 语料。

根据官方 MDLM 实际实现建立训练集。

验证集使用已经隔离的 Crystal Group。

如需条件微调，使用 P26 的工程监督训练结构。

## H3. 训练预算

先进行短时 Benchmark，测量：

- 单步训练时间。
- GPU 显存。
- 有效 Token/s。
- Attention 开销。
- Diffusion Loss 数值稳定性。

再冻结：

- 模型参数量。
- Batch Size。
- Gradient Accumulation。
- Optimizer。
- Learning Rate。
- Noise Schedule。
- 总更新步数。
- 原始 Token 曝光。
- 条件微调预算。

不能仅训练几十步便认定离散扩散无效。

训练应达到合理的验证收敛状态，或者达到预先冻结的最大预算。

## H4. 训练记录

至少保存：

- 0%。
- 25%。
- 50%。
- 75%。
- 100%。

记录：

- Diffusion Loss。
- Validation Diffusion Loss。
- Mask Recovery Accuracy。
- 完整事件恢复准确率。
- 不同噪声水平的恢复率。
- 梯度范数。
- 峰值显存。
- 实际 GPU Hours。

Checkpoint 选择仅使用验证集。

不得根据最终生成测试结果挑选权重。

## H5. 禁止错误归因

扩散恢复准确率更高，不等于生成结构更好。

必须完成：

C2 初始结构 → 扩散局部编辑 → SLICES 合法性 → CIF 重构 → 结构评价。

输出：

`reports/P60_training_configuration.md`

`reports/P60_training_results.md`

`reports/P60_diffusion_convergence.md`

---

# 十一、P60-I：生成实验设计

## I1. 初始结构来源

优先使用冻结 MatterGPT + C2 生成新的统一初始请求。

历史生成结构可以用于开发阶段调试。

最终确认请求应使用独立的新 Sampling Seed。

所有初始请求必须在看到生成质量之前冻结。

禁止只选择：

- 特别容易重构的结构。
- 形成能接近目标的结构。
- 已知能够被扩散模型修复的结构。

初始生成失败必须进入端到端统计。

## I2. 初始模型

优先使用 P46 Seed42 K=2 Checkpoint。

本轮使用一个冻结初始模型和一个扩散训练 Seed，作为开发实验。

如果结果通过，再在三个独立模型 Seed 上验证。

## I3. 请求数量

每个主要实验臂目标：

500 条配对初始请求。

资源受限时最低300条。

32条工程冒烟不计入正式结果。

开发阶段和最终确认阶段使用不同请求清单。

不得根据中间生成结果选择性增加 B5 的样本数量。

## I4. 修改比例

优先冻结一个中等编辑强度。

例如：

遮蔽20%的可编辑完整边事件。

具体比例根据实际事件数量和 MDLM 官方采样协议，在读取正式生成结果前确定。

可以在开发集分析少量固定比例，但最终测试只使用预先选定的配置。

禁止在测试集上寻找最佳遮蔽比例。

## I5. 去噪步数

优先参考 MDLM/GenMol 原始采样器。

可以设置有限的成本曲线：

- 8 步。
- 16 步。
- 32 步。

这些只是建议起点。

实际步数必须依据官方采样器和模型能力冻结。

所有 Remasking 方法在主要比较中使用相同去噪计算预算。

## I6. C0 对照

本轮核心任务是改善 C2 生成多样性。

因此 C2 初始候选作为主实验。

额外使用一批预注册的 C0 初始候选进行诊断。

对于无法解析成完整事件的 C0 结果：

必须计入覆盖率和端到端失败统计。

不能只选择可解析的 C0 样本，并宣称扩散改善了所有 C0 生成。

输出：

`reports/P60_generation_protocol.md`

`reports/P60_generation_results.md`

---

# 十二、P60-J：最重要的公平性——等计算预算

本阶段不能只比较相同请求数量。

扩散编辑引入额外计算，必须与 C2 独立重新采样进行真实成本比较。

## J1. GPU 计算成本

记录：

- 初始 C2 生成时间。
- Diffusion Transformer 前向次数。
- 每轮去噪时间。
- 总扩散推理时间。
- Parser 时间。
- GPU Active Time。
- 完整 GPU 占用时间。
- 峰值显存。

GPU 共享状态下：

必须区分测得的设备事件时间、任务墙钟和其他任务争用造成的延迟。

不能将它们视为完全相同的计算成本。

## J2. CPU 成本

记录：

- SLICES Parser。
- CIF Reconstruction。
- StructureMatcher。
- 几何指纹。
- 属性代理计算。

固定 Worker 数量、CPU 核数和缓存策略。

## J3. 等 GPU 预算

在相同实测推理 GPU 预算下比较：

B1 独立 C2 采样。

B3 标准 MDLM。

B4 完整事件 Remasking。

B5 依赖感知 Remasking。

不能让 B5 获得额外生成候选，却只比较最终成功数量。

## J4. 等 CPU 预算

在相同重构和结构匹配资源下比较合理唯一结构产出。

不能通过增加 CPU 重构次数制造收益。

## J5. 完整成本

分别报告：

1. 单次部署推理成本。
2. 包含扩散模型训练的总研发成本。
3. 固定推理预算下的结构产出。
4. 每分钟合理唯一结构。

训练成本和推理成本分别统计。

不能隐瞒额外训练扩散模型的成本。

输出：

`reports/P60_equal_compute_comparison.md`

`reports/P60_training_inference_cost.md`

---

# 十三、P60-K：评价指标

这次不再要求所有指标都全面超过所有基线。

主要研究目标明确为：

**在保持结构合理率的条件下，提高结构新颖性和几何多样性。**

## K1. 主要终点

固定推理预算下：

\[
N_{\mathrm{novel,unique}}
\]

即训练集外合理唯一结构数量。

这是本阶段第一主要指标。

另外报告：

\[
\eta_{\mathrm{novel}}
=
\frac{N_{\mathrm{novel,unique}}}
{T_{\mathrm{GPU}}}
\]

即单位 GPU 时间获得的训练集外合理唯一结构数量。

## K2. 几何多样性

使用 P30 冻结几何指纹：

- 平均两两距离。
- 平均最近邻距离。
- 结构簇数量。
- 独立角度指纹。

必须进行等样本数量的几何多样性比较。

避免候选数量不同导致多样性指标不可比。

同时报告：

是否恢复了 P30 中 C2 相对 C0 的部分几何多样性损失。

注意重新使用同一批请求和当前基线进行比较，不能直接把历史77.7%当成本轮固定分母。

## K3. 合理性护栏

报告：

- SLICES Parse Success。
- 完整合法性检查通过率。
- CIF Reconstruction Success。
- Reasonable Structure Rate。
- Reasonable Unique Structure Rate。

所有失败请求进入分母。

## K4. 结构保持

报告：

- 未遮蔽 Token 保持率。
- 元素组成保持率。
- 节点数量保持率。
- 未遮蔽边事件保持率。
- 编辑候选变化率。
- 无效编辑比例。
- 原始结构回退比例。

## K5. 属性评价

使用冻结 P0 形成能代理。

报告：

- 形成能代理 MAE。
- 目标窗口命中率。
- 共同覆盖结构误差。
- 所有请求的有效属性命中率。

不能把代理预测称为 DFT 验证。

## K6. 新颖性来源

检查：

新增合理唯一结构究竟来自：

- 真实局部拓扑变化。
- 单纯改变边记录顺序。
- 等价节点重编号。
- 不同字符串表示同一个晶体。
- 训练集结构复现。

必须使用冻结 StructureMatcher 进行区分。

输出：

`reports/P60_quality_analysis.md`

`reports/P60_diversity_analysis.md`

`reports/P60_novelty_analysis.md`

`reports/P60_property_analysis.md`

---

# 十四、P60-L：预注册判定标准

必须在正式生成测试前冻结：

`reports/P60_preregistered_analysis.md`

## L1. 标准扩散可行性

B3 必须能够：

- 正确完成扩散训练。
- 恢复被遮蔽 Token。
- 保持未遮蔽 Token。
- 输出完整 SLICES。
- 完成 CIF 重构。

这些属于工程和基本生成可行性。

不代表算法收益。

## L2. 完整事件遮蔽收益

B4 相对 B3：

需要判断完整事件遮蔽是否具有额外结构生成收益。

如果 B4 不优于普通随机 Token 遮蔽：

不能自动认定结构事件机制有效。

## L3. 独立算法机制收益

B5 必须与以下方法比较：

- B1：等预算独立 C2 采样。
- B4：随机完整事件 Remasking。
- B6：事件长度和度数匹配随机对照。

只有 B5 对 B4/B6 具有增量，才能证明结构依赖选择具有独立价值。

只有 B5 对 B1 具有实际价值，才能证明扩散局部精修值得部署。

## L4. 建议主要收益门槛

固定推理预算下：

相对最强简单对照，训练集外合理唯一结构数量提高至少5%，并且配对95% CI 下界大于零。

具体门槛必须在正式测试前结合开发数据和统计功效冻结。

## L5. 几何多样性

建议：

相对等预算 C2 对照，至少一项主要几何多样性指标提高5%。

同时其他关键多样性指标不得明显退化。

## L6. 合理性护栏

合理结构率原则上不得下降超过2个百分点。

训练集外结构数量增加不能建立在大量生成失败的基础上。

## L7. 属性护栏

形成能代理 MAE 的恶化不得超过0.05 eV/atom。

该阈值沿用历史研究口径。

必须同时报告代理模型适用性和共同覆盖样本。

## L8. 统计

本轮仅一个扩散训练 Seed。

区间反映固定模型下的请求级和初始结构组变异。

按初始 Request Group 进行配对 Bootstrap。

每次重抽样重新计算结构去重和集合级唯一结构数量。

不能将数百条扩散生成请求视为数百个独立训练 Seed。

---

# 十五、P60-M：GO / CONDITIONAL GO / STOP

## GO

允许进入 P61 三 Seed 正式验证，需要：

1. 标准 MDLM 端到端实现正确。
2. 固定结构编辑合同通过。
3. B5 优于随机完整事件遮蔽。
4. B5 优于匹配随机遮蔽对照。
5. 固定推理预算下优于独立 C2 重新采样。
6. 训练集外合理唯一结构增加。
7. 几何多样性得到改善。
8. 合理性和属性护栏通过。
9. 计算成本可接受。
10. 有明确的 SLICES 专用算法机制。

## CONDITIONAL GO

如果：

- 标准离散扩散具有可用生成能力。
- 完整事件遮蔽出现正向收益。
- 但依赖感知机制或统计区间尚不充分。

允许一次有明确研究问题的有限复核。

不允许无限调整：

- 遮蔽比例。
- 扩散步数。
- 模型宽度。
- Loss 权重。
- 事件依赖定义。

## STOP

如果：

- 离散扩散无法稳定生成合法 SLICES。
- B1 等预算独立 C2 采样已经达到相同或更好的效果。
- B5 不优于 B4/B6。
- 新颖性收益来自等价字符串。
- 几何多样性没有改善。
- 属性代理明显退化。
- 实际计算成本过高。

则停止当前 SDDR 配置。

如果标准局部扩散没有收益，后续可以独立评估 Block Diffusion。

但不在本轮自动启动另一套大型模型。

---

# 十六、P60-N：compute-2 GPU 资源配置

服务器：

`compute-2`

指定物理 GPU：

**GPU 0、GPU 5。**

允许与其他任务共享。

不申请独占。

不终止其他任务。

不修改其他任务配置。

## N1. 启动检查

```bash
nvidia-smi
nvidia-smi -L
nvidia-smi pmon -c 1
lscpu
free -h
df -h
```

记录：

- GPU 型号。
- 可用显存。
- 利用率。
- 已有进程。
- CPU 核数。
- 内存。
- 磁盘空间。

正确记录物理 GPU 与 CUDA 逻辑设备映射。

## N2. 资源规划

本轮建议总预算上限：

**6 GPU·h。**

包括：

- MDLM 训练冒烟。
- 小型扩散模型训练。
- 必要条件微调。
- C0/C2 初始生成。
- 扩散编辑。
- 等预算基线生成。
- 模型验证。

这是建议预算，不是实际耗时估计。

首先 Benchmark，再冻结正式训练预算。

如果实际模型无法在预算内完成有意义的学习：

标记资源不足或 INCONCLUSIVE。

不能只训练少量步骤后，将整个离散扩散算法家族判定无效。

## N3. 共享原则

- 优先使用空闲程度较高的指定 GPU。
- 可在两张卡上运行独立训练和推理任务。
- 不默认占满显存。
- 使用梯度累积保持有效 Batch。
- 不抢占其他任务。
- 所有新任务明确记录 PID。
- 任务结束后检查资源释放。

CPU 重构使用固定 Worker 数量。

不得通过改变 Worker 数量制造算法吞吐收益。

---

# 十七、P60-O：正式执行顺序

第一阶段：历史数据与代码审计。

第二阶段：MDLM 和 GenMol 官方源码复现。

第三阶段：SLICES 数据接口、MASK、EOS、Padding 正确性检查。

第四阶段：扩散采样和固定位置保留单元测试。

第五阶段：冻结模型规模、训练配置和 GPU 预算。

第六阶段：单 Seed MDLM 训练。

第七阶段：统一验证与必要条件微调。

第八阶段：标准随机 Token Remasking。

第九阶段：完整事件 Remasking。

第十阶段：依赖感知事件 Remasking。

第十一阶段：等预算 C2 重新采样和自回归续写对照。

第十二阶段：CIF 重构、StructureMatcher、结构多样性及属性评价。

第十三阶段：统计分析和创新性审计。

第十四阶段：最终 GO / STOP 判定。

只要正确性、数据隔离和资源门槛通过，就实际启动端到端训练。

不要再次停留在大量文献调研和冻结模型 CPU Probe 阶段。

---

# 十八、P60-P：交付物

新建：

`experiments/P60_structure_aware_discrete_diffusion/`

保存目录：

```text
P60_structure_aware_discrete_diffusion/
├── README.md
├── official_repositories/
├── src/
├── configs/
├── manifests/
├── tests/
├── checkpoints/
├── generation/
├── reconstruction/
├── metrics/
├── logs/
├── figures/
├── reports/
└── SHA256SUMS
```

必须生成：

1. `reports/P60_historical_mechanism_audit.md`
2. `reports/P60_mdlm_source_audit.md`
3. `reports/P60_genmol_source_audit.md`
4. `reports/P60_related_work_audit.md`
5. `reports/P60_dataset_audit.md`
6. `reports/P60_event_representation.md`
7. `reports/P60_tokenizer_compatibility.md`
8. `reports/P60_mdlm_implementation.md`
9. `reports/P60_diffusion_objective.md`
10. `reports/P60_event_remasking_design.md`
11. `reports/P60_dependency_aware_remasking.md`
12. `reports/P60_dependency_control_design.md`
13. `reports/P60_diffusion_c2_compatibility.md`
14. `reports/P60_editing_correctness.md`
15. `reports/P60_training_configuration.md`
16. `reports/P60_training_results.md`
17. `reports/P60_diffusion_convergence.md`
18. `reports/P60_generation_results.md`
19. `reports/P60_equal_compute_comparison.md`
20. `reports/P60_quality_analysis.md`
21. `reports/P60_diversity_analysis.md`
22. `reports/P60_novelty_analysis.md`
23. `reports/P60_property_analysis.md`
24. `reports/P60_training_inference_cost.md`
25. `reports/P60_preregistered_analysis.md`
26. `reports/P60_novelty_audit.md`
27. `reports/P60_decision.md`
28. `reports/P60_experiment_summary.csv`

保存：

- 官方源码 Commit。
- 数据 Manifest。
- Checkpoint。
- Noise Schedule。
- Diffusion Loss 配置。
- Event Mapping。
- Remasking Manifest。
- 初始 SLICES。
- 每轮遮蔽位置。
- 扩散采样配置。
- 最终 SLICES。
- 原始 Token ID。
- CIF。
- 合法性结果。
- StructureMatcher。
- 几何指纹。
- 训练集匹配。
- 属性代理。
- GPU 时间。
- CPU 时间。
- 所有失败记录。
- 统计脚本。
- 输入和输出 SHA256。

---

# 十九、最终必须回答的问题

1. MDLM 的原始训练机制是否正确复现？
2. GenMol 的 Fragment Remasking 如何实现？
3. 哪些官方源码能够直接迁移到 SLICES？
4. 双向离散扩散模型能否在现有数据规模下稳定学习？
5. 完整事件遮蔽是否比随机 Token 遮蔽有效？
6. 依赖感知事件选择是否比随机事件选择有效？
7. 收益是否只是节点度数或遮蔽位置差异？
8. 未遮蔽结构是否严格保持？
9. 扩散生成是否能够形成新的合法周期图？
10. 是否增加训练集外合理唯一结构？
11. 是否改善几何多样性？
12. 是否恢复部分 C2 多样性损失？
13. 是否保持结构合理率？
14. 是否保持形成能代理控制能力？
15. 是否优于自回归局部续写？
16. 是否优于等预算 C2 独立重新采样？
17. 是否存在独立的结构依赖 Remasking 收益？
18. 增加的扩散训练和推理成本是否合理？
19. 是否与 P44 完整事件去噪有实质区别？
20. 是否具有成为论文第二核心算法创新的条件？

---

# 二十、严格执行纪律

1. P14—P59 历史文件全部只读。
2. 不覆盖历史 Checkpoint。
3. 不修改原始 MatterGPT。
4. 不修改原始 C0。
5. 不修改原始 C2。
6. 不修改原始 Tokenizer。
7. 不使用未经认证的旧 Alex 数据。
8. 不开展 DFT。
9. 不扩大材料数据库。
10. 不重新训练 MTP。
11. 不重新训练 GA-SRM。
12. 不重复 P59 连续几何流。
13. 不将普通 MLM 冒充 MDLM。
14. 不将 GenMol 核心机制直接宣称为原创。
15. 不假设分子预训练权重能够直接用于 SLICES。
16. 不把因果 Attention 和双向 Attention 混为一谈。
17. 不将 C2 Prefix Mask 直接应用于未知的扩散位置。
18. 不将被遮蔽 Token 的真实值泄漏给模型。
19. 不允许未遮蔽位置发生变化。
20. 不删除非法结构和失败请求。
21. 不将原始结构回退计为扩散成功。
22. 不将不同字符串计为不同晶体。
23. 不只与原始一次 C2 生成比较。
24. 必须设置等预算 C2 重新采样。
25. 必须设置普通事件遮蔽。
26. 必须设置依赖匹配随机对照。
27. 不将去噪准确率等同于生成收益。
28. 不将代理预测称为 DFT。
29. 不使用测试集选择遮蔽比例。
30. 不将请求级统计当作训练 Seed 统计。
31. 不超过冻结 GPU 预算。
32. 不终止其他 GPU 任务。
33. 不通过修改 StructureMatcher 阈值制造收益。
34. 不为了得到 GO 而修改预注册门槛。
35. 所有失败、异常和阴性结果完整归档。
36. 所有文件保存 SHA256。

---

# 二十一、最终研究定位

第一核心算法候选：

**基于动态端点引用与闭合预算的 SLICES 结构约束解码。**

解决：

- 自回归生成合法性。
- 节点引用错误。
- 结构闭合失败。
- CIF 重构成功率。

第二核心算法候选：

**基于结构依赖感知重新遮蔽的离散扩散精修生成。**

希望解决：

- 自回归生成难以局部修改的问题。
- 固定前缀生成分布受限的问题。
- C2 几何多样性下降的问题。
- 训练集外合理唯一结构产出不足的问题。

已有训练方法：

标准 K=2 Parallel MTP。

本阶段不要求从零提出完全新的扩散模型。

允许直接复用 MDLM 的训练框架和 GenMol 的片段重新遮蔽思想。

真正需要验证的独立改进是：

**根据 SLICES 结构事件之间的节点依赖关系选择联合重新生成区域，使扩散生成能够比普通随机遮蔽和等预算自回归重新采样获得更多合理、新颖、多样的结构。**

只有证明这一点，才有资格进入三个 Seed 正式实验，并讨论其作为硕士论文第二核心算法创新的可能性。

现在开始执行 P60。

首先核查 MDLM 和 GenMol 官方代码，然后完成 SLICES 数据适配和数学正确性测试。只要基本工程合同通过，就在 compute-2 物理 GPU 0、5 上进行预算内的端到端训练与生成实验。

不要只输出研究计划。

不要再次停留在 CPU 探针阶段。