# P59：FlowLLM / CrystalFlow 在 MatterGPT-SLICES 上的复现与适配研究
# Topology-conditioned Riemannian Flow for SLICES Crystal Generation

## 一、研究目标

项目目录：

`@PROJECT_ROOT@`

毕业论文：

《基于深度学习的材料逆向生成》

当前已有第一核心算法候选：

**C2：SLICES 动态端点引用与闭合预算约束解码。**

已有有效训练方法：

**标准 K=2 Parallel MTP。**

第二核心算法尚未确定。

本阶段不再继续探索已经 STOP 的 MTP Loss、GA-SRM、周期图关系预测和自适应调度路线。

转向一个新的研究方向：

**Topology-conditioned Geometric Flow for Crystal Generation（拓扑条件化晶体几何流生成）。**

核心思想：

将晶体逆向生成分成两个相互配合的阶段：

1. 离散结构生成：MatterGPT + C2 生成 SLICES，确定元素组成、节点和周期图拓扑。
2. 连续几何生成：Flow Matching 根据固定 SLICES 拓扑，生成或优化晶格参数与原子分数坐标。

本阶段主要复现和研究：

- FlowLLM。
- FlowMM。
- CrystalFlow。
- SLI2Cry。
- MatterGPT。
- SLICES 官方实现。

本阶段必须区分：

1. 复现原论文。
2. 将原论文迁移到 MatterGPT-SLICES。
3. 提出新的 SLICES 专用几何流机制。

不能把复现已有 Flow Matching 模型直接称为原创算法。

本阶段的目标：

**找到一个可复现、可实现、具有独立技术贡献潜力，并且能够改善 SLICES 生成结构几何质量的第二算法候选。**

本轮不训练完整模型，不进行 DFT，不开展大规模新结构生成。

优先完成源码审计、数据配对审计、CPU 数学验证和小规模接口测试。

---

# 二、历史项目审计

首先读取以下历史实验：

- P14—P16：C2 约束解码。
- P26：数据集重建。
- P27：预训练与属性迁移。
- P28：首 EOS 修复。
- P29：随机等价序列化。
- P30：C2 约束与闭合预算。
- P40—P44：层次化生成和事件去噪。
- P46：K=2 三 Seed 实验。
- P50—P52：MTP 改进。
- P53—P54：周期图关系预测。
- P56：创新方向筛选。
- P57：GA-SRM。

重点目录：

`experiments/P26_dataset_reconstruction/`

`experiments/P30_constrained_curriculum/`

`experiments/P46_mtp_k2_replication/`

`experiments/P56_innovation_discovery/`

`experiments/P57_grammar_addressed_ssm_memory/`

## 2.1 当前基线

必须读取并冻结：

- MatterGPT 原始 Checkpoint。
- P46 Seed 42/43/44 K=2 Checkpoint。
- P48 W3 Checkpoint。
- C2 Parser。
- SLICES Tokenizer。
- SLI2Cry 重构实现。
- CIF 重构后端。
- P0 形成能代理模型。
- StructureMatcher。

本轮不修改上述任何历史模型或配置。

## 2.2 第一创新点边界

C2 负责：

- 合法 Token。
- 动态节点引用。
- 边端点合法性。
- 节点覆盖。
- 闭合预算。
- EOS 合法性。

本轮第二候选不应重新实现这些机制。

它负责的是：

**给定已经确定的周期图，如何生成或改善与该图一致的连续几何结构。**

两个算法的功能必须明确分离。

输出：

`reports/P59_historical_baseline_audit.md`

`reports/P59_existing_generation_pipeline.md`

---

# 三、P59-A：FlowLLM / FlowMM 官方实现审计

这是本轮第一优先级。

必须实际检查论文、官方仓库、核心源码、配置、权重和数据。

不能只阅读论文摘要。

## A1. FlowLLM

论文起始入口：

https://arxiv.org/abs/2410.23405

官方项目起始入口：

https://github.com/facebookresearch/flowmm

首先核实：

- FlowLLM 的准确论文标题。
- 作者。
- 正式发表会议。
- 发表年份。
- 官方代码仓库。
- FlowLLM 和 FlowMM 的关系。
- 论文使用的模型结构。
- 是否存在完整训练代码。
- 是否存在预训练权重。
- 是否能够复现论文主要实验。

重点研究：

1. LLM 如何生成晶体结构。
2. LLM 输出如何转换为图结构。
3. 图结构如何进入 Riemannian Flow Matching。
4. Flow Matching 的条件变量是什么。
5. 晶格参数如何建模。
6. 原子坐标如何建模。
7. 是否使用周期边界条件。
8. 是否使用等变网络。
9. 训练目标如何定义。
10. 推理时如何从初始噪声生成结构。
11. 如何保证生成的晶体具有合理几何。
12. 如何处理元素类型和原子数量。

重点核查：

FlowLLM 是否使用 LLM 生成离散晶体结构后，再使用 FlowMM 生成几何。

不能将两个模型的训练目标和推理路径混为一谈。

## A2. FlowMM

重点检查：

- Riemannian Manifold 定义。
- Lattice Flow。
- Fractional Coordinate Flow。
- Periodic Coordinate Representation。
- Flow Matching Target。
- Vector Field。
- Equivariant Graph Network。
- Sampling ODE。
- 数值积分方法。
- 时间步数。
- 周期坐标边界。
- 晶格参数化。
- 对称性处理。

必须从源码中找到对应实现。

特别注意：

晶格参数不是普通无约束欧氏向量。

分数坐标属于周期空间。

不能简单地将所有几何变量拼成一个普通向量，然后套用标准欧氏 Flow Matching。

## A3. CrystalFlow

论文：

https://www.nature.com/articles/s41467-025-64364-4

官方代码起始入口：

https://github.com/ixsluo/CrystalFlow

必须核查：

- 正式发表信息。
- 代码 Commit。
- 许可证。
- 数据集。
- 预训练权重。
- 网络结构。
- 条件变量。
- 晶格生成机制。
- 原子坐标生成机制。
- 训练目标。
- Flow Matching 实现。
- 周期图处理。
- 推理时间。
- 采样步数。

重点判断：

CrystalFlow 是完整晶体生成模型，还是支持固定组成、固定原子数量和固定周期图条件下的几何精修。

不能假设它能够直接接收任意 SLICES 拓扑。

## A4. 其他相关项目

检索并核查：

- WyckoffDiff。
- SymmCD。
- CrysBFN。
- MatterGen。
- CDVAE。
- DiffCSP。

重点寻找：

**固定离散结构拓扑、只生成连续晶格和原子坐标的已有方法。**

输出：

`reports/P59_flowllm_source_audit.md`

`reports/P59_flowmm_source_audit.md`

`reports/P59_crystalflow_source_audit.md`

`reports/P59_related_crystal_generation_audit.md`

`reports/P59_license_and_checkpoint_audit.md`

---

# 四、P59-B：MatterGPT-SLICES 与 Flow 模型的数据接口

这是本轮最关键的工程问题。

必须先确定：

**现有数据是否真正支持 SLICES → 初始几何 → 参考几何的可靠配对。**

## B1. 数据来源

优先使用 P26 已经审计的数据。

读取：

- 监督 SLICES。
- 对应原始 CIF。
- 结构去重信息。
- 晶体组成。
- 形成能。
- 带隙。
- 晶系。
- 数据来源。
- 冻结训练、验证和测试划分。

不能混用：

- 不同计算口径的形成能。
- 不同版本的结构快照。
- 未认证的 Alex-20 数据。
- 同一晶体的重复结构。

不得修改 P26 数据划分。

## B2. SLICES → 周期图

从官方 SLICES Parser 提取：

\[
G=(V,E)
\]

其中：

- \(V\)：节点。
- \(E\)：周期边。
- 元素类型。
- 节点映射。
- 边端点。
- 周期平移标签。

必须确认图结构与原始 CIF 一致。

不能使用字符串相似度替代周期图一致性。

## B3. SLI2Cry 初始结构

复用当前正式的 SLI2Cry 实现。

对历史 SLICES 执行 CPU 重构，得到初始几何：

\[
X_0=(A_0,F_0,Z)
\]

其中：

- \(A_0\)：初始晶格。
- \(F_0\)：初始分数坐标。
- \(Z\)：元素类型。

原始 CIF 作为参考几何：

\[
X_1=(A_1,F_1,Z)
\]

但必须验证两者是否具有相同的：

- 原子数量。
- 元素组成。
- 节点映射。
- 周期图关系。
- 原子对应关系。

如果初始结构与参考 CIF 不对应，不能直接构造 Flow Matching 配对。

## B4. 原子映射

必须处理：

- 原子排序不同。
- 晶胞基底不同。
- 原子分数坐标不同。
- 周期坐标包裹。
- 对称等价原子。
- 周期平移。
- 原子置换。

建立可靠映射：

\[
\pi:V_0\rightarrow V_1
\]

如果存在多解：

- 使用明确的对称映射规则。
- 保存所有合法映射或选择规则。
- 报告歧义率。
- 不得根据测试误差选择最有利映射。

## B5. 数据配对覆盖

统计：

1. 原始 SLICES 数量。
2. 原始 CIF 数量。
3. SLI2Cry 成功率。
4. 初始结构与参考结构匹配率。
5. 原子映射唯一率。
6. 周期图一致率。
7. 晶格映射成功率。
8. 分数坐标映射成功率。
9. 可用于 Flow Matching 的配对数量。

按晶系、组成和结构规模分层。

特别区分：

- 完整结构重构成功。
- 原子映射成功。
- 几何配对成功。

不能将重构成功率等同于训练数据可用率。

输出：

`reports/P59_slices_geometry_data_audit.md`

`reports/P59_sli2cry_pairing_audit.md`

`reports/P59_atom_mapping_audit.md`

`reports/P59_training_pair_coverage.md`

---

# 五、P59-C：建立拓扑条件化几何流的数学定义

本阶段不训练完整网络。

但必须给出可实现的数学设计。

研究目标：

**在固定 SLICES 周期图的条件下，将 SLI2Cry 得到的初始几何映射为更接近参考结构的合理几何。**

## C1. 状态变量

候选状态：

\[
X=(A,F,Z,G)
\]

其中：

- \(A\)：晶格矩阵。
- \(F\)：原子分数坐标。
- \(Z\)：元素类型。
- \(G\)：固定周期图。

本阶段重点研究：

\[
X_0=(A_0,F_0,Z,G)
\]

到：

\[
X_1=(A_1,F_1,Z,G)
\]

的几何流变换。

其中：

\(Z\) 和 \(G\) 在整个流过程中固定。

## C2. 流匹配路径

研究标准 Conditional Flow Matching：

\[
\frac{dX_t}{dt}
=
v_\theta(X_t,t\mid G,c)
\]

其中：

- \(X_t\)：中间几何状态。
- \(G\)：SLICES 固定周期图。
- \(c\)：可选属性条件。
- \(v_\theta\)：条件向量场。

但必须根据 FlowMM 的实际几何流实现确定路径。

不能简单将欧氏 Flow Matching 公式套用到周期晶体坐标。

## C3. 晶格流

研究晶格矩阵的合理参数化。

必须保证：

- 晶格非退化。
- 体积为正。
- 晶格矩阵合法。
- 基底变化具有明确处理方式。

优先复用 FlowMM 已验证的晶格流参数化。

不自行发明一个未经验证的晶格表示。

## C4. 周期坐标流

分数坐标满足周期性：

\[
F\equiv F+\mathbf n,\quad \mathbf n\in\mathbb Z^3
\]

因此需要研究：

- Torus 上的坐标流。
- 周期坐标差。
- 最短周期位移。
- 坐标包裹。
- 周期边关系。
- 原子置换等价。

不能使用普通欧氏坐标差忽略周期边界。

## C5. 拓扑条件

候选条件：

\[
v_\theta(X_t,t\mid G,c)
\]

使用：

- 节点元素。
- 周期边关系。
- 周期平移。
- 当前几何。
- 形成能目标（如果数据支持）。

本轮不确定条件注入方式。

需要比较：

1. Graph Embedding。
2. Equivariant Graph Message Passing。
3. Periodic Edge-conditioned Message Passing。
4. 原始 FlowMM 条件接口。

优先复用官方架构。

## C6. 初始几何残差流

研究一个有潜在价值的适配方向：

**Residual Geometry Flow。**

不从完全随机几何生成，而是从 SLI2Cry 初始结构出发。

候选：

\[
X_t=\operatorname{Flow}(X_0,t\mid G,c)
\]

训练目标是将初始重构几何映射到参考几何分布。

与完整晶体生成相比，这个问题更聚焦：

- 保留离散拓扑。
- 改善初始几何。
- 减少重构失败。
- 减少后续几何优化成本。
- 提高结构合理性。

必须研究它是否与已有 Crystal Relaxation、Diffusion-based Structure Refinement 和 Flow Matching 工作重复。

不能直接将普通几何精修包装成新算法。

输出：

`reports/P59_topology_conditioned_flow_math.md`

`reports/P59_lattice_flow_design.md`

`reports/P59_periodic_coordinate_flow.md`

`reports/P59_residual_geometry_flow.md`

---

# 六、P59-D：拓扑保持机制研究

这是最关键的算法设计问题。

普通连续几何流即使以周期图为条件，也不保证输出几何仍然符合原始 SLICES 拓扑。

必须认真研究。

## D1. 固定变量

整个 Flow 过程中：

- 元素类型不变。
- 原子数量不变。
- 原始周期图关系不变。
- 原始节点映射不变。

禁止 Flow 直接增删原子或改变离散边关系。

## D2. 几何合法性

检查：

- 最小原子间距。
- 原子重叠。
- 晶格体积。
- 晶格角度。
- 周期边长度。
- 局部配位。
- 原始图关系。
- 几何异常。

## D3. 拓扑保持的三种候选方案

### T1：条件保持

将固定周期图作为 Flow 条件。

不额外加入拓扑损失。

检查条件是否足以维持几何与图的一致性。

### T2：软几何约束

根据原始周期边和节点关系，构造几何一致性项。

例如研究：

\[
L_{\mathrm{topology}}
=
D_{\mathrm{periodic-edge}}
+
D_{\mathrm{local-geometry}}
\]

但具体距离必须从晶体学定义推导。

不能凭空给周期边指定固定长度。

### T3：硬约束投影

在每次积分或最终输出后，对几何进行合法性投影。

必须检查：

- 是否破坏 Flow ODE。
- 是否影响采样分布。
- 是否增加计算成本。
- 是否造成几何坍缩。

T3 只作为候选，不默认采用。

## D4. 评价

分别报告：

- 周期图保持率。
- CIF 重构成功率。
- 结构合理率。
- 配位一致率。
- 最小距离异常率。
- 晶格合法率。

必须区分：

图条件作为模型输入。

图关系作为软约束。

图关系作为硬约束。

这三种机制不是一回事。

输出：

`reports/P59_topology_preservation.md`

`reports/P59_geometry_constraint_candidates.md`

---

# 七、P59-E：FlowLLM 与 CrystalFlow 复现路线

本阶段优先进行代码复现和接口验证。

不能一开始就修改官方实现。

## E1. 官方 FlowLLM / FlowMM 复现

目标：

先在作者原始数据和模型配置下复现一个最小可验证案例。

检查：

- 环境安装。
- 权重加载。
- 数据加载。
- 模型前向。
- Flow Matching Loss。
- Sampling ODE。
- 周期边界处理。
- CIF 导出。

如果完整模型只能在 GPU 运行：

本轮不启动完整训练。

先做 CPU 静态验证和接口审计。

## E2. CrystalFlow 复现

优先检查预训练模型是否可以直接加载。

尝试：

- 模型导入。
- Checkpoint 加载。
- 官方示例输入。
- 输出几何结构。
- CIF 写出。
- 周期结构合法性检查。

如果预训练权重不可用：

明确标记 BLOCKED。

不得自行声称复现成功。

## E3. 复现结果分类

每个方法必须给出：

- REPRODUCED。
- PARTIALLY REPRODUCED。
- CODE VERIFIED。
- BLOCKED。
- NOT REPRODUCIBLE。

不能把代码成功导入称为论文复现。

不能把单个示例成功称为性能复现。

输出：

`reports/P59_flowllm_reproduction.md`

`reports/P59_crystalflow_reproduction.md`

`reports/P59_reproduction_blockers.md`

---

# 八、P59-F：建立公平的几何精修基线

必须有强基线。

不能只与原始 SLI2Cry 结构比较。

## F1. B0：原始 SLI2Cry

输入：

SLICES。

输出：

原始 CIF。

不进行额外几何流。

## F2. B1：传统几何优化

检查当前项目可用的：

- GFN-FF。
- M3GNet。
- MatterSim。
- CHGNet。

必须先审计各模型的：

- 训练数据。
- 适用元素范围。
- 输入格式。
- 优化协议。
- 许可证。
- 是否可以在固定原子数量和拓扑下使用。

不要为了获得一个有利基线，任意选择最弱的优化器。

## F3. B2：FlowLLM/FlowMM 风格几何流

尽可能使用官方实现。

如果原始 FlowMM 不能直接接受固定 SLICES 拓扑：

必须明确记录。

不得将完整晶体生成结果直接当作固定拓扑精修结果。

## F4. B3：CrystalFlow 风格模型

同样需要检查是否支持固定原子组成和拓扑条件。

如果不支持，只能作为完整结构生成参考，不作为严格的几何精修对照。

## F5. B4：拓扑条件化残差流

这是本轮提出的改进候选。

使用：

- SLI2Cry 初始几何。
- SLICES 周期图。
- 可选形成能条件。

输出：

与原始拓扑对应的几何结构。

本轮只完成接口和数学可行性分析，不训练完整 B4。

## F6. 公平比较原则

所有能够进行固定拓扑精修的方法：

必须使用相同初始 CIF。

必须使用相同原子数和元素组成。

必须使用相同周期图映射。

必须使用相同几何评价指标。

如果某方法改变原子数、组成或拓扑，不能放在同一张固定拓扑精修比较表中。

输出：

`reports/P59_geometry_baseline_design.md`

---

# 九、P59-G：数据泄漏与结构匹配审计

这是本阶段的硬门槛。

## G1. 数据划分

完全沿用 P26 冻结训练、验证和测试划分。

不得重新随机切分。

同一晶体的不同等价序列化必须在同一组。

## G2. 参考结构隔离

训练：

允许使用训练 CIF 作为几何目标。

验证：

只用于超参数和 Checkpoint 选择。

测试：

只用于最终一次评价。

禁止：

- 使用测试 CIF 训练 Flow。
- 使用测试结构选择架构。
- 使用测试形成能调整几何约束。
- 使用测试结果选择 Flow 时间步数。

## G3. 原子映射

原始 SLI2Cry 和参考 CIF 的映射必须在数据预处理阶段确定。

不能在模型预测后根据最终误差挑选最有利的原子排列。

## G4. 形成能标签

必须核查：

- 形成能计算口径。
- 原始计算任务。
- 修正项。
- 晶胞大小。
- 每原子归一化。
- 元素参考能。

不同口径不得混合。

如果标签来源不一致，形成能条件任务暂缓。

## G5. 代理评价

可以使用冻结 P0。

必须明确是代理预测。

不能将代理 MAE 称为 DFT 能量误差。

输出：

`reports/P59_data_leakage_audit.md`

`reports/P59_property_provenance.md`

---

# 十、P59-H：CPU 数学与接口验证

本轮严格 CPU Only。

允许进行：

1. FlowMM 代码导入。
2. 晶格参数转换。
3. 分数坐标周期包裹。
4. 周期坐标距离。
5. 原子映射。
6. 周期图条件构造。
7. Flow ODE 数值接口。
8. 小型合成晶体单元测试。
9. 固定结构的 CPU 几何数据流测试。
10. 模型参数量和 FLOPs 静态估算。

## H1. 周期坐标测试

测试：

- 坐标超出 [0,1)。
- 周期包裹。
- 跨晶胞边界的原子距离。
- 坐标等价变换。
- 周期边关系保持。

## H2. 晶格测试

测试：

- 晶格矩阵非退化。
- 正体积。
- 晶格基底变换。
- 晶格参数转换往返。
- 晶格数值稳定性。

## H3. 原子映射测试

测试：

- 原子置换。
- 等价原子。
- 周期平移。
- 对称性映射。
- 重复原子。
- 多解映射。

## H4. Flow Matching 数学测试

用小型合成样本检查：

- 时间插值。
- 目标向量场。
- 数值积分。
- 终点误差。
- 周期坐标连续性。

这些测试只能证明数学实现和接口正确。

不能称为真实材料生成收益。

## H5. 输出与输入一致性

必须检查：

- 元素组成保持。
- 原子数量保持。
- 周期图映射保持。
- CIF 可写出。
- CIF 可重新读取。
- 坐标合法。
- 晶格合法。

输出：

`reports/P59_cpu_math_validation.md`

`reports/P59_geometry_interface_tests.md`

---

# 十一、P59-I：第二创新点候选设计

本阶段提出三个候选，不要求全部实现。

## 候选 F1：Topology-conditioned Residual Flow

核心：

在 SLI2Cry 初始结构上进行拓扑条件化几何流。

\[
\frac{dX_t}{dt}
=
v_\theta(X_t,t\mid G,c)
\]

可能贡献：

- 固定 SLICES 离散拓扑。
- 只优化连续几何。
- 利用周期图作为几何流条件。
- 研究从重构初始结构到合理结构的残差流。

这是第一候选。

## 候选 F2：Topology-preserving Symmetry-aware Flow

在固定周期图条件下进一步使用晶体空间群和对称性信息。

候选：

- 非对称单元表示。
- Wyckoff 条件。
- 对称等价坐标。
- 晶格和坐标联合流。

必须与 WyckoffDiff、SymmCD 和 CrystalFlow 区分。

如果只是加入空间群标签，不足以称为独立创新。

## 候选 F3：Uncertainty-aware Geometric Refinement

研究初始 SLI2Cry 结构的不确定性。

根据：

- 局部配位异常。
- 原子间距。
- 周期边几何。
- 晶格合法性。
- Flow 预测不确定性。

决定几何流计算步数和修复强度。

必须与 P58 自适应预算 STOP 路线区分。

不能简单将其包装成自适应计算分配。

如果只是改变 Flow ODE 的积分步数，不应作为新算法。

输出：

`reports/P59_innovation_candidates.md`

`reports/P59_novelty_boundary.md`

---

# 十二、P59-J：统一评价体系

所有候选必须使用相同指标。

## J1. 几何质量

- Lattice MAE。
- Fractional Coordinate Error。
- Cartesian RMSD。
- Periodic Graph Preservation。
- Minimum Distance Violation。
- Coordination Consistency。
- CIF Reconstruction Success。

## J2. 结构质量

- Reasonable Structure Rate。
- StructureMatcher Success。
- Structural Uniqueness。
- Training-set-excluded Structure Count。
- Geometry Diversity。

## J3. 属性评价

- Formation Energy Proxy MAE。
- Target Hit Rate。
- 共同覆盖结构误差。
- 不同组成分层误差。

不能将 P0 代理当作真实 DFT。

## J4. 效率

- Flow Forward 次数。
- ODE Integration Steps。
- GPU Inference Time。
- CPU Geometry Processing Time。
- 每分钟几何精修结构数。
- 每 GPU 小时合理结构数。

## J5. 固定拓扑约束

必须单独报告：

- 原子组成保持率。
- 原子数量保持率。
- 周期图拓扑保持率。
- 晶格合法率。
- 周期边关系一致率。

几何误差下降但拓扑改变，不算成功。

输出：

`reports/P59_evaluation_protocol.md`

---

# 十三、P59-K：GO / CONDITIONAL GO / STOP

## GO

允许进入 P60 小规模 GPU Pilot，要求：

1. FlowLLM/FlowMM 或 CrystalFlow 的关键实现已经核查。
2. 至少一个官方模型能够复现最小示例。
3. SLICES 到 CIF 的配对数据足够可靠。
4. 初始结构与参考结构原子映射可靠。
5. 周期坐标和晶格流数学正确。
6. 固定拓扑条件接口可实现。
7. 不存在测试集泄漏。
8. 与传统几何优化具有公平比较协议。
9. 有明确的独立算法候选。
10. 计算预算合理。

GO 只代表允许进行单 Seed 或小规模 Pilot。

不代表第二创新点成立。

## CONDITIONAL GO

如果：

- 官方代码和模型能够复现。
- 数据接口可行。
- 但训练配对覆盖不足。
- 或固定拓扑 Flow 的接口仍需要进一步验证。

只允许继续 CPU 数据审计和小规模接口测试。

不允许完整训练。

## STOP

如果：

- SLI2Cry 与参考 CIF 无法可靠配对。
- 原子映射歧义严重。
- FlowMM 无法处理固定周期图条件。
- 现有 Flow 模型只能完整重新生成晶体，无法支持固定拓扑精修。
- 训练数据不足。
- 拓扑保持无法保证。
- 与已有几何精修工作没有实质区别。

停止当前候选。

不能为了获得 GO 而放宽数据门槛。

---

# 十四、P59-L：P60 最小 GPU Pilot 预案

只有 P59 通过后才准备 P60。

## L1. 实验方法

候选比较：

- B0：原始 SLI2Cry。
- B1：传统几何优化。
- B2：官方 FlowMM/FlowLLM 几何流。
- B3：Topology-conditioned Residual Flow。
- B4：必要的去条件消融。

所有方法尽可能使用相同的初始结构。

## L2. 数据

使用 P26 冻结训练划分。

优先复用现有训练数据。

不得使用测试 CIF 训练。

## L3. Pilot 规模

优先使用一个训练 Seed。

先完成：

- 少量训练冒烟。
- Checkpoint 保存。
- 验证集评价。
- 固定结构输入的几何流推理。

不提前启动三 Seed 正式实验。

## L4. 计算预算

根据官方模型和现有硬件实际测量。

不得预先假设 FlowMM 一定更快。

必须比较：

- 训练时间。
- 推理时间。
- 峰值显存。
- Flow ODE 步数。
- CIF 后处理成本。

## L5. 正式放行

只有在：

- 几何质量提高。
- 拓扑保持。
- 结构合理性提高。
- 属性代理没有明显恶化。
- 计算成本可接受。

才考虑三 Seed 验证。

输出：

`reports/P59_P60_execution_plan.md`

---

# 十五、P59-M：执行环境与资源纪律

服务器：

`compute-2`

本轮严格 CPU Only。

GPU 使用：

0 GPU·h。

不得：

- CUDA。
- GPU Forward。
- GPU Backward。
- 完整模型训练。
- 大规模结构生成。
- DFT。

允许：

- Python。
- PyTorch CPU。
- NumPy。
- SciPy。
- Pandas。
- pymatgen。
- 官方 SLICES Parser。
- StructureMatcher。
- FlowMM 数学模块的 CPU 单元测试。

开始前：

```bash
nvidia-smi
lscpu
free -h
df -h
```

P14—P58 历史文件全部只读。

新建：

`experiments/P59_flowllm_crystalflow_adaptation/`

如果之前存在同名 P59 目录：

不得覆盖，使用新的唯一实验目录，并在 README 中说明本阶段编号与历史 P59 计划的关系。

不得使用未经认证的旧 Alex 数据。

不得修改历史数据划分。

所有下载的代码、权重和数据必须记录来源、版本、许可证和 SHA256。

---

# 十六、P59-N：交付物

建立：

`experiments/P59_flowllm_crystalflow_adaptation/`

建议目录：

```text
P59_flowllm_crystalflow_adaptation/
├── README.md
├── literature/
├── official_repositories/
├── data_audit/
├── geometry_pairs/
├── cpu_tests/
├── configs/
├── logs/
├── reports/
└── SHA256SUMS
```

生成：

1. `reports/P59_historical_baseline_audit.md`
2. `reports/P59_existing_generation_pipeline.md`
3. `reports/P59_flowllm_source_audit.md`
4. `reports/P59_flowmm_source_audit.md`
5. `reports/P59_crystalflow_source_audit.md`
6. `reports/P59_related_crystal_generation_audit.md`
7. `reports/P59_license_and_checkpoint_audit.md`
8. `reports/P59_slices_geometry_data_audit.md`
9. `reports/P59_sli2cry_pairing_audit.md`
10. `reports/P59_atom_mapping_audit.md`
11. `reports/P59_training_pair_coverage.md`
12. `reports/P59_topology_conditioned_flow_math.md`
13. `reports/P59_lattice_flow_design.md`
14. `reports/P59_periodic_coordinate_flow.md`
15. `reports/P59_residual_geometry_flow.md`
16. `reports/P59_topology_preservation.md`
17. `reports/P59_geometry_constraint_candidates.md`
18. `reports/P59_flowllm_reproduction.md`
19. `reports/P59_crystalflow_reproduction.md`
20. `reports/P59_reproduction_blockers.md`
21. `reports/P59_geometry_baseline_design.md`
22. `reports/P59_data_leakage_audit.md`
23. `reports/P59_property_provenance.md`
24. `reports/P59_cpu_math_validation.md`
25. `reports/P59_geometry_interface_tests.md`
26. `reports/P59_innovation_candidates.md`
27. `reports/P59_novelty_boundary.md`
28. `reports/P59_evaluation_protocol.md`
29. `reports/P59_P60_execution_plan.md`
30. `reports/P59_decision.md`
31. `reports/P59_experiment_summary.csv`

保存：

- 官方论文和代码来源。
- Git Commit。
- Checkpoint 来源。
- 许可证。
- 原始 CIF Manifest。
- SLICES Manifest。
- SLI2Cry 输出。
- 原子映射。
- 周期图关系。
- 晶格转换记录。
- 分数坐标变换。
- Flow Matching CPU 测试。
- 拓扑保持测试。
- 统计脚本。
- 输入 SHA256。
- 输出 SHA256。

---

# 十七、最终必须回答的问题

1. FlowLLM 的真实架构是什么？
2. FlowLLM 和 FlowMM 的关系是什么？
3. FlowMM 是否能够直接接收固定 SLICES 拓扑？
4. CrystalFlow 是否支持固定原子组成和周期图？
5. 哪个项目有完整训练代码？
6. 哪个项目有可用预训练权重？
7. 哪个项目最适合 MatterGPT 迁移？
8. SLI2Cry 初始 CIF 能否与参考 CIF 建立可靠配对？
9. 原子映射成功率是多少？
10. 是否存在大量对称等价多解？
11. 晶格参数如何进入 Flow Matching？
12. 分数坐标如何在周期空间中流动？
13. 如何保证原始 SLICES 周期图保持？
14. 只做几何精修是否比完整晶体生成更合理？
15. 是否需要 FlowMM 的 Riemannian Manifold？
16. 是否需要加入周期图条件？
17. 是否存在与已有 Crystal Relaxation 的明显区别？
18. Topology-conditioned Residual Flow 是否具有独立机制？
19. 是否值得进入 P60 GPU Pilot？
20. 是否具有成为论文第二核心算法的潜力？

---

# 十八、严格执行纪律

1. P14—P58 历史文件只读。
2. 不覆盖历史 Checkpoint。
3. 不修改 C0。
4. 不修改 C2。
5. 不修改 Tokenizer。
6. 不修改 P26 数据划分。
7. 不使用测试 CIF 训练。
8. 不使用未经认证的旧 Alex 数据。
9. 不训练完整 MatterGPT。
10. 不训练完整 FlowLLM。
11. 不训练完整 CrystalFlow。
12. 不开展 DFT。
13. 不扩大材料数据库。
14. 不将代码导入成功称为论文复现。
15. 不将官方完整晶体生成结果冒充固定拓扑精修结果。
16. 不将几何流条件等同于硬拓扑保持。
17. 不忽略晶格和周期坐标的流形性质。
18. 不将代理预测称为 DFT。
19. 不使用测试集调参。
20. 不混合不同计算口径的形成能标签。
21. 不通过改变 StructureMatcher 阈值制造收益。
22. 不将已有 FlowLLM 直接迁移宣称为原创。
23. 不把 CPU 数学测试称为材料生成性能。
24. 不启动 GPU 训练。
25. 所有历史文件和新增文件通过 SHA256 核验。

---

# 十九、最终研究定位

第一核心算法候选：

**SLICES 动态端点引用与闭合预算约束解码。**

已有训练方法：

**标准 K=2 Parallel MTP。**

第二核心算法候选：

**Topology-conditioned Residual Riemannian Flow，尚待验证。**

本轮希望建立的研究路线：

1. MatterGPT 生成离散周期图。
2. SLI2Cry 生成初始几何。
3. Flow Matching 学习固定周期图条件下的连续几何变化。
4. 保持原始组成和拓扑。
5. 改善晶格和原子坐标质量。

本阶段必须首先证明：

- 官方算法可复现。
- SLICES 和 CIF 配对可靠。
- 原子映射可靠。
- 周期坐标流数学正确。
- 固定拓扑条件接口可行。
- 与已有几何精修方法具有明确区别。

只有通过这些门槛，才允许进入 P60 单 Seed GPU Pilot。

**现在开始执行 P59。首先审计 FlowLLM、FlowMM、CrystalFlow 官方论文和源码，再检查 P26 数据是否支持 SLI2Cry 初始结构与参考 CIF 的可靠配对，最后完成拓扑条件化几何流的 CPU 数学与接口验证。不要只输出计划，必须实际检查源码、数据和代码可复现性。**