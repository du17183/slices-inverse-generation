# P56：第二核心算法创新点系统性探索
# Computer Science Innovation Discovery

## 一、研究目标

项目目录：

`@PROJECT_ROOT@`

毕业论文：

《基于深度学习的材料逆向生成》

学科方向：

计算机科学与技术、人工智能、深度学习、生成模型。

当前研究已经积累 P14—P55 共55个阶段的实验结果。

本阶段的目标不是继续增加实验数量，而是系统性寻找一个真正有收益、可复现、具有计算机算法属性的第二核心创新点。

当前第一核心算法候选：

**SLICES 动态端点引用与闭合预算约束解码（C2）。**

当前有效训练方法：

**标准 K=2 Parallel MTP。**

但 P45—P55 的多种 MTP 改进均没有找到可靠的独立增量。

因此本阶段暂时结束 MTP Loss 改进路线，不再围绕辅助权重、预测跨度、TOP、Register、潜在预测和周期图辅助 Loss 进行重复实验。

重点探索三个相对独立的计算机研究方向：

A. Attention–Mamba-2 混合网络架构。

B. 结构感知表示学习与序列化不变表示。

C. 自适应搜索与推理阶段计算分配。

最终目标：

**找到一个具有明确技术机制、能够在 MatterGPT 上实现、能够通过端到端生成实验验证、并且与 C2 形成互补的第二算法创新点。**

本阶段严格以 CPU 研究为主。

不启动大型 Transformer 训练。

不生成新 SLICES。

不开展 DFT。

不为了凑两个创新点而强行选择算法。

---

# 二、历史实验全面审计

首先读取项目中的历史实验。

重点目录：

- P14—P16：C2 约束解码。
- P17：Cross-Attention 和 Dynamic Gate。
- P18：Graph Bias。
- P19：合法集合归一化损失。
- P20：多视图对比学习。
- P21—P22：连续条件与 EOS 课程。
- P24—P25：ICL-SC、LESS、Unlikelihood。
- P26—P27：数据重建和自监督预训练。
- P28—P30：FUDGE、随机等价增强、C2 吞吐与多样性。
- P31—P34：DPP、DPO、MRT、DBS、MAP-Elites、GRPO。
- P35：Pointer Head。
- P36—P39：蒸馏和 EOS 边界探索。
- P40—P44：层次化生成、数据和事件去噪。
- P45—P49：MTP 系列。
- P50—P52：TOP、MuToR、LightMTP。
- P53—P54：周期图关系预测。
- P55：约束介入位置收益归因。

必须实际读取各阶段的：

- README。
- Decision。
- 实验汇总 CSV。
- 核心消融报告。
- 机制分析。
- 源码。
- 资源记录。
- SHA256。

不能只根据历史对话摘要判断某条路线是否失败。

## 2.1 建立历史算法知识库

生成统一表格：

| 方法 | 修改位置 | 核心机制 | 已验证收益 | 失败原因 | 能否继续 |
|---|---|---|---|---|---|
| C2 | 解码 | 动态端点引用与闭合预算 | 结构产出提高 | 几何多样性代价 | 保留 |
| K=2 MTP | 训练目标 | 未来 Token 预测 | C2 下三 Seed 收益 | C0 权衡 | 保留基线 |
| Cross-Attention | Backbone | 显式条件交互 | 未证实 | 分支响应弱 | 暂停 |
| Graph Bias | Attention | 图关系偏置 | 未通过 | 概率质量恶化 | STOP |
| Pointer Head | 输出层 | 端点指针预测 | 未通过 | 准确率下降 | STOP |
| Contrastive | 表示学习 | 多视图对比 | 检索改善 | 简单组成已解释 | STOP |
| Sequential MTP | 训练目标 | 顺序未来预测 | 辅助 NLL 改善 | 生成没有收益 | STOP |
| TOP | 训练目标 | 未来 Token 排序 | 排序改善 | 主任务和生成退化 | STOP |
| MuToR | 信息通路 | Register | 等时局部信号 | 属性和强基线护栏 | STOP |
| LightMTP | 表示空间 | 潜在未来预测 | 表示变化 | 生成收益不足 | STOP |
| PGRJP | 辅助任务 | 周期图关系预测 | 弱基线 AP 提升 | 强基线增量消失 | STOP |
| P55 CTAP | 训练目标 | 约束触发辅助预测 | 无独立效应 | 混杂因素解释 | STOP |

实际结果必须以原始报告为准。

## 2.2 明确不能重复的研究机制

禁止仅仅换名字重新实现：

- P17 Cross-Attention + Gate。
- P18 Graph Bias。
- P19 Legal Endpoint Loss。
- P20 普通多视图对比学习。
- P22 EOS 课程。
- P30 C2 约束解码。
- P31 DPP。
- P32 Graph-aware DBS。
- P33 投机解码。
- P34 MAP-Elites 和 GRPO。
- P35 Pointer Head。
- P37 在线蒸馏。
- P39 EOS 分支。
- P41 粗结构计划。
- P44 事件去噪。
- P45—P55 已停止的 MTP 改进。

允许从已有研究中借鉴机制，但必须提出真正不同的数学定义、网络结构或优化方法。

输出：

`reports/P56_historical_research_audit.md`

`reports/P56_failed_mechanism_database.md`

`reports/P56_research_opportunity_map.md`

---

# 三、方向 A：Attention–Mamba-2 混合架构

这是本阶段第一个重点方向。

## A1. 研究问题

MatterGPT 使用 Transformer 进行自回归序列建模。

Transformer 的主要优势：

- 显式历史 Token 交互。
- 长距离节点引用。
- 灵活的条件交互。

Mamba-2 的主要优势：

- 状态空间序列建模。
- 递归状态传递。
- 较高的长序列计算效率潜力。
- 推理时状态缓存。

我们希望研究：

**能否结合 Mamba-2 的状态空间建模能力和 Attention 的显式历史信息访问，改善 SLICES 结构化序列建模？**

注意：

当前 SLICES 序列长度中位数约128 Token。

不能预设 Mamba-2 一定比 Transformer 快。

研究重点首先是结构建模能力，其次才是效率。

## A2. 文献和项目审计

至少实际核查以下项目：

### Mamba

论文：

Mamba: Linear-Time Sequence Modeling with Selective State Spaces。

https://arxiv.org/abs/2312.00752

GitHub：

https://github.com/state-spaces/mamba

### Mamba-2

论文：

Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality。

https://arxiv.org/abs/2405.21060

GitHub：

https://github.com/state-spaces/mamba

### Hymba

论文：

Hymba: A Hybrid-head Architecture for Small Language Models。

https://arxiv.org/abs/2411.13676

GitHub：

https://github.com/NVlabs/hymba

### Jamba

论文：

Jamba: A Hybrid Transformer-Mamba Language Model。

https://arxiv.org/abs/2403.19887

GitHub：

https://github.com/ai21labs/Jamba

### Mamba-3

检索并核实最新正式论文、代码和发布时间。

不能将预印本错误标记为已正式发表。

每个项目必须核查：

- Backbone 结构。
- Attention 与 SSM 的组合方式。
- 是否交替堆叠。
- 是否并行融合。
- 是否有历史记忆机制。
- 是否支持 KV Cache。
- 是否支持递归状态缓存。
- 训练代码。
- 推理代码。
- 模型权重。
- CUDA 内核。
- PyTorch 版本要求。
- GPU 显存要求。

不得只阅读 README。

必须查看核心模型实现。

输出：

`reports/P56_hybrid_ssm_literature.md`

`reports/P56_mamba2_source_audit.md`

## A3. 候选架构

至少比较以下架构。

H0：原始 Transformer。

H1：纯 Mamba-2。

H2：Transformer 与 Mamba-2 交替堆叠。

H3：Attention 和 Mamba-2 并行分支融合。

H4：Mamba-2 主干 + 稀疏历史 Attention。

H5：Mamba-2 + 节点引用记忆。

不要同时实现全部架构。

先做结构和计算分析，选出最有希望的两个。

## A4. SLICES 专用研究问题

重点研究：

1. Mamba-2 是否能够保留长距离节点引用信息？
2. SLICES 中短序列是否适合状态空间模型？
3. Attention 是否只需要在结构关键位置启用？
4. 能否通过轻量历史节点记忆避免全量 Attention？
5. Mamba-2 的状态缓存与 C2 Prefix Parser 是否能够高效协同？
6. 条件形成能信息是否能够稳定传入 SSM？
7. 原始 LM Head 和 Tokenizer 能否完整复用？

## A5. CPU 可行性

本阶段不要求完整 MatterGPT GPU 训练。

先完成：

- 代码依赖检查。
- 模型结构静态分析。
- 参数量估算。
- 理论 FLOPs 分析。
- 序列长度敏感性分析。
- KV Cache 与 SSM State 对比。
- 因果性检查。
- Checkpoint 迁移可行性。

如果已有 CPU 可运行的小型模型，可以进行形状和接口测试。

不允许用小型合成模型的吞吐结果代替 H20 上 MatterGPT 的真实 Benchmark。

输出：

`reports/P56_hybrid_architecture_candidates.md`

`reports/P56_hybrid_cpu_feasibility.md`

`reports/P56_hybrid_novelty_audit.md`

---

# 四、方向 B：结构感知表示学习

这是第二个重点方向。

## B1. 研究问题

P20 已经尝试普通多视图对比学习，但其检索收益主要被元素组成解释。

P53/P54 已经尝试周期图关系联合预测，但在控制节点度数等强基线后，独立拓扑收益消失。

因此本方向不能简单重复：

- 全局图向量对比。
- 普通 SLICES 多视图一致性。
- 节点分类。
- 边分类。
- Pointer Head。
- Graph Bias。

真正值得研究的是：

**能否学习一种兼顾序列化顺序、结构身份和局部周期关系的中间表示，使 Transformer 对不同等价 SLICES 序列具有稳定的结构理解能力，同时不损害自回归生成？**

## B2. 候选研究路线

至少调研以下方向。

### B2.1 Serialization-invariant Representation

研究同一个晶体在不同合法序列化下，是否可以得到相互对应的局部结构表示。

区别于 P20：

不使用单纯的全局对比向量。

重点是局部结构事件的对应关系。

### B2.2 Equivariant Token Representation

研究节点重编号、边顺序变化和周期坐标变换时，表示是否按预期变化。

需要区分：

- Invariance：表示不变。
- Equivariance：输入变换后表示按照相应规则变化。

不能将所有关系都要求成完全不变。

尤其周期平移向量在基底变化下应具有正确的坐标变换规律。

### B2.3 Structured Latent Representation

研究能否将：

- 当前 Token 状态。
- 当前节点引用状态。
- 当前周期关系。
- 局部结构事件。

编码到不同但可交互的潜在表示空间。

不能直接复制 P41 的粗结构计划。

### B2.4 Causal Representation Alignment

研究训练时不同等价序列化的前缀，在相同结构进度下能否获得一致的结构表示。

必须严格保持因果性。

允许使用完整 CIF 构造离线监督标签，但不允许将最终 CIF 或未来 Token 输入当前编码器。

## B3. 文献审计

重点检索：

- Equivariant Representation Learning。
- Group Equivariance。
- Serialization-invariant Learning。
- Graph Transformers。
- Molecular Representation Learning。
- Crystal Graph Representation。
- Causal Representation Learning。
- Structured Latent Modeling。
- Invariant Risk Minimization。
- Contrastive Predictive Coding。

至少核查10篇相关论文。

优先使用正式会议论文和官方代码。

每篇论文记录：

- 研究问题。
- 数学机制。
- 网络结构。
- 训练目标。
- 数据集。
- 是否有代码。
- 是否有权重。
- 计算成本。
- 与 P20/P53 的区别。
- 适用于 MatterGPT 的程度。

输出：

`reports/P56_structured_representation_literature.md`

## B4. 数据可行性

复用 P20/P29/P53 已认证等价序列化。

不得重新定义历史结构匹配阈值。

必须分析：

- 同一结构有效视图数量。
- 局部前缀对应覆盖率。
- 节点映射唯一性。
- 边事件映射唯一性。
- 周期关系映射唯一性。
- 不同晶系的覆盖情况。
- 不同组成的覆盖情况。

如果局部对应关系覆盖率不足，不允许直接进入完整模型训练。

## B5. 计算机算法创新要求

不能将普通对比学习换一个名字。

需要明确提出：

1. 表示对象是什么。
2. 输入如何构造。
3. 正负关系如何定义。
4. 变换下应该满足什么数学性质。
5. 损失如何计算。
6. 如何避免 P20 已经遇到的组成捷径。
7. 如何避免未来信息泄漏。
8. 如何证明对生成有帮助。

输出：

`reports/P56_representation_candidates.md`

`reports/P56_representation_cpu_feasibility.md`

`reports/P56_representation_novelty_audit.md`

---

# 五、方向 C：自适应搜索与推理阶段计算分配

这是第三个研究方向。

与训练阶段修改 Loss 不同，这个方向研究如何在推理时合理分配计算资源。

## C1. 研究问题

当前 C2 能显著提高合理结构产出，但存在几何多样性下降。

历史上已经尝试：

- DPP。
- Diverse MBR。
- Graph-aware DBS。
- MAP-Elites。
- GRPO。
- 投机解码。
- EOS 双分支。

这些方法都没有通过完整放行门。

因此不能简单重复 Beam Search、DPP、MBR 或增加采样数量。

真正值得研究的是：

**能否根据当前生成的不确定性、约束状态和候选结构潜在质量，动态决定何时继续计算、何时扩大搜索、何时停止搜索？**

## C2. 候选研究方向

至少研究：

### C2.1 Adaptive Compute Allocation

不同 Prefix 的生成难度不同。

研究是否能够预测：

- 当前 Prefix 的闭合风险。
- 生成失败风险。
- 当前候选的重复风险。
- 后续计算可能带来的收益。

然后动态分配采样或重构预算。

### C2.2 Anytime Structured Generation

研究一种可以随时停止的生成机制。

随着计算预算增加：

- 合理结构数量如何变化？
- 唯一结构数量如何变化？
- 多样性如何变化？
- 目标属性命中如何变化？

重点研究不同计算预算下的性能曲线，而不是只比较固定采样数量。

### C2.3 Risk-aware Sampling

根据当前 Prefix 的风险状态调整生成策略。

但必须与 P38/P39 的 EOS 双分支和 P37 在线蒸馏区分。

不能简单使用固定温度调整。

### C2.4 Candidate Budget Allocation

研究如何将固定总计算预算分配给：

- 简单 Prefix。
- 高风险 Prefix。
- 已经产生多个候选的 Prefix。
- 长序列 Prefix。
- 可能产生新结构的 Prefix。

不能只按 Token 数量分配预算。

必须有独立的风险预测和收益验证机制。

## C3. 历史方法去重

重点阅读：

- P30 C2。
- P31 DPP。
- P32 DBS。
- P33 Speculative Decoding。
- P34 MAP-Elites。
- P37 On-policy Distillation。
- P38/P39 EOS Branching。

明确每种方法已经解决了什么。

新的候选方法必须具有不同的：

- 决策变量。
- 计算预算模型。
- 搜索策略。
- 收益评价方式。

输出：

`reports/P56_adaptive_inference_literature.md`

`reports/P56_adaptive_search_candidates.md`

`reports/P56_adaptive_search_novelty_audit.md`

---

# 六、三个方向的统一评价框架

所有候选方法必须使用同一套研究标准。

## 6.1 技术新颖性

必须回答：

- 原论文已经提出什么？
- 我们准备增加什么？
- 与已有算法的数学区别是什么？
- 是否存在高度相似的先行工作？
- 是算法创新还是工程适配？

不能仅通过更换名称或应用领域获得创新性。

## 6.2 SLICES 适配性

检查：

- 是否利用了 SLICES 的特殊结构。
- 是否适合当前序列长度。
- 是否保留原始属性条件。
- 是否兼容现有 Tokenizer。
- 是否兼容 C0/C2。
- 是否保持因果性。
- 是否能够复用 MatterGPT 权重。

## 6.3 生成收益潜力

必须考虑：

- C0 合理唯一结构。
- C2 合理唯一结构。
- 训练集外合理唯一结构。
- 几何多样性。
- 形成能代理 MAE。
- 每分钟合理唯一结构。

不能只看 NLL 或单个准确率。

## 6.4 计算成本

报告：

- 新增参数量。
- 训练 FLOPs。
- 推理 FLOPs。
- 峰值显存估计。
- 训练 GPU Hours。
- 推理 Token/s。
- 完整流水线吞吐。

不能把理论复杂度改善当成实测加速。

## 6.5 复现风险

评估：

- 官方代码是否存在。
- 训练代码是否完整。
- 是否存在可复用模型权重。
- 依赖环境。
- MatterGPT 迁移工作量。
- H20 兼容性。
- 是否需要大量新增数据。

---

# 七、P56：候选方法评分

建立统一候选表。

每个方向至少提出3个具体候选。

但不要求全部实现。

评分维度：

| 指标 | 权重 |
|---|---:|
| 独立算法新颖性 | 25% |
| 预期生成收益 | 20% |
| SLICES 结构适配性 | 15% |
| 计算可行性 | 15% |
| 复现可靠性 | 10% |
| 机制可解释性 | 10% |
| 硕士论文答辩适配性 | 5% |

每个候选必须提供：

- 具体算法名称。
- 核心数学定义。
- 网络结构。
- 预期解决的问题。
- 与历史方法区别。
- 相关论文。
- 官方 GitHub。
- 是否有训练代码。
- 是否有权重。
- 最小 CPU 验证。
- 最小 GPU Pilot。
- 失败条件。
- 预期资源。

评分不能凭主观印象。

必须附具体证据。

输出：

`reports/P56_candidate_ranking.md`

---

# 八、P56：CPU 可行性验证

本阶段允许进行轻量 CPU 测试。

不允许完整 MatterGPT 训练。

不允许生成新 SLICES。

不允许使用 GPU。

## 8.1 Hybrid Architecture

允许：

- 模型源码导入。
- 参数量统计。
- 模块形状检查。
- 小型合成序列测试。
- 因果性检查。
- KV Cache/SSM State 接口检查。
- 静态 FLOPs 估算。

不允许将小型 CPU 合成模型的速度直接外推为 MatterGPT 实际速度。

## 8.2 Structured Representation

允许：

- 历史等价视图重用。
- 结构表示构造。
- 节点映射。
- 边关系映射。
- 变换一致性测试。
- 轻量 CPU 探针。
- Grouped Cross-validation。
- Crystal-level Bootstrap。

不允许：

- 使用测试集设计表示目标。
- 将完整 CIF 输入当前 Prefix Encoder。
- 使用未来 Token 构造输入。
- 重新训练大型 Transformer。

## 8.3 Adaptive Search

允许：

- 历史生成轨迹重放。
- 候选计算预算模拟。
- Prefix 风险统计。
- 不同计算预算的离线曲线。
- 重构时间成本模拟。
- CPU 搜索算法测试。

不允许：

- 新生成。
- 修改历史生成结果。
- 事后挑选最有利的预算。
- 将离线模拟称为真实 GPU 加速。

## 8.4 资源要求

本轮严格 CPU Only。

GPU 使用：

0 GPU·h。

输出：

`reports/P56_cpu_feasibility_summary.md`

---

# 九、P56：最终筛选与下一阶段设计

本轮不启动 GPU Pilot。

最终选出：

- 第一候选算法。
- 第二候选算法。

优先选择两个机制不同的方向。

不能同时选择两个只是更换网络名称的方案。

例如：

如果 Hybrid Architecture 和 Reference-aware Attention 本质上属于同一个架构路线，应视为一个候选，而不是两个独立创新点。

## 9.1 P57 GPU Pilot 准入要求

候选方法必须满足：

1. 与历史方法具有明确技术区别。
2. 有可核查的论文和代码基础。
3. MatterGPT 迁移方案清晰。
4. CPU 正确性测试通过。
5. 因果性测试通过。
6. 计算成本合理。
7. 有明确的可证伪假设。
8. 有公平的强基线。
9. 有明确的 C0/C2 生成评价。
10. 有独立失败条件。

只允许排名第一的候选进入 P57 单 Seed GPU Pilot。

排名第二的候选保留为备选。

## 9.2 P57 实验预案

为排名第一的候选准备：

- Frozen MatterGPT。
- 同曝光 MLE。
- 标准 K=2 MTP。
- P48 W3。
- 新算法。
- 必要的参数匹配对照。

优先复用历史 Checkpoint。

使用相同初始化。

使用相同训练数据。

使用相同原始 Token 曝光。

使用统一 C0/C2。

单 Seed Pilot 每臂每种解码优先500条请求，资源受限时至少300条。

最终生成评价必须保留全部失败。

不提前启动三 Seed 正式实验。

## 9.3 停止规则

如果第一候选：

- 无法证明机制区别。
- CPU 正确性不通过。
- 计算成本明显过高。
- 相对强基线没有明确正向信号。
- 生成质量和多样性存在严重退化。

停止该方向。

转向第二候选。

不无限增加训练预算。

输出：

`reports/P56_P57_execution_plan.md`

---

# 十、P56：论文创新性定位

必须明确区分：

第一核心候选：

SLICES 动态端点引用与闭合预算约束解码。

训练方法：

标准 K=2 Parallel MTP。

第二核心算法：

目前尚未确定。

P56 需要寻找与第一核心候选互补的计算机算法机制。

优先考虑：

- 新的网络架构。
- 新的结构表示学习机制。
- 新的推理搜索与计算分配机制。

不要求达到顶会级别的全新理论。

但至少要做到：

1. 研究问题清楚。
2. 数学机制清楚。
3. 代码能够实现。
4. 强基线能够比较。
5. 有可复现的实际收益。
6. 有消融证明新增机制的贡献。
7. 有明确的创新边界。

不能把普通算法迁移直接称为首次提出。

输出：

`reports/P56_thesis_innovation_positioning.md`

---

# 十一、P56：执行环境与资源纪律

服务器：

`compute-2`

本轮严格 CPU Only。

GPU 使用：

0 GPU·h。

不得：

- CUDA。
- GPU Forward。
- GPU Backward。
- GPU Inference。
- 完整 Transformer 训练。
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
- 官方 SLICES Parser。
- StructureMatcher。
- CPU 轻量预测器。

开始前检查：

```bash
nvidia-smi
lscpu
free -h
df -h
```

P14—P55 历史文件全部只读。

不得覆盖历史 Checkpoint。

不得修改历史数据划分。

不得使用未经认证的旧 Alex 数据。

所有新结果保存到：

`experiments/P56_innovation_discovery/`

文献和源码审计应记录：

- 访问日期。
- 正式论文链接。
- GitHub URL。
- Commit Hash。
- 实际检查的文件。
- 是否成功运行。
- 是否有训练代码。
- 是否有模型权重。

不允许编造来源。

不允许仅凭论文摘要认定实现可行。

---

# 十二、P56：交付物

建立：

`experiments/P56_innovation_discovery/`

建议目录：

```text
P56_innovation_discovery/
├── README.md
├── literature/
├── historical_audit/
├── hybrid_architecture/
├── structured_representation/
├── adaptive_inference/
├── cpu_validation/
├── candidate_ranking/
├── reports/
└── SHA256SUMS
```

生成：

1. `reports/P56_historical_research_audit.md`
2. `reports/P56_failed_mechanism_database.md`
3. `reports/P56_research_opportunity_map.md`
4. `reports/P56_hybrid_ssm_literature.md`
5. `reports/P56_mamba2_source_audit.md`
6. `reports/P56_hybrid_architecture_candidates.md`
7. `reports/P56_hybrid_cpu_feasibility.md`
8. `reports/P56_hybrid_novelty_audit.md`
9. `reports/P56_structured_representation_literature.md`
10. `reports/P56_representation_candidates.md`
11. `reports/P56_representation_cpu_feasibility.md`
12. `reports/P56_representation_novelty_audit.md`
13. `reports/P56_adaptive_inference_literature.md`
14. `reports/P56_adaptive_search_candidates.md`
15. `reports/P56_adaptive_search_novelty_audit.md`
16. `reports/P56_cpu_feasibility_summary.md`
17. `reports/P56_candidate_ranking.md`
18. `reports/P56_thesis_innovation_positioning.md`
19. `reports/P56_P57_execution_plan.md`
20. `reports/P56_decision.md`
21. `reports/P56_experiment_summary.csv`

保存：

- 历史文件输入清单。
- 文献来源。
- GitHub Commit。
- 源码审计记录。
- CPU 测试代码。
- CPU 测试结果。
- 参数量估算。
- FLOPs 估算。
- 候选算法数学定义。
- 机制去重矩阵。
- 候选评分。
- P57 预注册草案。
- SHA256 清单。

---

# 十三、最终必须回答的问题

### 网络架构

1. Attention–Mamba-2 是否适合当前 SLICES 长度？
2. 纯 Mamba-2 是否可能丢失远距离节点引用能力？
3. 是否有必要采用稀疏 Attention？
4. 是否存在比普通交替堆叠更有研究价值的混合机制？
5. MatterGPT 权重能否有效迁移？
6. 是否有成熟官方代码？

### 结构表示

7. P20 普通对比学习失败的真正限制是什么？
8. 是否有更适合 SLICES 的序列化不变表示学习方法？
9. 是否能避免元素组成捷径？
10. 是否能保持周期图的等变性？
11. 是否能在因果前缀下学习结构表示？
12. 是否具有比 P53/P54 更强的独立信息？

### 自适应推理

13. P30 C2 的多样性损失是否可以通过动态计算分配改善？
14. P31 DPP、P32 DBS、P34 MAP-Elites 失败后还剩哪些不同机制？
15. 是否可以根据 Prefix 风险分配搜索预算？
16. 是否能提高每分钟合理唯一结构？
17. 是否能在固定 GPU 时间下提高结构多样性？
18. 是否有独立于 C2 的算法贡献？

### 最终选择

19. 哪个方向最有计算机算法创新价值？
20. 哪个方向最容易复现？
21. 哪个方向最适合当前 H20 资源？
22. 哪个方向最可能取得实际生成收益？
23. 哪两个方向机制真正不同？
24. 哪个方向应该进入 P57？
25. 如果没有候选通过，下一步应该如何调整研究问题？

---

# 十四、严格执行纪律

1. P14—P55 历史文件全部只读。
2. 不覆盖历史 Checkpoint。
3. 不修改 C0。
4. 不修改 C2。
5. 不修改 Tokenizer。
6. 不启动 GPU。
7. 不启动完整 Transformer 训练。
8. 不生成新 SLICES。
9. 不开展 DFT。
10. 不扩大材料数据库。
11. 不使用未经认证的旧 Alex 数据。
12. 不重复历史 STOP 算法。
13. 不将普通网络组合直接宣称为原创。
14. 不将普通 Attention-Mamba 堆叠直接宣称为原创。
15. 不重复 P20 普通对比学习。
16. 不重复 P35 Pointer Head。
17. 不重复 P18 Graph Bias。
18. 不重复 P31 DPP。
19. 不重复 P32 DBS。
20. 不重复 P34 MAP-Elites。
21. 不根据测试集选择候选算法。
22. 不编造论文、代码和预训练权重。
23. 不将理论速度当作实测速度。
24. 不将 CPU Probe 当作完整模型训练。
25. 不把代理评价称为 DFT。
26. 不为了毕业论文必须有两个创新点而强行 GO。
27. 所有候选必须有明确的数学定义和可证伪假设。
28. 所有历史和新增文件记录 SHA256。

---

# 十五、最终研究目标

目前第一核心算法候选：

**SLICES 动态端点引用与闭合预算约束解码。**

已有训练方法：

**标准 K=2 Parallel MTP，保留 P46 三 Seed 局部收益。**

第二核心算法：

尚未确定。

P56 不要求直接找到一个已经成功的算法。

但必须完成系统性研究，选出真正值得投入的候选。

优先寻找与 C2 不同、与历史失败方法不重复、能够形成独立计算机算法贡献的方向。

最终选出：

- 第一候选：进入 P57 单 Seed GPU Pilot。
- 第二候选：作为备选。
- 其他候选：明确 STOP 或归档。

**现在开始执行 P56。首先进行历史实验知识库整理和三条研究路线的文献审计，然后完成 CPU 可行性验证。不要只输出研究计划，必须实际执行源码核查、算法去重和候选比较。**