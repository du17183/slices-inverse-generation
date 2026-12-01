# P39：EOS Boundary Branching Decoding——面向 SLICES 结构多样性优化的终止边界双分支探索算法

## 一、研究目标

项目目录：

`@PROJECT_ROOT@`

毕业论文：

《基于深度学习的材料逆向生成》

本阶段研究一个新的自回归生成算法候选：

**EOS Boundary Branching Decoding（EBBD）**

中文：EOS 边界双分支探索解码。

### 研究背景

P30 已经验证：

| 指标 | C0 | C2 |
|---|---:|---:|
| 合理结构 | 83/300 | 247/300 |
| 合理且唯一结构 | 83/300 | 246/300 |
| 几何平均距离 | 0.4512 | 0.3508 |

C2 显著提高了合理结构产出，但降低了几何多样性。

P38 进一步进行了逐 Token 归因和反事实干预：

| 决策 | 超出独立后缀重抽的几何距离增量 | 判定 |
|---|---:|---|
| 节点声明 | +0.026 | 未通过 |
| 第一端点 U | +0.018 | 未通过 |
| 第二端点 V | +0.006 | 未通过 |
| 周期标签 | +0.010 | 未通过 |
| EOS Stop/Continue | **+0.033** | **通过** |

EOS 反事实结果：

- 18 个前缀。
- 9 个权重。
- 8 个权重方向为正。
- 95% CI：[+0.016, +0.051]。
- 辅助几何角度指纹方向一致。
- 合理率点差 −2.8 个百分点，通过预设护栏。
- 同随机流下的 52 对可评价结构均未被 StructureMatcher 判为等价。

这些结果表明，在同一个合法 Prefix 上，分别探索立即终止和继续生成，可能产生不同的三维结构分支。

但 P38 只证明了选定 Prefix 上的局部反事实效应，尚未证明这种策略能够在等预算条件下提高整体合理唯一结构产出。

### 核心研究问题

1. EOS Stop/Continue 双分支是否比同前缀独立重抽产生更大的有效几何覆盖？
2. 双分支是否能够增加合理且唯一的晶体结构？
3. 是否能够增加训练集外合理结构？
4. 是否会显著降低结构合理率？
5. 是否能够在固定 GPU、Token 和 CPU 重构预算下获得实际收益？
6. 是否区别于已有 Diverse Decoding、Branching Search、Stochastic Beam Search 和其他 EOS 分支搜索方法？
7. 能否进一步发展成一种预算感知的自适应 EOS 分支探索算法？

### 本阶段原则

1. 不训练 Transformer。
2. 不修改 MatterGPT Backbone。
3. 不修改 C2 原始规则。
4. 不修改 C0 原始规则。
5. 不修改 Tokenizer。
6. 不放宽 EOS 合法性。
7. 不修改结构重构后端。
8. 不引入 DPP、MBR、MAP-Elites、GRPO 或其他模块。
9. 不使用形成能代理模型作为主要分支选择依据。
10. 只研究 EOS 同时允许 STOP 和 CONTINUE 时的双分支探索。

新目录：

`experiments/P39_eos_boundary_branching/`

P14—P38 历史文件全部只读。

---

# 二、P39-A：历史证据和实现审计

首先读取：

### P30

`experiments/P30_constrained_curriculum/`

重点：

- `reports/P30_constrained_decoding_comparison.md`
- `reports/P30_diversity_analysis.md`
- `reports/P30_parallel_throughput.md`
- 原始生成 Token。
- Checkpoint 对应关系。
- C2 Parser。
- Prefix Graph State。

### P38

`experiments/P38_token_level_diversity_attribution/`

重点：

- `reports/P38_historical_data_audit.md`
- `reports/P38_token_event_manifest.md`
- `reports/P38_probability_space_analysis.md`
- `reports/P38_counterfactual_intervention.md`
- `reports/P38_adaptive_sampling_proposal.md`
- `reports/P38_decision.md`

### P33

`experiments/P33_exact_speculative_decoding/`

重点：

- `reports/P33_distribution_equivalence.md`
- Parser 状态管理。
- EOS 终止。
- Prefix 状态更新。

### P28

`experiments/P28_fudge_mbr/`

重点：

- `reports/P28_P27_C0_readout_reaudit.md`

## A1. Checkpoint 核验

优先使用 P30 已验证的 9 个任务 Checkpoint。

逐个记录：

- Checkpoint SHA256。
- 模型初始化来源。
- 训练 Seed。
- 任务 ID。
- 目标形成能条件。
- 晶系条件。
- Tokenizer。
- Sampling Config。
- C2 版本。
- EOS 处理版本。

不能将不同 Checkpoint、不同任务、不同目标条件混合成一个未分层的统计结果。

需要区分：

- 独立训练 Seed。
- 独立 Checkpoint。
- 不同任务。
- 同一 Checkpoint 下的多个生成请求。

9 个任务 Checkpoint 不应自动等同于 9 个独立训练 Seed。

## A2. EOS 状态机核验

实际读取 C2 源代码。

明确：

1. EOS 何时进入合法候选集合。
2. EOS 合法的前置条件。
3. 是否要求所有已声明节点完成覆盖。
4. 是否要求当前边记录闭合。
5. 是否存在其他终止约束。
6. 同一 Prefix 下是否同时存在合法 EOS 和合法非 EOS Token。
7. 强制 EOS 后如何结束生成。
8. 强制非 EOS 后如何更新 Prefix Graph State。

输出完整状态转移图。

必须确认：

\[
\mathrm{EOS}\in\mathcal V_t^{C2}
\]

并且：

\[
\mathcal V_t^{C2}\setminus\{\mathrm{EOS}\}
\neq\varnothing
\]

只有满足这两个条件的 Prefix 才能进入 P39 的双分支实验。

不能把 EOS 非法的 Prefix 纳入实验。

不能把没有合法非 EOS Token 的 Prefix 强行当作 CONTINUE 分支。

输出：

`reports/P39_eos_state_audit.md`

---

# 三、P39-B：建立全新的 EOS 决策前缀集合

本阶段最重要的实验设计要求：

**不能只重复使用 P38 已经选出的 18 个前缀。**

这些前缀已经参与过机制分析，存在选择偏差风险。

必须建立新的独立 Prefix Cohort。

## B1. 新 Prefix 的来源

使用冻结 MatterGPT Checkpoint 和原始 C2 解码。

从头生成新的父请求。

在自然生成过程中记录所有满足以下条件的决策位置：

1. 当前 Prefix 能够被官方 SLICES Parser 解析。
2. C2 当前状态有效。
3. EOS 是合法 Token。
4. 至少存在一个合法非 EOS Token。
5. 当前结构尚未输出 EOS。
6. 当前状态可以正确保存和恢复。
7. 不存在 Parser 错误。

在所有符合条件的位置中抽取实验 Prefix。

## B2. 防止前缀选择偏差

不能只选择：

- 最容易产生合理结构的 Prefix。
- EOS 概率最高的 Prefix。
- P38 已经观察到高几何差异的 Prefix。
- 最容易通过重构的 Prefix。

应按以下维度分层：

- Checkpoint。
- 任务。
- 训练 Seed。
- Prefix 长度。
- 已声明节点数。
- 已完成边数量。
- EOS 概率区间。
- 当前图闭合状态。

每个父请求原则上只抽取一个 EOS 决策位置作为主要统计单位，避免同一请求中的多个 Prefix 造成伪重复。

如果一个父请求包含多个合格位置，可以在预先规定的规则下随机抽取其中一个。

其他位置保留为辅助分析。

## B3. 数据分割

建立：

- Pilot Prefix Set。
- Confirmatory Prefix Set。

Pilot 集用于代码调试和参数选择。

Confirmatory 集必须独立生成，不得用于调整分支策略。

P38 的 18 个前缀仅用于历史对照，不纳入主要确认性统计。

## B4. Prefix Manifest

每个 Prefix 保存：

- Prefix ID。
- Parent Request ID。
- Checkpoint ID。
- Task ID。
- Training Seed。
- Sampling Seed。
- Condition ID。
- 原始 Token ID。
- Prefix 长度。
- Prefix Graph State。
- C2 Legal Mask。
- EOS Logit。
- EOS Probability。
- 合法非 EOS 候选数。
- 非 EOS 概率质量。
- 原始 Sampling 配置。
- Parser 状态哈希。

所有 Prefix 必须能够通过独立重放恢复相同状态。

输出：

`reports/P39_prefix_cohort_audit.md`

---

# 四、P39-C：定义四种实验方法

这是本阶段的核心比较。

四种方法必须使用相同的 Checkpoint、条件分布和结构重构标准。

## B0：Native C2 Sampling

原始 C2 自回归生成。

从正常初始条件开始，不进行任何额外分支探索。

作用：

衡量原始 C2 的整体生成质量和计算效率。

每个目标条件生成与其他方法相同数量的请求。

## B1：Same-prefix Independent Resampling

同一个 EOS 决策 Prefix，独立采样两个后缀。

具体：

1. 恢复相同 Prefix。
2. 恢复相同 C2 Parser 状态。
3. 使用原始 C2 采样分布生成后缀 A。
4. 使用独立 Sampling Random Seed 生成后缀 B。
5. 两个后缀均完整执行 C2。
6. 分别重构和评价。

两个分支都使用原始 C2 目标分布。

作用：

这是最重要的对照。

它回答：

如果只是在相同 Prefix 上重复采样两次，不做 EOS 干预，能获得多少几何多样性？

## B2：EOS Stop/Continue Branching

同一个 EOS 决策 Prefix，强制探索两个合法分支。

### 分支 A：STOP

直接输出 EOS。

要求：

- 当前 EOS 必须属于 C2 合法候选。
- 正确提交 EOS。
- 正确结束序列。
- 不保留 EOS 后续写 Token。
- 执行完整 SLICES Parsing。
- 执行 CIF Reconstruction。
- 执行合理结构评价。

注意：

EOS 合法不意味着最终三维结构一定合理。

所有失败结果都必须保留。

### 分支 B：CONTINUE

从当前 Prefix 继续生成。

第一步必须从合法非 EOS Token 集合中选择。

设原始 C2 目标分布为：

\[
p_t(v)
\]

定义：

\[
\mathcal V_{\mathrm{continue}}
=
\mathcal V_t^{C2}\setminus\{\mathrm{EOS}\}
\]

CONTINUE 的首 Token 分布定义为：

\[
\boxed{
p_{\mathrm{continue}}(v)
=
\frac{p_t(v)}
{1-p_t(\mathrm{EOS})}
}
\]

其中：

\[
v\in\mathcal V_{\mathrm{continue}}
\]

采样一个合法非 EOS Token 后：

1. 更新 Prefix Graph State。
2. 继续执行原始 C2。
3. 后续所有 Token 使用原始 C2 Sampling。
4. 直到合法 EOS 或其他既定终止条件。
5. 执行完整结构重构和评价。

不能在 CONTINUE 分支中进一步人为限制其他 Token。

不能在后续生成中持续禁止 EOS。

本阶段每个 Prefix 只进行一次 Stop/Continue 双分支，不进行递归分支扩展。

## B3：Independent Native C2 Requests

从相同目标条件和 Checkpoint 出发，独立执行两个完整 C2 请求。

不共享 EOS Prefix。

作用：

排除共享前缀本身对几何距离的影响。

该组用于辅助分析，主要比较仍然是 B2 对 B1。

---

# 五、P39-D：概率分布和算法边界

必须明确：

B0、B1、B3 使用原始 C2 Sampling Distribution。

B2 是受控反事实分支探索。

B2 强制：

- 一条分支 STOP。
- 一条分支 CONTINUE。

因此它不再服从原始 C2 的单次采样概率分布。

不能声称 B2 与原始 C2 分布等价。

也不能将其描述为精确投机采样。

### 保存分支概率

每个 Prefix 必须保存：

\[
p_{\mathrm{EOS}}
=
p_t(\mathrm{EOS})
\]

\[
p_{\mathrm{continue}}
=
1-p_t(\mathrm{EOS})
\]

以及：

- EOS 原始 Logit。
- EOS Probability。
- 合法非 EOS 概率质量。
- 合法非 EOS 候选数。
- CONTINUE 条件分布。
- 首个 CONTINUE Token。
- STOP 分支结果。

### 概率权重分析

B2 产生的两个分支是有目的地构造的候选集合。

不能直接把它们当作两个独立的原始 C2 随机样本。

如果后续需要估计原始 C2 分布下的期望结果，必须单独设计重要性权重，并验证其数学正确性。

本阶段不要求使用重要性权重。

主要研究固定预算下的多样化搜索效果。

输出：

`reports/P39_branch_probability_audit.md`

---

# 六、P39-E：主要实验设计

## E1. Pilot

先使用：

**128 个独立 EOS Prefix Units。**

这些 Prefix 必须来自新生成的父请求，并在 Checkpoint、任务、Seed 和 EOS 概率区间上进行分层。

每个 Prefix：

- B1 产生两个独立后缀。
- B2 产生一个 STOP 和一个 CONTINUE。

因此：

128 个 Prefix 对应：

- B1：256 个候选。
- B2：256 个候选。

B0、B3 额外建立相同条件下的独立 C2 参考请求。

所有候选必须保存原始 Token 和重构结果。

## E2. 正式实验规模

如果 Pilot 通过：

正式实验采用至少：

- 3 个独立训练 Seed。
- 每个 Seed 300—500 个独立 Prefix Units。
- 每个 Prefix 对应 B1 两个候选、B2 两个候选。

优先使用 500 个 Prefix Units/Seed。

如果资源不足，最低 300 个/Seed。

正式样本量应结合 Pilot 的配对差异和前缀内相关性进行功效分析。

不能简单将两个分支结果视为完全独立样本。

如果结果方向不一致或置信区间过宽，可按照预先冻结的最大样本量规则扩展。

不得因为结果不显著而无限增加请求。

## E3. Checkpoint 设计

优先使用 P30 的 9 个已验证 Checkpoint。

需要明确其对应关系：

- 任务。
- 训练 Seed。
- Checkpoint。

优先覆盖三个独立训练 Seed 和全部主要任务。

如果某些 Checkpoint 不属于独立训练 Seed，不能将它们作为独立训练重复。

主要确认性统计以 Prefix Pair 和训练 Seed 分层。

## E4. 配对 Sampling

B1 与 B2 必须使用相同 Prefix。

目标条件完全一致。

结构解析后端完全一致。

Sampling 参数完全一致。

对于 B1 的两个独立后缀和 B2 的 STOP/CONTINUE 分支，分别保存随机数种子。

不能只挑选成功的配对 Prefix。

所有生成成功和失败的候选都必须进入统计。

---

# 七、P39-F：核心评价指标

本阶段必须同时评价分支差异、结构质量和整体覆盖。

不能只报告两个分支之间的几何距离。

## F1. 主要指标一：Pairwise Geometric Distance

对于同一 Prefix 产生的两个候选：

\[
D_{\mathrm{pair}}
=
d(S_A,S_B)
\]

分别计算：

- B1 独立后缀重抽。
- B2 EOS Stop/Continue。

主要比较：

\[
\boxed{
\Delta D
=
D_{\mathrm{B2}}-D_{\mathrm{B1}}
}
\]

使用 Prefix 配对 Bootstrap 计算 95% CI。

结构无法重构时，几何距离无法计算。

因此必须同时报告双分支联合合理率，不能只在两个分支都成功的样本上报告距离而忽略失败样本。

## F2. 主要指标二：合理唯一结构产出

对于相同候选预算，统计：

- 合理结构数量。
- 合理唯一结构数量。
- 新增独立结构数量。
- 训练集外合理唯一结构数量。

重点比较：

\[
N_{\mathrm{unique,reasonable}}^{B2}
-
N_{\mathrm{unique,reasonable}}^{B1}
\]

必须使用 StructureMatcher 和 P30 冻结结构指纹。

不能只根据字符串不同判断结构唯一。

## F3. 主要指标三：几何覆盖

统计：

1. 平均两两几何指纹距离。
2. 平均最近邻距离。
3. 几何结构簇数量。
4. 几何覆盖率。
5. 独立角度指纹距离。
6. 训练集外结构覆盖。

对于不同方法，必须比较相同数量的合理唯一结构。

如果一个方法只因为输出更多候选而拥有更高平均几何距离，需要通过等数量下采样复核。

不能只报告未归一化的总候选集合距离。

## F4. 结构质量护栏

必须报告：

- Syntax Validity。
- Parse Success。
- Reconstruction Success。
- Reasonable Structure Rate。
- 两个分支的联合合理率。
- STOP 分支合理率。
- CONTINUE 分支合理率。

预注册合理率非劣效护栏：

**B2 相对 B1 的合理结构率下降不得超过 5 个百分点。**

使用配对置信区间评价。

不能仅看点估计。

## F5. 新颖性

统计：

- 与训练集的 StructureMatcher 匹配率。
- 训练集外合理唯一结构数量。
- 新颖结构比例。
- 与历史生成结构的最近邻距离。

必须防止：

同一晶体的不同 SLICES 等价表示被错误计为新颖结构。

## F6. 条件评价

形成能代理模型只作为辅助评价。

报告：

- Formation Energy Proxy MAE。
- Target Hit Rate。
- 合理结构中的代理命中率。

不能使用代理命中作为 B2 分支选择的主要奖励。

不能将代理结果表述为 DFT 验证。

## F7. 计算效率

分别统计：

- GPU 前向次数。
- GPU 生成时间。
- 生成 Token 数。
- CPU Parser 时间。
- CIF Reconstruction 时间。
- StructureMatcher 时间。
- 总墙钟时间。
- CPU Worker 数量。

核心指标：

\[
Q_{\mathrm{unique}}
=
\frac{N_{\mathrm{reasonable,unique}}}
{T_{\mathrm{wall}}}
\]

同时报告：

- Equal Candidate Budget。
- Equal Token Budget。
- Equal Target Forward Budget。
- Equal Wall-clock Budget。

EOS STOP 分支天然不需要继续生成，因此不能只按请求数比较。

必须报告节省的 Token 和计算时间。

---

# 八、P39-G：统计与偏差控制

本阶段的统计单位以独立 Prefix Unit 为主。

### G1. 配对统计

B1 与 B2 使用同一 Prefix。

所有主要差异采用配对分析。

置信区间按 Prefix Unit Bootstrap。

### G2. 分层统计

至少按照：

- Training Seed。
- Task。
- Checkpoint。
- EOS Probability Bin。
- Prefix Length Bin。
- 节点数量。

分别报告。

### G3. 伪重复控制

同一 Prefix 的多个分支不是独立 Prefix。

同一父请求的多个 EOS 决策也不是完全独立请求。

主要分析每个父请求最多贡献一个 Prefix Unit。

如果辅助分析使用多个 Prefix，必须按 Parent Request 聚类。

### G4. 多重比较

预先指定主要指标：

1. B2 相对 B1 的 Pairwise Geometric Distance。
2. B2 相对 B1 的合理唯一结构产出。
3. B2 相对 B1 的合理结构率非劣效。

其他分析作为次要指标。

多组 EOS Probability 分层分析采用合理的多重比较校正。

不能只挑选效果最好的 EOS 概率区间报告。

### G5. 独立 Seed

正式实验至少使用三个独立训练 Seed。

每个 Seed 单独报告。

不能将三个 Seed 的所有请求合并后隐藏 Seed 间差异。

如果三个 Seed 方向不一致，必须标记 INCONCLUSIVE 或 STOP。

---

# 九、P39-H：进一步的自适应 EOS 分支研究

本阶段首先只验证固定双分支。

如果固定双分支通过，再研究自适应分支调度。

不允许一开始就加入多个动态参数。

## H1. EOS 概率分析

记录：

\[
p_{\mathrm{EOS}}
\]

分析不同 EOS 概率下，Stop/Continue 的收益是否不同。

候选分层：

- 低 EOS 概率。
- 中等 EOS 概率。
- 高 EOS 概率。

分界点只使用 Pilot 集确定并冻结。

Confirmatory 集不得用于选择阈值。

## H2. 候选算法：Budget-aware EOS Branching

研究：

根据 EOS 概率和剩余计算预算，决定是否执行 Stop/Continue 双分支。

候选逻辑：

- 如果 EOS 概率极低，可能不值得探索 STOP。
- 如果 EOS 概率极高，可能不值得探索 CONTINUE。
- 如果两个动作都有实际概率质量，可以考虑同时探索。

但这只是候选机制。

必须通过独立数据验证。

不能只根据直觉设定阈值。

## H3. 与固定双分支比较

如果固定双分支通过，再比较：

- 原始 C2。
- 固定 Stop/Continue 双分支。
- EOS 概率门控分支。
- 固定预算下的自适应分支。

重点评价：

- 几何覆盖。
- 合理唯一结构。
- 分支成本。
- 每分钟有效唯一结构。

本阶段不允许为了增加分支数量而无限扩大计算预算。

---

# 十、P39-I：算法新颖性审计

必须检索和比较：

1. Diverse Decoding。
2. Diverse Beam Search。
3. Stochastic Beam Search。
4. Branching Decoding。
5. Tree-based Sampling。
6. Lookahead Decoding。
7. EOS-aware Search。
8. Adaptive Computation。
9. Quality-Diversity Search。
10. Grammar-Constrained Branching。

重点检查：

- 是否已有方法显式探索 EOS 与继续生成两个分支？
- 是否已有方法在同一个 Prefix 上强制终止和继续？
- 是否已有基于 EOS 概率的动态分支调度？
- P39 与普通多样化采样有什么区别？
- P39 是否只是对合法 EOS 进行一次简单枚举？
- 是否有明确的预算控制机制？
- 是否有新的理论或实验贡献？

不能将普通 Stop/Continue 枚举直接宣称为原创。

如果 P39 仅证明这一策略在 SLICES 上有效，可以定位为：

**SLICES-aware EOS Boundary Branching Strategy。**

如果进一步设计了有实验依据的预算感知分支调度，并且优于普通 Branching Search，才考虑作为独立算法创新。

输出：

`reports/P39_novelty_audit.md`

---

# 十一、P39-J：执行顺序

严格按照以下阶段执行。

## 第一阶段：CPU 实现审计

完成：

- EOS 状态机。
- Prefix 恢复。
- STOP 分支。
- CONTINUE 条件分布。
- 首 EOS 读取。
- 分支状态隔离。
- 随机种子控制。

不启动正式生成。

## 第二阶段：新 Prefix Cohort

从冻结 Checkpoint 生成独立父请求。

抽取满足 EOS 与非 EOS 同时合法的 Prefix。

完成 Pilot 和 Confirmatory 数据隔离。

## 第三阶段：单 Seed Pilot

使用 128 个独立 Prefix Units。

比较：

- B0 Native C2。
- B1 Same-prefix Resampling。
- B2 EOS Stop/Continue。
- B3 Independent C2 Requests。

完成所有结构重构和几何评价。

## 第四阶段：Pilot 决策

如果 B2：

- 优于 B1 的几何距离。
- 合理率通过非劣效护栏。
- 合理唯一结构有正向信号。
- 计算成本合理。

才进入正式实验。

如果只提高分支间距离，却没有提高候选集合的整体几何覆盖，STOP。

如果只增加字符串差异，没有增加三维结构差异，STOP。

## 第五阶段：三个 Seed 正式验证

Pilot 通过后：

- Seed 42。
- Seed 43。
- Seed 44。

每个 Seed 300—500 个 Prefix Units。

目标优先使用 500。

正式实验不得根据中间结果随意改变算法。

## 第六阶段：自适应分支调度

只有固定双分支通过后，才研究 EOS 概率门控和预算感知分支。

## 第七阶段：论文贡献判断

独立比较：

- C2 原始结构约束。
- 固定 EOS 双分支。
- 自适应 EOS 双分支。

明确区分已有算法迁移、工程实现和真正新增机制。

---

# 十二、P39-K：资源安排

首先检查：

```bash
nvidia-smi
lscpu
free -h
df -h
```

不得终止其他任务。

### CPU 阶段

优先完成：

- Prefix Cohort 构建。
- EOS 合法状态恢复。
- 分支调度模拟。
- 数据配对。
- 统计设计。

### GPU 推理阶段

只使用冻结 Checkpoint。

不训练 MatterGPT。

不训练 Draft Model。

不更新任何参数。

允许并行执行多个分支，但必须保证每个分支的 KV Cache 和 Parser State 相互隔离。

### CPU 重构阶段

优先复用 P17/P30 已验证的并行结构重构流水线。

固定 Worker 数量，并报告实际 CPU 资源。

### 预算

Pilot 先执行 128 个 Prefix Units。

正式实验至少 300 个 Prefix Units/Seed，优先 500 个。

如果实际计算成本超出预算，先报告成本，不得只缩减 B2 的评价样本而保留其他方法的完整样本。

---

# 十三、P39-L：交付物

建立：

`experiments/P39_eos_boundary_branching/`

生成：

1. `reports/P39_eos_state_audit.md`
2. `reports/P39_prefix_cohort_audit.md`
3. `reports/P39_branch_probability_audit.md`
4. `reports/P39_cpu_implementation_audit.md`
5. `reports/P39_pilot_results.md`
6. `reports/P39_paired_branch_comparison.md`
7. `reports/P39_geometric_diversity_analysis.md`
8. `reports/P39_structure_validity_analysis.md`
9. `reports/P39_novelty_analysis.md`
10. `reports/P39_throughput_analysis.md`
11. `reports/P39_novelty_audit.md`
12. `reports/P39_decision.md`
13. `reports/P39_experiment_summary.csv`

所有实验保存：

- Prefix Manifest。
- Parent Request Manifest。
- Checkpoint SHA256。
- C2 Parser State。
- C2 Legal Mask。
- EOS Probability。
- STOP Branch Token。
- CONTINUE Branch Token。
- 每个分支的随机数种子。
- 原始 Token ID。
- 首 EOS 截断结果。
- CIF。
- StructureMatcher 结果。
- 几何指纹。
- 逐样本失败记录。
- 统计脚本。
- SHA256 清单。

---

# 十四、最终必须回答的问题

1. 新生成的 Prefix 是否复现 P38 的 EOS 反事实效应？
2. B2 是否优于 B1？
3. EOS 双分支是否提高合理唯一结构数量？
4. 是否提高整体几何覆盖，而不只是分支间距离？
5. 是否增加训练集外合理结构？
6. STOP 分支合理率是多少？
7. CONTINUE 分支合理率是多少？
8. 是否存在 EOS 概率区间依赖？
9. 是否优于独立 C2 请求？
10. 是否优于相同前缀独立重抽？
11. 是否保持结构合理率非劣效？
12. 是否提高每分钟合理且唯一结构产出？
13. 是否具有区别于已有 Branching Search 的技术贡献？
14. 是否值得进入自适应 EOS 分支调度研究？
15. 是否有资格成为硕士论文第二个核心算法创新？

---

# 十五、严格执行纪律

1. P14—P38 历史文件只读。
2. 不覆盖历史 Checkpoint。
3. 不修改 C2 原始规则。
4. 所有序列使用 P28 修复后的首 EOS 读取。
5. 不使用 P38 的 18 个选定前缀作为主要确认性数据。
6. 不只选择容易成功的 EOS Prefix。
7. 每个父请求原则上只贡献一个主要 Prefix Unit。
8. 不把 9 个 Checkpoint 自动视为 9 个独立训练 Seed。
9. B1 必须使用两个独立 C2 后缀。
10. B2 必须严格执行 STOP 与 CONTINUE 两种分支。
11. CONTINUE 的首 Token 使用合法非 EOS 条件分布。
12. CONTINUE 后续恢复原始 C2。
13. 不允许强制分支后宣称原始采样分布保持不变。
14. 不允许丢弃失败分支。
15. 不只报告两个分支之间的距离。
16. 必须同时报告合理率和整体结构覆盖。
17. 不把字符串不同等同于三维结构不同。
18. 不使用形成能代理模型决定分支。
19. 不通过增加候选数量制造多样性收益。
20. 不只报告最佳 Seed。
21. 不通过修改合理性护栏制造 GO 结果。
22. 如果 B2 不优于 B1，正式停止当前固定双分支配置。

**本阶段最高优先级：在全新的、未参与 P38 选择的 EOS 合法 Prefix 上，验证 Stop/Continue 双分支能否在相同计算预算下，真正增加合理、唯一、训练集外的三维晶体结构。**

现在开始执行 P39。