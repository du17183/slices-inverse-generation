# P46：K=2 Multi-Token Prediction 三种子独立复核与算法创新性验证

## 一、研究目标

项目：

`@PROJECT_ROOT@`

毕业论文：

《基于深度学习的材料逆向生成》

本阶段重点：

**Multi-Token Prediction for SLICES-based Autoregressive Generation**

研究方向：

- Transformer 架构优化。
- Multi-Token Prediction。
- Future Token Prediction。
- 多步自回归监督。
- 结构化序列生成。
- 数据效率与生成质量优化。

### 1. P45 历史结果

P45 已完成单 Seed 实验。

核心结果：

| 方法 | C0 合理唯一/300 | C2 合理唯一/300 | C2 形成能代理 MAE |
|---|---:|---:|---:|
| M0 冻结 MatterGPT | 136 | 277 | 0.5599 |
| M1 同曝光 MLE | 174 | 252 | 0.4053 |
| M2 参数匹配 MLE | 173 | 244 | 0.3811 |
| MTP K=3 | 142 | 282 | 0.5042 |
| **MTP K=2** | **153** | **284** | **0.4138** |
| K=3 等 FLOPs | 130 | 279 | 0.4567 |
| EA1 事件对齐 | 132 | 276 | 0.4842 |

当前判断：

- K=3：STOP。
- EA1：STOP。
- K=2：保留为待验证候选。
- Mamba-2 Hybrid：后续备选。
- Latent Generation：后续备选。

### 2. K=2 的正向证据

相对冻结 MatterGPT：

- C0 合理唯一结构增加 17 个。
- C2 合理唯一结构增加 7 个。
- C2 形成能代理 MAE 从 0.5599 降至 0.4138。

相对同曝光 MLE：

- C2 合理唯一结构增加约 10 个百分点。
- C0 合理唯一结构减少 21 个。

相对冻结模型：

- C2 训练集外合理唯一结构从 274 降到 250。

这说明 K=2 可能提高受约束生成的结构产出，但同时可能损害无约束生成和新颖性。

不能只报告 C2 的正向结果。

### 3. 本阶段核心研究问题

1. K=2 的生成收益能否在三个独立训练 Seed 上复现？
2. K=2 是否真正优于同曝光 MLE？
3. K=2 是否优于参数量匹配 MLE？
4. K=2 是否只是提高 C2 下的结构合法性？
5. K=2 是否造成训练集结构记忆或生成分布集中？
6. K=2 能否在不显著损害 C0 的前提下提高 C2 结构产出？
7. K=2 是否提高每分钟合理且唯一的三维结构数量？
8. K=2 是否具有足够明确的计算机算法贡献？

本阶段只验证 K=2。

不重新训练 K=3。

不重新训练 EA1。

不引入 Mamba。

不引入 VAE。

不增加新的 Event Loss。

---

# 二、P46-A：P45 源码、权重与结果审计

首先读取：

`experiments/P45_advanced_sequence_architecture/`

重点文件：

- `reports/P45_decision.md`
- `reports/P45_mtp_architecture.md`
- `reports/P45_mtp_implementation_audit.md`
- `reports/P45_training_curves.md`
- `reports/P45_mtp_pilot_results.md`
- `reports/P45_C0_C2_generation_results.md`
- `reports/P45_diversity_analysis.md`
- `reports/P45_compute_efficiency.md`
- `reports/P45_novelty_audit.md`
- `reports/P45_experiment_summary.csv`

同时读取：

- P17 M1 初始化权重。
- P30 C2 强基线。
- P28 首 EOS 修复。
- P45 K=2 完整训练配置。
- P45 K=2 训练日志。
- P45 K=2 Checkpoint。
- P45 MLE 对照权重。

### A1. 训练配置核查

完整记录 P45 K=2：

- Backbone 初始化。
- MTP Head 数量。
- K 值。
- 辅助 Loss 权重。
- LM Head 是否共享。
- 预测头是否独立。
- Optimizer。
- Learning Rate。
- Warmup。
- Batch Size。
- Gradient Accumulation。
- Weight Decay。
- Gradient Clipping。
- Precision。
- Scheduler。
- 训练更新数。
- 有效监督 Token。
- 实际 GPU Hours。

不得根据生成结果重新调整 K=2 的配置。

本阶段必须冻结 P45 的 K=2 原始实现。

### A2. 结果对账

重点复核：

1. K=2 C0 相对 MLE 的差异。
2. K=2 C2 相对 MLE 的差异。
3. K=2 C2 相对冻结 M0 的差异。
4. 形成能代理 MAE。
5. 训练集外唯一结构数量。
6. 几何多样性。
7. 每分钟合理唯一结构。

如果报告表格和原始 CSV 存在差异，以逐样本原始记录为准，重新计算并保留旧报告。

### A3. 初始化一致性

所有正式训练 Seed 都从同一个冻结基础 Checkpoint 开始。

基础 Backbone SHA256 必须一致。

新增 MTP Head 按对应训练 Seed 初始化。

不能将 P45 的 K=2 已训练权重直接作为三个 Seed 的共同初始化。

三个 Seed 必须独立训练。

输出：

`reports/P46_historical_audit.md`

---

# 三、P46-B：冻结三个实验臂

本阶段只比较以下方法。

| 编号 | 方法 | 作用 |
|---|---|---|
| M0 | 冻结 MatterGPT | 原始能力参考 |
| M1 | 同曝光 MLE | 主要强基线 |
| M2 | 参数匹配 MLE | 排除新增参数量影响 |
| M3 | K=2 MTP | 核心候选 |

M0 不进行训练。

M1、M2、M3 分别训练三个独立 Seed。

### B1. M1：同曝光 MLE

使用原始 Next Token Prediction。

\[
L_{\mathrm{MLE}}
=
-\sum_t\log P_\theta(s_{t+1}|s_{\leq t},c)
\]

训练输入、监督 Token 和数据顺序与 M3 尽可能一致。

### B2. M2：参数匹配 MLE

使用 P45 已经验证的参数量匹配方案。

新增参数必须真实参与 Next Token Prediction。

不能增加不参与计算的虚设参数。

必须保证：

- 参数量接近 M3。
- 初始化规则合理。
- Backbone 起点相同。
- 训练数据相同。
- 训练预算相同。

### B3. M3：K=2 MTP

严格复用 P45 K=2 实现。

\[
L_{\mathrm{MTP2}}
=
L_{\mathrm{next}}
+
\lambda L_{\mathrm{future2}}
\]

其中：

\[
L_{\mathrm{next}}
=
-\sum_t\log P(s_{t+1}|s_{\leq t},c)
\]

\[
L_{\mathrm{future2}}
=
-\sum_t\log P(s_{t+2}|s_{\leq t},c)
\]

具体预测头、Loss 权重、归一化和输出层共享方式，全部沿用 P45 实际代码。

不得自行修改为 EA1。

不得新增第三预测头。

不得在 P46 中尝试新的动态 Loss 权重。

### B4. 推理方式

三个训练模型推理时统一只使用原始 Next Token Prediction Head。

MTP Future Head 不参与生成。

这样可以隔离：

训练目标变化对 Backbone 的影响。

本阶段不研究 MTP 推测解码或批量 Token 提交。

---

# 四、P46-C：三个独立训练 Seed

正式训练 Seed：

- Seed 42。
- Seed 43。
- Seed 44。

### C1. 初始化协议

三个 Seed 均从同一个基础 MatterGPT Checkpoint 开始。

每个 Seed 内：

- M1、M2、M3 使用相同的 Backbone 初始化。
- 数据 Batch 顺序尽可能匹配。
- 优化器配置相同。
- 学习率策略相同。
- 训练预算相同。

不同 Seed 的差异包括：

- 数据打乱顺序。
- Dropout 随机性。
- 新增参数初始化。
- 训练随机性。

注意：

不要让三个 Seed 直接加载同一个 P45 MTP K=2 训练完成权重。

### C2. 训练预算

P46 采用 P45 已经验证的训练配置。

优先使用 P45 实际有效监督 Token 预算。

如果 P45 有多个训练 Checkpoint，优先使用预先冻结的最终训练预算。

不得根据 P46 中间生成结果挑选训练步数。

训练预算同时报告：

1. Optimizer Updates。
2. 原始输入 Token 数量。
3. Next Token 监督位置数量。
4. Future Token 监督位置数量。
5. 总有效监督 Token。
6. GPU Hours。
7. 训练 FLOPs 估计。
8. 峰值显存。

### C3. 公平性

主比较：

Equal Original Token Exposure。

即三个训练臂看到相同数量的原始训练序列 Token。

辅助比较：

Equal GPU Hours。

利用训练过程中的 Checkpoint 曲线，选取相近计算成本的模型进行对照。

如果不能严格匹配，必须如实说明。

不能只报告 Equal Updates。

不能把 MTP 额外预测的未来标签数量等同于额外原始数据曝光量。

### C4. 训练日志

每个 Seed、每个实验臂独立记录：

- Training Loss。
- Validation Next Token NLL。
- Validation Full Sequence NLL。
- Long Sequence NLL。
- EOS NLL。
- MTP Future Token NLL。
- Gradient Norm。
- Learning Rate。
- GPU Memory。
- GPU Hours。

注意：

不同目标函数的总 Loss 不直接比较。

统一比较原始 Next Token NLL。

输出：

`reports/P46_training_results.md`

---

# 五、P46-D：重点分析 K=2 的结构记忆和新颖性问题

这是 P46 必须重点增加的分析。

P45 已经发现：

K=2 的 C2 合理唯一结构产出提高，但训练集外合理唯一结构减少。

因此必须研究收益究竟来自：

- 更好地学习结构规律。
- 更容易复现训练集中的常见结构。
- 对某些结构模式产生过度偏好。

### D1. 结构近邻分析

对每个生成结构：

计算与训练集最近的结构距离。

分为：

1. StructureMatcher 完全匹配。
2. 几何指纹高度相似。
3. 中等相似。
4. 明显不同。

同时检查：

- SLICES 字符串相似度。
- 结构事件序列相似度。
- 三维几何指纹距离。

不能只用字符串编辑距离判断新颖性。

### D2. 训练集外合理唯一结构

主要指标：

\[
R_{\mathrm{novel}}
=
\frac{
N_{\mathrm{reasonable,unique,outside\ train}}
}{
N_{\mathrm{all\ requests}}
}
\]

同时报告：

\[
R_{\mathrm{valid}}
=
\frac{
N_{\mathrm{reasonable,unique}}
}{
N_{\mathrm{all\ requests}}
}
\]

不能只报告生成成功结构中的新颖性比例。

### D3. 组成和结构分布

比较：

- 元素组成分布。
- 晶系分布。
- 节点数量分布。
- 边数量分布。
- 序列长度分布。
- 几何结构簇分布。

检查 K=2 是否更加集中在训练集中的高频结构模式。

### D4. 多样性

使用 P30 冻结指纹参数。

报告：

- 平均两两距离。
- 平均最近邻距离。
- 几何簇数量。
- 结构唯一数量。
- 训练集外唯一结构。

使用独立角度指纹作为辅助。

不能修改距离参数来提高 K=2 的结果。

输出：

`reports/P46_novelty_and_memorization_analysis.md`

---

# 六、P46-E：生成评价设计

这是本阶段最重要的部分。

### E1. 生成请求规模

每个训练 Seed、每个训练方法：

- C0：500 条。
- C2：500 条。

M0 冻结模型也进行三个独立 Sampling Seed 区块，每个区块：

- C0：500 条。
- C2：500 条。

因此：

训练模型：

\[
3\text{ methods}
\times3\text{ seeds}
\times2\text{ decoding}
\times500
=
9000
\]

冻结 M0：

\[
3\text{ sampling blocks}
\times2\text{ decoding}
\times500
=
3000
\]

总计目标：

\[
\boxed{12000\text{ generation requests}}
\]

资源不足时最低：

每个训练 Seed、每臂、每种解码 300 条。

最低规模必须在生成前确定，不能根据中间结果选择性缩减某一方法。

### E2. 配对条件

所有方法使用相同的：

- 目标形成能条件。
- 晶系条件。
- Sampling 参数。
- Sampling Seed。
- Tokenizer。
- C0/C2 规则。
- CIF 重构后端。
- StructureMatcher。
- 首 EOS 读取。

不同训练 Seed 作为独立训练重复。

M0 的三个区块只是独立采样重复，不得称为三个训练 Seed。

### E3. 首 EOS 读取

统一使用 P28 修复后的规则：

1. 找到首个 EOS。
2. 截断 EOS 后续写。
3. 删除 Padding。
4. 正确保留终止前 Token。
5. 执行 SLICES 解析。
6. 执行结构重构。

所有生成失败必须保留。

### E4. 评价指标

每个训练 Seed 单独报告：

**结构有效性**

- Syntax Validity。
- Parse Success。
- Reconstruction Success。
- Reasonable Structure Rate。

**结构产出**

- Reasonable Unique Structures。
- Training-set-excluded Unique Structures。
- Unique Structures / All Requests。

**几何多样性**

- Mean Pairwise Distance。
- Mean Nearest Neighbor Distance。
- Geometry Cluster Count。

**条件控制**

- Formation Energy Proxy MAE。
- Target Hit Rate。
- 合理结构内代理命中率。

明确标记为代理评价，不能当作 DFT 结果。

**生成效率**

- GPU Decode Time。
- CPU Reconstruction Time。
- StructureMatcher Time。
- Total Wall-clock Time。
- Reasonable Unique Structures / Minute。

### E5. CPU 重构公平性

P45 的吞吐受到 CPU 重构耗时影响。

本次必须固定：

- CPU Worker 数量。
- CPU 核数。
- 重构进程配置。
- StructureMatcher 配置。
- 数据缓存策略。

不同方法的评价顺序随机化或交替化。

至少重复三次端到端计时。

分别报告：

- GPU 生成吞吐。
- CPU 重构吞吐。
- 完整流水线吞吐。

不能将 CPU 缓存或 Worker 差异误认为模型生成速度提升。

输出：

`reports/P46_generation_results.md`

---

# 七、P46-F：预先冻结主要比较与统计门槛

必须在正式生成前写入：

`reports/P46_preregistered_analysis.md`

### F1. 第一主要比较

K=2 MTP 对比同曝光 MLE。

主要指标：

C2 合理唯一结构/全部请求。

同时评价：

- C0 合理唯一结构。
- 训练集外合理唯一结构。
- 几何多样性。
- 形成能代理 MAE。

### F2. 第二主要比较

K=2 MTP 对比参数匹配 MLE。

目的是排除新增预测参数量带来的收益。

### F3. 第三主要比较

K=2 MTP 对比冻结 MatterGPT。

目的是判断训练后是否真正改善原始模型能力。

### F4. 置信区间

分别报告：

- Seed 42。
- Seed 43。
- Seed 44。
- 三 Seed 汇总。

使用按训练 Seed 和请求配对分层的统计方法。

合理唯一结构是集合级指标。

Bootstrap 时必须重新执行结构去重，不能简单把每个请求当作独立的唯一性 Bernoulli 观测。

训练 Seed 数量只有三个，因此不能仅依赖合并后的数万请求得到过窄的置信区间。

### F5. 多样性护栏

相对同曝光 MLE：

几何多样性原则上至少保留 90%。

训练集外合理唯一结构不能出现明显退化。

如果结构有效率增加，但训练集外结构明显减少，必须报告这是质量与新颖性的权衡。

### F6. 属性护栏

形成能代理 MAE 不得出现超过 0.05 eV/atom 的明显恶化。

代理模型的不确定性和适用范围必须同时报告。

### F7. GO / STOP

GO：

- 三个训练 Seed 方向基本一致。
- K=2 优于同曝光 MLE。
- K=2 优于参数匹配 MLE。
- C2 合理唯一结构收益可信。
- 几何多样性通过护栏。
- 新颖性没有明显退化。
- 端到端效率合理。

CONDITIONAL GO：

- C2 生成有稳定正向信号。
- 但某些辅助指标或统计区间仍不充分。
- 允许一次有明确目的的独立复核。

STOP：

- K=2 不优于同预算 MLE。
- 收益只存在于单个 Seed。
- C2 收益主要来自训练集结构记忆。
- C0 生成持续明显退化。
- 几何多样性明显下降。
- 形成能代理 MAE 严重退化。
- 参数匹配 MLE 可以获得相同收益。

INCONCLUSIVE：

- 三个 Seed 方向不一致。
- 样本量不足。
- 置信区间过宽。
- 无法排除训练随机性。

不得把 INCONCLUSIVE 直接解释为算法无效。

---

# 八、P46-G：MTP 的独立算法创新性审计

这是毕业论文答辩风险控制的重点。

标准 Multi-Token Prediction 已经有成熟论文和开源实现。

因此：

**直接将 K=2 MTP 移植到 MatterGPT，不足以自动构成原创算法。**

必须开展真实文献检索。

重点比较：

1. Better & Faster Large Language Models via Multi-token Prediction。
2. DeepSeek-V3 Multi-Token Prediction。
3. Future Token Prediction。
4. Sequential Multi-token Prediction。
5. Multi-token Prediction for Structured Generation。
6. Molecular Language Modeling。
7. SMILES Multi-token Prediction。
8. Graph-to-Sequence Future Prediction。

必须明确：

- 标准 MTP 已有机制。
- P45 实际采用的机制。
- SLICES 的结构化序列特点。
- 是否存在已经发表的材料生成 MTP 工作。
- 是否有 SLICES 专用改进空间。
- 是否只是超参数迁移。
- 是否有可证明的领域算法贡献。

如果没有额外的 SLICES 专用机制，论文应准确定位为：

**面向 SLICES 自回归生成的多 Token 预测方法适配与实验研究。**

不能将已有 MTP 算法直接包装成原创架构。

### G1. 论文创新判断

分为三个等级：

A：直接迁移已有 MTP。

B：针对 SLICES 序列设计具有独立机制的 MTP 改进。

C：提出具有通用结构化序列建模意义的新机制。

只有 B 或 C 且经过实验验证，才考虑作为独立核心算法。

如果最终只有 A，必须如实报告其学术定位。

输出：

`reports/P46_novelty_audit.md`

---

# 九、P46-H：失败后的备选路线

本阶段不同时训练其他架构。

但必须准备下一步方案。

## H1. 如果 K=2 通过

保留 K=2。

后续重点：

- 完成正式实验。
- 研究多 Token 监督对结构事件的影响。
- 检查不同 Token 位置的辅助预测收益。
- 研究 SLICES 专用多步预测机制。

不能立即加入 Mamba。

## H2. 如果 K=2 不通过

停止 MTP 系列。

下一方向：

**Attention–Mamba-2 Hybrid Architecture。**

参考：

Mamba-2：

https://arxiv.org/abs/2405.21060

官方代码：

https://github.com/state-spaces/mamba

研究重点：

- 保留部分 Transformer Attention。
- 用 Mamba-2 替换部分 Transformer Block。
- 检查长程节点引用。
- 检查因果生成。
- 检查 H20 Kernel 支持。
- 比较实际 SLICES 序列长度下的吞吐。

特别注意：

当前 SLICES 序列长度中位数约 128 Token。

不能直接以线性复杂度理论推断 Mamba-2 一定更快。

必须先测试真实长度分布。

## H3. Latent Variable Generation

继续作为第二备选。

只有在 MTP 和 Mamba-2 均没有可接受收益后，才考虑进入完整 Latent Autoregressive Generation Pilot。

本阶段不训练 VAE。

输出：

`reports/P46_backup_architecture_plan.md`

---

# 十、P46-I：资源与执行纪律

优先使用 compute-1。

首先检查：

```bash
nvidia-smi
lscpu
free -h
df -h
```

不得终止其他运行任务。

### GPU 训练

预计需要：

- 3 个训练 Seed。
- 3 个训练方法。
- 冻结 M0 只读评价。

总计 9 个独立训练运行。

先使用 P45 实际训练速度估算总成本。

不得虚构 GPU Hours。

如果总预算过大，先报告并制定分阶段执行计划。

不能只训练 K=2 的三个 Seed，却省略 MLE 的三个 Seed。

### 执行顺序

1. 历史配置和权重审计。
2. 预注册统计方案。
3. 单 Seed 短时冒烟。
4. 三 Seed MLE / 参数匹配 MLE / K=2 训练。
5. 统一验证。
6. 生成评价。
7. 结构重构。
8. 多样性和新颖性分析。
9. 计算效率分析。
10. GO / STOP 决策。

训练任务结束后确认 GPU 进程退出。

历史 Checkpoint 只读。

---

# 十一、P46-J：交付物

建立：

`experiments/P46_mtp_k2_replication/`

生成：

1. `reports/P46_historical_audit.md`
2. `reports/P46_preregistered_analysis.md`
3. `reports/P46_training_design.md`
4. `reports/P46_compute_budget.md`
5. `reports/P46_training_results.md`
6. `reports/P46_validation_nll.md`
7. `reports/P46_generation_results.md`
8. `reports/P46_diversity_analysis.md`
9. `reports/P46_novelty_and_memorization_analysis.md`
10. `reports/P46_throughput_analysis.md`
11. `reports/P46_novelty_audit.md`
12. `reports/P46_backup_architecture_plan.md`
13. `reports/P46_decision.md`
14. `reports/P46_experiment_summary.csv`

保存：

- 三 Seed Checkpoint。
- MLE Checkpoint。
- 参数匹配 MLE Checkpoint。
- MTP 配置。
- 训练日志。
- 学习曲线。
- Token 统计。
- GPU Hours。
- 生成 Token ID。
- C0/C2 Sampling Config。
- CIF。
- StructureMatcher 结果。
- 几何指纹。
- 统计脚本。
- SHA256 清单。

---

# 十二、最终必须回答的问题

1. K=2 是否在三个独立 Seed 上复现？
2. K=2 是否优于同曝光 MLE？
3. K=2 是否优于参数匹配 MLE？
4. K=2 是否优于冻结 MatterGPT？
5. K=2 的 C0 退化是否能够复现？
6. C2 的合理唯一结构增益是否稳定？
7. 训练集外结构数量是否下降？
8. 是否存在训练集记忆倾向？
9. 几何多样性是否通过护栏？
10. 形成能代理 MAE 是否稳定改善？
11. 是否提高每分钟合理唯一结构数量？
12. 是否存在数据效率收益？
13. 是否需要 SLICES 专用 MTP 改进？
14. 标准 MTP 是否足以构成独立论文算法？
15. 如果 MTP 不通过，是否应该转向 Mamba-2 Hybrid？
16. 当前是否真正获得第二个计算机方向核心创新点？

---

# 十三、严格执行纪律

1. P14—P45 历史文件只读。
2. 不覆盖历史 Checkpoint。
3. 不训练 K=3。
4. 不训练 EA1。
5. 不训练 D3。
6. 不引入 Mamba。
7. 不引入 VAE。
8. 不引入 Cross-Attention。
9. 不引入 Pointer Network。
10. 不修改 C2。
11. 不修改 C0。
12. 不修改 Tokenizer。
13. 不修改 P45 K=2 Loss 配置。
14. 不使用未经认证的旧 Alex 数据。
15. 不使用测试集调参。
16. 不只报告 C2。
17. 必须报告 C0。
18. 不只报告最佳 Seed。
19. 不将采样 Seed 当作训练 Seed。
20. 不把代理预测当作 DFT。
21. 不将训练 NLL 改善等同于生成收益。
22. 不将增加的辅助预测标签当作额外原始数据。
23. 不通过减少对照预算制造收益。
24. 不通过增加生成候选数量制造新颖性。
25. 所有失败结果必须完整归档。
26. 如果 K=2 没有稳定超过强基线，停止当前配置。

**本阶段最高优先级：确认 K=2 MTP 是否具有跨训练 Seed 的稳定生成收益，同时判断其是否具有足够的 SLICES 专用算法贡献。**

现在开始执行 P46。