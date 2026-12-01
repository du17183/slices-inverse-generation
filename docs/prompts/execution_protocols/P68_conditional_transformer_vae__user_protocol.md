# P68：面向 SLICES 的条件 Transformer VAE
# Conditional Transformer VAE for Structure-Diverse Crystal Generation

## 一、研究目标

项目目录：

`@PROJECT_ROOT@`

毕业论文：

《基于深度学习的材料逆向生成》

当前研究定位：

**第一核心算法候选：**

C2：动态端点引用与闭合预算约束解码。

**第二核心算法候选：**

Conditional Transformer VAE，暂定研究名称 SCLT（SLICES-aware Conditional Latent Transformer）。

**强训练基线：**

- Frozen MatterGPT。
- Frozen MatterGPT + Temperature 1.08。
- Standard MLE。
- K2 Parallel MTP。
- W3。

此前已经完成：

- P62：TLS 和 EML 单 Seed Pilot。
- P63：EML 三 Seed 复验。
- P64：WiSE-FT 生成分布保持研究。
- P65：评价可靠性审计。
- P66：TLS 三 Seed 复验。
- P67：节点引用感知序列化优化。

P66 和 P67 均已 STOP。

不得重新启动 TLS、NRLS、EML、SCJD。

本阶段研究一个不同的方向：

**如何使用条件潜变量学习同一目标属性条件下的多种可能晶体结构，从而提高生成多样性和训练集外新颖结构产出，同时保留 C2 的结构合法性。**

本轮优先复现成熟 Conditional VAE，再进行 SLICES 领域适配。

必须明确：

CVAE 是成熟算法，直接将 CVAE 搬到 MatterGPT 不构成原创算法。

本轮先验证其实际收益和潜变量机制。如果标准 CVAE 有效，再研究 SLICES 专用的结构事件潜变量或层次化条件先验。

不得预先宣布第二个创新点成立。

---

# 二、历史实验依据

首先读取：

`experiments/P30*`

`experiments/P43*`

`experiments/P46*`

`experiments/P60*`

`experiments/P61C*`

`experiments/P63_eml_multiseed_mechanism_attribution/`

`experiments/P64_distribution_preserving_finetuning/`

`experiments/P65_evaluation_reliability_audit/`

`experiments/P66_tls_multiseed_replication/`

`experiments/P67_node_reference_aware_serialization/`

实际路径以文件系统为准。

## 2.1 C2 的多样性问题

P30 历史结果：

| 指标 | C0 | C2 |
|---|---:|---:|
| 合理结构 | 101/300 | 244/300 |
| 合理率 | 33.7% | 81.3% |
| 几何距离 | 0.4512 | 0.3508 |

C2 提高了结构合法性和产出，但几何距离下降约22.3%。

本阶段重点研究：

在相同 C2 约束下，能否通过潜变量增加合理晶体结构的多样性。

不能通过关闭 C2 获得多样性收益。

## 2.2 冻结模型与微调模型

P63：

| 方法 | C2 训练集外合理唯一率 |
|---|---:|
| Frozen MatterGPT | 88.07% |
| K2 MTP | 84.80% |
| Hard-Min | 76.47% |
| EML | 76.20% |
| 多视图 MLE | 73.73% |
| 原序 MLE | 69.73% |

P64：

| 方法 | C2 库外合理唯一 | C2 联合产出 |
|---|---:|---:|
| Frozen MatterGPT | 88.00% | 24.60% |
| K2 Step2000 | 86.13% | 27.27% |
| Frozen T1.08 | 90.60% | 24.07% |
| WiSE-FT | 88.87% | 24.87% |

本轮必须保留冻结模型和 K2 强基线。

不能只与普通 MLE 比较。

## 2.3 P0 属性代理限制

P65 已经确认：

- 本地验证集 MAE：0.18462 eV/atom。
- 本地测试集 MAE：0.18608 eV/atom。
- 外部同组成队列 MAE：0.30661 eV/atom。
- 组成基线 MAE：0.28481 eV/atom。
- 可用同组成结构排序准确率：95.69%，但大能差样本不足。

因此：

P0 只能作为探索性评价。

不得将 P0 的生成命中称为真实 DFT 形成能命中。

本轮主要研究结构生成多样性、新颖性和潜变量利用情况。

---

# 三、P68-A：成熟算法与开源项目复现

首先检索并核实 Conditional VAE、Transformer VAE 和结构化序列 VAE 的成熟工作。

优先研究：

1. Conditional Variational Autoencoder。
2. Variational Autoencoder for Text Generation。
3. Transformer-based VAE。
4. Graph VAE。
5. Molecular VAE。
6. Conditional Molecular Generation。
7. Hierarchical VAE。
8. Structure-aware Latent Variable Models。

优先检查以下基础工作：

### A1. Conditional VAE

Sohn et al.

Learning Structured Output Representation Using Deep Conditional Generative Models。

NeurIPS 2015。

重点：

- 条件先验。
- 条件后验。
- 条件生成。
- ELBO。
- 潜变量采样。

### A2. Sentence VAE

Bowman et al.

Generating Sentences from a Continuous Space。

CoNLL 2016。

重点：

- 自回归 Decoder。
- 后验坍塌。
- KL Annealing。
- 潜空间连续性。
- 生成多样性。

### A3. Junction Tree VAE

Jin et al.

Junction Tree Variational Autoencoder for Molecular Graph Generation。

ICML 2018。

重点：

- 结构化潜变量。
- 图结构生成。
- 结构合法性。
- 潜空间与离散结构的对应关系。

### A4. Transformer VAE

检索和复现适合自回归 Transformer 的 VAE 架构。

重点：

- Encoder。
- Decoder。
- 潜变量注入。
- Conditional Prior。
- Posterior Collapse。
- Latent Traversal。

### A5. 晶体生成 VAE

搜索 CrystalVAE、Crystal Graph VAE、周期晶体潜变量生成等工作。

优先找：

- 官方论文。
- 官方 GitHub。
- 预训练权重。
- 训练配置。
- 公开数据集。
- 生成评价协议。

如果官方代码不可用，明确标记 PARTIAL。

不能将自实现近似版本宣称为官方完整复现。

## A6. 创新性边界

必须回答：

1. 普通 CVAE 是否已经被用于 SLICES？
2. 是否有 MatterGPT + CVAE 的直接工作？
3. 是否有周期图条件潜变量生成工作？
4. 现有方法是否使用全局潜变量？
5. 是否存在事件级或层次化潜变量？
6. 是否有结构事件与潜变量对齐的方法？
7. 是否有条件先验与周期图拓扑共同建模的方法？

不能将 CVAE 本身称为原创。

本轮的原创研究候选是：

**如何设计适合 SLICES 结构事件和动态约束解码的条件潜变量表示，使潜变量真正控制不同的晶体结构模式。**

输出：

`reports/P68_literature_audit.md`

`reports/P68_official_repository_audit.md`

`reports/P68_novelty_boundary.md`

---

# 四、P68-B：条件 Transformer VAE 数学模型

## B1. 原始 MatterGPT

原始 MatterGPT：

\[
p_\theta(S\mid c)
=
\prod_{t=1}^{T}
p_\theta(s_t\mid s_{<t},c)
\]

其中：

- S：SLICES 序列。
- c：目标属性条件。
- θ：MatterGPT 参数。

原始模型使用单一自回归条件分布生成结构。

## B2. CVAE 建模

引入连续潜变量：

\[
z\in\mathbb R^{d_z}
\]

构建三个概率模型：

### Posterior Encoder

\[
q_\phi(z\mid S,c)
\]

利用完整已知 SLICES 和条件 c，学习该结构对应的潜变量后验。

### Conditional Prior

\[
p_\psi(z\mid c)
\]

只根据目标属性条件预测潜变量分布。

优先采用对角高斯：

\[
p_\psi(z\mid c)
=
\mathcal N
\left(
\mu_p(c),
\operatorname{diag}(\sigma_p^2(c))
\right)
\]

### Autoregressive Decoder

\[
p_\theta(S\mid z,c)
=
\prod_{t=1}^{T}
p_\theta(s_t\mid s_{<t},z,c)
\]

Decoder 继续使用 MatterGPT 的因果 Transformer。

C2 在推理时继续执行。

## B3. 训练目标

标准条件 ELBO：

\[
\mathcal L_{\mathrm{CVAE}}
=
\mathbb E_{q_\phi(z\mid S,c)}
[-\log p_\theta(S\mid z,c)]
+
\beta
D_{\mathrm{KL}}
\left(
q_\phi(z\mid S,c)
\|
p_\psi(z\mid c)
\right)
\]

其中：

- 第一项：结构重构。
- 第二项：后验与条件先验之间的 KL。
- β：KL 权重。

标准配置优先采用：

β 从0线性增加到1，在前20%的训练更新内完成 Warm-up，随后保持1。

该配置在正式训练前冻结。

如果使用其他 KL 策略，必须明确说明它是另一种算法变体，不能与标准 CVAE 混淆。

## B4. 序列概率

必须正确处理：

- 有效 Token。
- EOS。
- Padding。
- MASK。
- 不同序列长度。
- 属性条件。
- 完整序列 NLL。

优先实现每个晶体的完整序列负对数似然。

报告：

- Sequence-summed NLL。
- Token-normalized NLL。
- KL。
- ELBO。
- Reconstruction Accuracy。

不能将长度归一化的 NLL 直接冒充完整序列概率。

MLE 对照必须采用匹配的数据组权重和 Token 曝光。

## B5. 潜变量维度

第一版冻结：

\[
d_z=32
\]

如果 MatterGPT 隐藏维度不适配，必须根据实际架构选择一个合理维度，并在冒烟前冻结。

本轮不进行大规模潜变量维度搜索。

## B6. 条件变量

首先检查原始 MatterGPT 实际使用的属性条件。

不得假设条件一定只有形成能或带隙。

按实际数据字段建立 c。

必须：

- 使用训练集统计量标准化。
- 记录条件范围。
- 保留缺失标签处理。
- 不使用测试标签估计归一化参数。
- 不生成训练分布以外的虚假条件。

如果某个条件标签来源不可靠，应明确降低其研究权重。

输出：

`reports/P68_cvae_mathematical_formulation.md`

`reports/P68_condition_variable_audit.md`

`reports/P68_elbo_implementation.md`

---

# 五、P68-C：MatterGPT 架构适配

这是核心工程任务。

## C1. Encoder

建立 Bidirectional Transformer Encoder：

\[
h_{\mathrm{enc}}
=
\operatorname{TransformerEncoder}(S,c)
\]

使用结构序列有效 Token 的表示进行 Pooling。

得到：

\[
\mu_q,\log\sigma_q^2
=
f_\phi(h_{\mathrm{enc}},c)
\]

第一版采用全局潜变量。

Encoder 只能用于训练时构建后验。

不能在推理时读取目标 SLICES。

## C2. Conditional Prior Network

建立：

\[
\mu_p(c),\log\sigma_p^2(c)
=
g_\psi(c)
\]

推理时只输入条件 c。

不允许使用真实目标结构。

## C3. Decoder

优先复用 MatterGPT Decoder。

必须检查现有属性条件的实际注入路径。

选择最小改动的潜变量注入机制。

优先顺序：

1. 复用已有条件嵌入通路。
2. 将 z 映射为 Decoder 的条件向量。
3. 必要时采用固定长度 Latent Prefix。

必须确保：

- 原有 Tokenizer 不变。
- 原有位置编码语义不被破坏。
- 因果 Attention Mask 不变。
- C2 Parser 不读取潜变量伪 Token。
- 潜变量不会作为普通 SLICES Token 输出。
- 原始 EOS 和 Padding 行为保持。

本轮只选择一种注入机制。

不能同时搜索多种架构。

## C4. 参数初始化

Decoder：

从共同 MatterGPT 初始化 Checkpoint 加载。

Encoder：

优先复制兼容的 MatterGPT Transformer 权重，再根据实际结构使用双向 Attention Mask。

Prior Network：

使用确定性初始化。

新增参数完整记录。

## C5. 关闭潜变量测试

必须验证：

- z=0 时的行为。
- z=μp(c) 时的行为。
- 不同 z 时的 Logits 差异。
- 同一 z 下不同条件的 Logits 差异。

如果 Decoder 完全忽略 z，则 CVAE 没有实际生成机制价值。

## C6. 关闭模块等价性

必须区分：

原始 MatterGPT 与增加潜变量适配器的模型不是天然逐位等价。

要求：

- 模块初始化合同。
- 关闭潜变量时的接口行为。
- 不改变 C2。
- 不修改原始 Checkpoint。
- 不破坏原始因果性。

输出：

`reports/P68_architecture_implementation.md`

`reports/P68_latent_injection.md`

`reports/P68_checkpoint_initialization.md`

`reports/P68_causal_contract.md`

---

# 六、P68-D：防止 Posterior Collapse

这是 CVAE 最重要的风险之一。

如果 Decoder 不使用 z，那么模型可能只依靠历史 Token 和属性条件完成生成。

这种情况下，即使 ELBO 正常下降，也不能证明潜变量学习到了结构多样性。

## D1. KL 监控

记录：

- Total KL。
- Per-dimension KL。
- Mean KL。
- Median KL。
- KL 分位数。
- 不同训练阶段 KL。

## D2. Active Units

统计每个潜变量维度的后验均值变化。

判断有多少维真正参与编码。

记录：

- Active Dimension Count。
- Latent Variance。
- Posterior Mean Variance。
- Prior Variance。

## D3. 潜变量敏感性

固定：

- Prefix。
- 属性条件。
- Sampling 配置。

改变 z。

比较：

- Decoder Logits。
- Token 分布。
- 端点选择。
- 完整边事件。
- EOS。
- 最终结构。

如果 z 变化但输出完全不变，说明潜变量没有被有效使用。

## D4. Posterior 与 Prior 差异

比较：

- Posterior Samples。
- Conditional Prior Samples。
- Prior Mean。
- Posterior Mean。

统计：

\[
D_{\mathrm{KL}}(q_\phi(z\mid S,c)\|p_\psi(z\mid c))
\]

同时分析聚合后验与条件先验之间的分布差异。

优先采用可复现的 MMD 或其他适当分布距离。

## D5. Latent Collapse 判定

不能只根据总 KL 接近零判断。

结合：

- Active Units。
- Latent Sensitivity。
- Prior Sampling。
- 结构变化。
- 重构能力。

如果出现坍塌：

优先检查：

1. Decoder 是否过强。
2. 潜变量注入位置是否有效。
3. β Warm-up 是否过快。
4. Prior 与 Posterior 是否严重失配。
5. 潜变量是否只学习长度或组成信息。

不得在正式测试集上反复调整 KL 权重。

输出：

`reports/P68_posterior_collapse_analysis.md`

`reports/P68_latent_utilization.md`

`reports/P68_prior_posterior_alignment.md`

---

# 七、P68-E：实验矩阵

本阶段采用单 Seed Pilot。

## E1. 实验臂

| 编号 | 方法 | 作用 |
|---|---|---|
| A0 | Frozen MatterGPT + C2 | 原始生成参考 |
| A1 | Standard MLE + C2 | 同初始化训练基线 |
| A2 | Deterministic Latent Control + C2 | 排除额外参数与条件瓶颈影响 |
| A3 | Conditional Transformer VAE + C2 | 核心候选 |
| A4 | K2 + C2 | 强训练参考 |
| A5 | Frozen MatterGPT + T1.08 + C2 | 强推理参考 |

A0、A4、A5优先复用历史 Checkpoint。

使用新请求重新评价。

A1、A2、A3使用同一新训练 Seed。

## E2. Deterministic Latent Control

必须设置一个参数和架构尽可能匹配的确定性控制。

建议：

使用相同 Encoder 和 Decoder。

Encoder 输出确定性潜变量：

\[
z_q=\mu_q(S,c)
\]

Conditional Predictor 预测：

\[
\hat z_p=g_\psi(c)
\]

训练：

\[
L_{\mathrm{det}}
=
L_{\mathrm{recon}}
+
\lambda
\|\mu_q(S,c)-g_\psi(c)\|_2^2
\]

训练期间 Decoder 使用确定性后验编码。

推理期间只使用条件预测器输出。

该对照用于区分：

- 额外 Encoder 参数的收益。
- 潜变量条件注入的收益。
- 随机潜变量建模的收益。
- KL 约束的收益。

必须报告与 CVAE 的参数量和计算成本差异。

不能将这个控制称为标准 VAE。

## E3. CVAE

使用冻结数学定义的条件高斯 Prior、条件 Posterior 和自回归 Decoder。

训练期间从 Posterior 采样。

推理期间从 Conditional Prior 采样。

禁止在推理阶段读取真实结构计算 Posterior。

## E4. 单 Seed

选择一个未使用的训练 Seed。

建议：

Seed 501。

先检查历史使用记录。

如重复，选择一个未使用 Seed 并冻结。

## E5. 训练更新

目标：

2,000次 Optimizer Updates。

保存：

- Step0。
- Step250。
- Step500。
- Step1000。
- Step1500。
- Step2000。

所有训练方法使用相同：

- Backbone 初始化。
- 训练结构。
- 属性条件。
- Crystal Group。
- Batch Manifest。
- 原始 Token Exposure。
- 有效监督 Token。
- Optimizer。
- Learning Rate。
- Effective Batch Size。
- Gradient Accumulation。
- Precision。

CVAE 额外 Encoder 前向成本必须报告。

同时提供：

- Equal Updates。
- Equal Token Exposure。
- Equal Active GPU Time。

## E6. 训练失败

如果 CVAE 出现：

- KL 长期为零。
- Posterior Collapse。
- Prior Sampling 完全失败。
- 训练 Loss 不收敛。
- Decoder 忽略 z。

必须记录。

不能反复调参直到得到好看的生成结果。

允许一次基于明确机制原因的有限修复，但必须单独记录版本。

输出：

`reports/P68_experiment_matrix.md`

`reports/P68_training_configuration.md`

`reports/P68_training_results.md`

---

# 八、P68-F：生成时潜变量实验

这是本轮最重要的机制验证。

## F1. Prior Sampling

对于目标条件 c：

\[
z\sim p_\psi(z\mid c)
\]

然后：

\[
S\sim p_\theta(S\mid z,c)
\]

使用 C2 约束解码。

这是唯一有效的正式部署路径。

不能使用 Posterior Sample 作为正式生成结果。

## F2. 同条件多潜变量

固定相同条件 c。

采样多个潜变量：

\[
z_1,z_2,\ldots,z_K
\sim p_\psi(z\mid c)
\]

生成：

\[
S_1,S_2,\ldots,S_K
\]

比较：

- 结构是否不同。
- 几何距离。
- 周期图差异。
- 新颖唯一结构。
- 合理率。
- 组成分布。

重点验证：

**不同潜变量是否真正控制不同的结构模式，而不只是随机改变几个 Token。**

## F3. Latent Ablation

正式生成中增加以下诊断：

1. Prior Mean。
2. Prior Random Sampling。
3. Zero Latent。
4. Shuffled Latent。
5. Fixed Latent + Different Token Seeds。
6. Different Latent + Matched Token Sampling Seeds。

其中：

Prior Sampling 是正式方法。

其余用于机制分析。

如果 Shuffled Latent 仍然产生完全相同的结果，说明模型可能没有有效使用条件潜变量。

## F4. 潜空间插值

选取两个后验或先验潜变量：

\[
z_\lambda
=
(1-\lambda)z_1+\lambda z_2
\]

固定条件 c。

在有限插值点上生成结构。

检查：

- 结构变化是否连续。
- 几何距离是否平滑。
- 是否存在非法结构。
- 是否突然发生结构模式跳变。
- 是否出现大量重复结构。

离散结构不保证连续潜空间插值产生连续几何路径。

必须如实报告。

## F5. 条件变化

固定潜变量 z。

改变目标条件：

\[
c_1,c_2,\ldots,c_m
\]

观察生成分布变化。

再固定条件，改变潜变量。

通过两组实验区分：

- 条件控制作用。
- 潜变量结构变化作用。

P0 只能提供探索性代理评价。

不能用 P0 的条件响应单独证明真实形成能控制能力。

输出：

`reports/P68_prior_sampling_results.md`

`reports/P68_latent_diversity_analysis.md`

`reports/P68_latent_interpolation.md`

`reports/P68_condition_latent_disentanglement.md`

---

# 九、P68-G：正式生成评价

## G1. 数据与请求

使用P65冻结的参考库。

优先使用严格训练暴露参考库。

同时报告：

- 1,903个旧参考库。
- 23,583个扩展已审计参考库。
- 严格可确认训练暴露结构库。

不得把23,583个结构全部自动视为训练结构。

## G2. 生成规模

单 Seed Pilot：

每个主要实验臂：

- C2：500条。
- C0：300条。

如果预算不足，在正式测试揭盲前统一降低规模。

同一个目标请求组下，尽量安排多个潜变量采样。

建议：

100个条件请求组，每组5个独立潜变量样本。

如果条件字段无法提供足够不同的合法目标值，则使用实际训练分布中的固定条件组，不人为创造不合法条件。

## G3. C2

C2 保持完全冻结。

所有模型使用相同：

- 动态节点引用规则。
- 合法 Token 集合。
- 闭合预算。
- EOS。
- Parser。
- CIF 重构器。

CVAE 不得通过放宽 C2 获取多样性。

## G4. C0

作为自由生成诊断。

完整报告：

- 合理率。
- 合理唯一率。
- 训练集外合理唯一率。
- 几何多样性。

如果 CVAE 只在 C0 下产生多样性，却无法在 C2 下保留，不能认定为实际系统成功。

## G5. 结构新颖性

主要使用严格训练暴露参考库。

辅助使用23,583个扩展参考库。

所有不同 SLICES 字符串必须经过周期图和三维结构去重。

节点重编号、边重排序和等价视图不能计为不同晶体。

## G6. 几何多样性

复用 P30/P66 冻结指标：

- 平均两两几何距离。
- 平均最近邻距离。
- 独立角度指纹。
- 结构簇数量。
- 周期图多样性。
- 相同组成下的几何多样性。

采用等样本数量比较。

特别要求：

**在相同目标条件和相同组成的可评子集上，独立计算结构多样性。**

如果相同组成样本不足，报告覆盖率和统计限制。

不能用组成变化代替结构多样性改善。

## G7. 合理率

报告：

- Parser Success。
- C2 Replay Success。
- CIF Reconstruction Success。
- Reasonable Rate。
- Reasonable Unique Rate。
- Novel Reasonable Unique Rate。

全部失败保留在分母。

## G8. 属性评价

P0 形成能代理仅作探索性评价。

报告：

- 代理 MAE。
- 代理覆盖率。
- 目标窗口命中率。
- 同组成命中情况。
- 代理预测分布。

不将代理形成能称为真实 DFT。

本轮不开展DFT。

如果条件控制无法获得可靠独立标签验证，最终报告必须标记真实属性控制 INCONCLUSIVE。

输出：

`reports/P68_generation_protocol.md`

`reports/P68_generation_results.md`

`reports/P68_novelty_analysis.md`

`reports/P68_diversity_analysis.md`

`reports/P68_property_control.md`

---

# 十、P68-H：评价指标与GO/STOP门槛

本轮目标不是单纯提高合理率，而是改善条件下的结构多样性。

## H1. 第一主要指标

**C2 下相同条件、相同组成分层的几何多样性。**

必须使用合理、唯一、可重构的结构。

等样本量抽样。

主要比较：

CVAE vs Deterministic Latent Control。

其次：

CVAE vs Frozen MatterGPT + C2。

建议实际收益门槛：

主要几何多样性提高至少5%，配对统计支持正向收益。

## H2. 第二主要指标

**C2 训练集外合理唯一结构产出率。**

\[
Y_{\mathrm{novel}}
=
\frac{
N_{\mathrm{reasonable,unique,novel}}
}{
N_{\mathrm{requests}}
}
\]

相对确定性潜变量控制不得明显下降。

建议非劣效边界：

-2 pp。

如果几何多样性提高，但新颖唯一产出明显下降，不予放行。

## H3. 合理率护栏

相对最强简单基线：

合理率下降不超过2 pp。

## H4. 几何多样性护栏

相对 Frozen MatterGPT + C2：

不得发生明显退化。

如果主要目标是改善多样性，必须实际证明改善，而不是仅仅达到90%保留率。

## H5. C0

完整报告。

如果C0明显退化：

只能定位为C2部署条件下的结构多样性改进。

## H6. 潜变量机制门

必须证明：

- Prior Sampling 可以正常生成。
- KL 不发生完全坍塌。
- 有足够Active Units。
- 不同z确实影响结构。
- 同一条件下不同z能够增加结构变化。
- 变化不是单纯字符串变化。
- Prior Sampling 的表现不依赖Posterior泄漏。

## H7. 属性护栏

P0仅作探索性指标。

不能因P0代理结果通过，就宣称真实材料属性控制有效。

## H8. 统计协议

本轮只有一个训练Seed。

所有区间属于固定模型下的请求级不确定性。

不能将其解释为跨训练Seed稳定性。

采用Request Group配对Bootstrap。

每次重抽样重新计算：

- 结构去重。
- 新颖性。
- 几何多样性。
- 合理唯一结构产出。

不能对最终唯一结构计数直接进行普通独立样本Bootstrap。

## H9. GO

允许进入P69三Seed正式复验，要求：

1. CVAE训练稳定。
2. Prior Sampling有效。
3. 潜变量确实被使用。
4. C2合法性护栏通过。
5. 相同条件、相同组成下几何多样性有明确改善。
6. 训练集外合理唯一产出不退化。
7. 额外计算成本可接受。
8. 具有明确的SLICES适配算法机制。

## H10. CONDITIONAL GO

如果：

- 潜变量有效。
- 多样性有正向信号。
- 但新颖性或统计区间不足。

允许一次针对明确原因的有限复核。

不直接启动三Seed。

## H11. STOP

如果：

- Posterior Collapse。
- Prior Sampling 无法复现Posterior质量。
- 潜变量不影响生成结构。
- 只是增加随机性而没有增加合理新结构。
- 多样性增加但合理率明显下降。
- 训练集外新颖性严重下降。
- 不优于确定性潜变量控制。
- 不优于Frozen T1.08。
- 额外计算成本抵消收益。

停止当前CVAE配置。

不能为了获得GO无限修改β、潜变量维度和采样温度。

---

# 十一、P68-I：训练预算与公平比较

所有主要训练臂：

- A1：MLE。
- A2：Deterministic Latent Control。
- A3：Conditional Transformer VAE。

共享：

- 相同MatterGPT初始化。
- 相同训练数据。
- 相同训练Seed。
- 相同Crystal Group。
- 相同目标条件。
- 相同Optimizer。
- 相同训练更新。
- 相同有效Token曝光。
- 相同Batch Size。
- 相同学习率。

CVAE额外Encoder前向成本必须如实报告。

比较：

1. Equal Optimizer Updates。
2. Equal Token Exposure。
3. Equal Active GPU Time。

不能因为CVAE多了一个Encoder，就忽略其额外训练成本。

K2、Frozen T1.08复用已有Checkpoint，作为外部强基线。

不得冒充严格同训练预算对照。

---

# 十二、P68-J：资源配置

服务器：

`compute-1`

允许使用物理GPU：

**GPU 0、GPU 1、GPU 2、GPU 3。**

允许与其他进程共享。

不要求独占。

不得：

- kill其他PID。
- 释放其他任务显存。
- 修改其他任务配置。
- 占用未授权GPU。
- 因本实验终止其他任务。

## J1. 启动检查

```bash
nvidia-smi
nvidia-smi -L
nvidia-smi pmon -c 1
lscpu
free -h
df -h
```

核实：

- 实际物理GPU。
- CUDA_VISIBLE_DEVICES映射。
- 当前进程。
- 可用显存。
- GPU负载。
- CPU负载。
- 内存和磁盘。

## J2. 调度

资源允许时：

GPU0：MLE。

GPU1：Deterministic Latent Control。

GPU2：Conditional Transformer VAE。

GPU3：生成评价或后续队列。

实际按显存和其他任务占用动态调度。

允许顺序执行。

不得为了同时启动四张GPU而抢占其他任务。

在共享资源允许的情况下，尽可能保持指定GPU有任务运行。

## J3. GPU预算

建议总预算上限：

**4 GPU·h。**

包括：

- 训练冒烟。
- 三个主要训练臂。
- 中间Checkpoint诊断。
- C0/C2生成。
- 潜变量消融。
- 必要外部参考模型补测。

先进行Benchmark。

如果预算不足：

在正式揭盲前统一将生成规模降至每臂C2 300条、C0 200条。

优先保证：

- MLE。
- Deterministic Latent Control。
- CVAE。
- C2正式评价。
- 潜变量利用分析。

不能只减少CVAE或基线的请求数量。

如果无法完成有意义的训练，报告INCONCLUSIVE。

## J4. CPU重构

沿用P64/P65/P66超时处理协议：

- 单结构独立Worker。
- 统一超时。
- 自动回收。
- 断点续传。
- 失败计入分母。
- 全部实验臂使用相同规则。

不能因为单个结构重构卡死整个队列。

---

# 十三、P68-K：执行顺序

第一阶段：

读取P30、P43、P63、P65、P66、P67历史报告。

第二阶段：

检索并审计成熟CVAE和Transformer VAE工作。

第三阶段：

审计MatterGPT原始属性条件注入路径。

第四阶段：

冻结CVAE数学定义。

第五阶段：

实现Posterior Encoder、Conditional Prior和Causal Decoder。

第六阶段：

实现Deterministic Latent Control。

第七阶段：

完成ELBO数学正确性和因果隔离测试。

第八阶段：

完成32条工程冒烟。

第九阶段：

冻结训练Seed、数据、更新次数和KL策略。

第十阶段：

完成三个主要训练臂。

第十一阶段：

完成KL、Active Units和Prior/Posterior诊断。

第十二阶段：

完成C0/C2正式生成。

第十三阶段：

完成同条件多潜变量生成实验。

第十四阶段：

完成结构等价、CIF重构和新颖性评价。

第十五阶段：

完成几何多样性和属性代理探索性评价。

第十六阶段：

完成公平训练和推理成本比较。

第十七阶段：

完成创新性边界审计。

第十八阶段：

给出GO、CONDITIONAL GO或STOP。

不要只输出计划。

工程正确性通过后，必须实际训练和生成。

---

# 十四、交付目录

新建：

`experiments/P68_conditional_transformer_vae/`

P14—P67全部历史文件只读。

建议目录：

```text
P68_conditional_transformer_vae/
├── README.md
├── literature/
├── official_repositories/
├── source_audit/
├── manifests/
├── configs/
├── models/
├── checkpoints/
├── generation/
├── reconstruction/
├── latent_analysis/
├── metrics/
├── figures/
├── logs/
├── reports/
└── SHA256SUMS
```

必须生成：

1. `reports/P68_literature_audit.md`
2. `reports/P68_official_repository_audit.md`
3. `reports/P68_novelty_boundary.md`
4. `reports/P68_historical_result_audit.md`
5. `reports/P68_cvae_mathematical_formulation.md`
6. `reports/P68_condition_variable_audit.md`
7. `reports/P68_elbo_implementation.md`
8. `reports/P68_architecture_implementation.md`
9. `reports/P68_latent_injection.md`
10. `reports/P68_checkpoint_initialization.md`
11. `reports/P68_causal_contract.md`
12. `reports/P68_posterior_collapse_analysis.md`
13. `reports/P68_latent_utilization.md`
14. `reports/P68_prior_posterior_alignment.md`
15. `reports/P68_experiment_matrix.md`
16. `reports/P68_training_configuration.md`
17. `reports/P68_training_results.md`
18. `reports/P68_prior_sampling_results.md`
19. `reports/P68_latent_diversity_analysis.md`
20. `reports/P68_latent_interpolation.md`
21. `reports/P68_condition_latent_disentanglement.md`
22. `reports/P68_generation_protocol.md`
23. `reports/P68_generation_results.md`
24. `reports/P68_novelty_analysis.md`
25. `reports/P68_diversity_analysis.md`
26. `reports/P68_property_control.md`
27. `reports/P68_compute_efficiency.md`
28. `reports/P68_preregistered_analysis.md`
29. `reports/P68_final_decision.md`
30. `reports/P68_experiment_summary.csv`

保存：

- 原始Checkpoint SHA256。
- 训练数据Manifest。
- 属性条件Manifest。
- Posterior Encoder。
- Conditional Prior。
- Decoder。
- 全部训练配置。
- KL曲线。
- Active Units。
- Posterior Samples。
- Prior Samples。
- Latent Ablation。
- Latent Interpolation。
- 原始生成Token。
- C0/C2生成结果。
- CIF。
- StructureMatcher。
- 新颖性结果。
- 几何指纹。
- P0探索性预测。
- GPU/CPU资源记录。
- 全部失败与超时。
- 统计脚本。
- 输入输出SHA256。

---

# 十五、最终必须提供的核心结果表

## 表一：训练结果

| 方法 | Reconstruction NLL | KL | ELBO | Active Units | GPU Hours |
|---|---:|---:|---:|---:|---:|
| MLE | | — | — | — | |
| Deterministic Latent | | — | — | | |
| CVAE | | | | | |

## 表二：潜变量使用情况

| 指标 | Step250 | Step500 | Step1000 | Step2000 |
|---|---:|---:|---:|---:|
| Mean KL | | | | |
| Active Units | | | | |
| Posterior Variance | | | | |
| Prior/Posterior MMD | | | | |
| Latent Sensitivity | | | | |

## 表三：端到端生成

| 方法 | C0合理率 | C2合理率 | C2合理唯一率 | C2严格库外合理唯一率 | 几何距离 |
|---|---:|---:|---:|---:|---:|
| Frozen MatterGPT | | | | | |
| Frozen T1.08 | | | | | |
| MLE | | | | | |
| Deterministic Latent | | | | | |
| CVAE | | | | | |
| K2 | | | | | |

## 表四：同条件潜变量多样性

| 方法 | 固定条件下结构数量 | 合理唯一率 | 平均几何距离 | 最近邻距离 | 同组成多样性 |
|---|---:|---:|---:|---:|---:|
| MLE随机采样 | | | | | |
| Deterministic Latent | | | | | |
| CVAE Prior Mean | | | | | |
| CVAE Prior Sampling | | | | | |
| CVAE Zero Latent | | | | | |
| CVAE Shuffled Latent | | | | | |

## 表五：实际计算成本

| 方法 | 参数量 | 训练GPU时间 | 推理GPU时间 | 平均生成长度 | 合理唯一结构/分钟 |
|---|---:|---:|---:|---:|---:|
| Frozen | | | | | |
| MLE | | | | | |
| Deterministic Latent | | | | | |
| CVAE | | | | | |

---

# 十六、最终必须回答的问题

1. 是否存在适合SLICES的成熟Transformer VAE？
2. 官方算法能否复现？
3. MatterGPT Decoder是否可以低成本接入潜变量？
4. Conditional Prior是否正确学习目标条件分布？
5. Posterior是否能够提取晶体结构信息？
6. 是否发生Posterior Collapse？
7. 潜变量是否被Decoder真正使用？
8. Prior Sampling能否获得与Posterior相近的生成质量？
9. 同一个条件下改变z是否产生不同晶体结构？
10. 不同z是否只是改变Token，而不改变周期图？
11. 固定z改变条件是否产生可解释的响应？
12. CVAE是否优于Deterministic Latent Control？
13. CVAE是否优于普通MLE？
14. CVAE是否提高C2几何多样性？
15. CVAE是否提高训练集外合理唯一结构产出？
16. 是否保留C2合理率？
17. 是否超过Frozen T1.08？
18. 是否超过K2强训练基线？
19. 是否存在Prior/Posterior分布失配？
20. 潜变量是否过度编码组成？
21. 潜变量是否真正学习拓扑变化？
22. 是否改善同组成下的结构多样性？
23. 属性代理是否显示条件响应变化？
24. 真实属性控制是否仍然INCONCLUSIVE？
25. 是否值得进入三Seed正式复验？
26. 是否具有独立于普通CVAE的SLICES专用算法贡献？

---

# 十七、后续算法创新方向

本轮首先验证全局条件潜变量。

如果全局CVAE有效，再研究以下真正具有SLICES适配价值的方向。

## 17.1 SLICES事件感知潜变量

将潜变量从单一全局向量扩展为：

\[
z=(z_{\mathrm{global}},z_{\mathrm{event}})
\]

其中：

- z_global：控制整体结构模式。
- z_event：控制局部结构事件变化。

通过P43已验证的结构事件解析器建立Event Encoder。

但不能直接把完整目标事件作为推理时条件。

## 17.2 层次化条件先验

研究：

\[
p(z_{\mathrm{global}},z_{\mathrm{event}}\mid c)
\]

是否能够更好地控制同一属性条件下的多种结构。

必须证明：

- 相比全局CVAE有额外收益。
- 不增加大量无效参数。
- 不发生潜变量坍塌。
- 保持C2合法性。
- 增加训练集外合理唯一结构。

## 17.3 潜空间结构约束

研究是否可以利用：

- 周期图关系。
- 结构事件表示。
- 同组成结构差异。
- 认证等价视图。

帮助潜空间学习真正的结构变化。

不得仅使用字符串距离作为晶体结构距离。

## 17.4 创新性要求

普通CVAE、KL Annealing、Latent Interpolation和Conditional Prior均属于成熟机制。

不能直接称为原创。

如果要将其作为第二算法创新，需要在P69或后续阶段提出并验证：

**面向SLICES周期结构事件的条件层次化潜变量建模方法。**

必须通过独立消融证明它比普通Transformer CVAE有额外收益。

本轮不提前启动复杂层次化架构。

---

# 十八、严格执行纪律

1. P14—P67历史文件全部只读。
2. 不覆盖原始MatterGPT Checkpoint。
3. 不修改C0/C2。
4. 不修改Tokenizer。
5. 不新增材料数据库。
6. 不开展DFT。
7. 不重新训练P0。
8. 不将P0代理命中称为真实形成能命中。
9. 不将普通CVAE直接称为原创算法。
10. 不使用Posterior作为正式生成时的潜变量来源。
11. 不将完整目标结构泄漏到生成阶段。
12. 不修改因果Attention Mask。
13. 不改变EOS语义。
14. 不将不同SLICES字符串视为不同晶体。
15. 不将潜变量随机性等同于结构多样性。
16. 不将几何多样性提高等同于新颖性提高。
17. 不只报告ELBO。
18. 不只报告KL。
19. 不隐瞒Posterior Collapse。
20. 不隐瞒Prior Sampling失败。
21. 不删除生成失败请求。
22. 不使用正式测试选择KL系数。
23. 不使用正式测试选择潜变量维度。
24. 不修改StructureMatcher阈值。
25. 不超过GPU预算。
26. 不终止其他GPU任务。
27. 不独占compute-1指定GPU。
28. 不为了得到GO修改预注册门槛。
29. 所有阴性结果完整归档。
30. 所有交付物完成SHA256核验。

---

# 十九、最终研究定位

第一核心算法候选：

**C2：动态端点引用与闭合预算约束解码。**

第二核心算法候选：

**SCLT：面向SLICES结构生成的条件潜变量Transformer。**

当前第二点尚未成立。

本轮首先验证标准Conditional Transformer VAE能否：

- 学习结构潜变量。
- 保持目标条件。
- 在同一条件下生成不同的晶体结构。
- 提高C2下的几何多样性。
- 保持训练集外合理唯一结构产出。

如果标准CVAE有效，再研究SLICES专用的事件感知层次化潜变量。

如果标准CVAE无效，不继续盲目增加潜变量维度、KL正则和网络层数。

现在开始执行P68。

使用compute-1物理GPU 0、1、2、3，共享模式。

先完成文献和源码审计、MatterGPT架构适配、ELBO正确性与Posterior Collapse防护。

通过工程测试后，完成单Seed训练和C0/C2端到端生成。

本轮最重要的研究问题：

**同一个目标条件下，潜变量是否真正能够控制不同的晶体结构模式，并且在不损害C2合法性与训练集外新颖性的情况下，提高结构多样性？**

不要只输出研究计划。

不要只完成CPU探针。

不要为了获得GO而不断修改模型。

必须用公平基线、真实结构评价和可复现的实验结果决定Conditional Transformer VAE是否值得成为硕士论文第二个核心算法贡献。