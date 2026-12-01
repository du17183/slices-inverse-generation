# P63：标准 EML 三 Seed 独立复验与机制归因
# Equivalence-Marginalized Likelihood: Multi-seed Replication and Mechanism Attribution

## 一、研究目标

项目目录：

`@PROJECT_ROOT@`

毕业论文：

《基于深度学习的材料逆向生成》

当前研究成果：

- 第一核心算法候选：C2 动态端点引用与闭合预算约束解码。
- 第二核心算法优先候选：EML 等价表示边缘似然训练。
- 第二核心算法备选：TLS 局部性优化排序。
- 强训练基线：标准 K=2 MTP。
- 辅助训练参考：W3。

P62 已完成单 Seed Pilot。

本阶段集中研究 EML，不再寻找新的网络架构，不同时开展 TLS 三 Seed 训练。

核心研究问题：

1. EML 的生成收益能否跨训练 Seed 复现？
2. EML 是否优于完全相同数据上的普通多视图 MLE？
3. EML 是否优于硬选择最低损失视图？
4. EML 是否优于固定最优视图训练？
5. EML 是否优于冻结 MatterGPT？
6. EML 是否能够达到或超过标准 K2 MTP？
7. EML 是否具有成为计算机硕士论文第二核心算法的实证基础？

本轮不修改 EML 数学定义。

不搜索新 Loss。

不修改 C2。

不引入新的网络参数。

---

# 二、P62 历史结果复核

首先读取：

`experiments/P62_serialization_marginal_likelihood/`

重点文件：

- `reports/P62_generation_results.md`
- `reports/P62_final_decision.md`
- `reports/P62B_decision.md`
- `reports/P62B_marginal_likelihood_math.md`
- `reports/P62B_loss_implementation.md`
- `reports/P62B_gradient_equivalence.md`
- `reports/P62B_view_collapse_analysis.md`
- `reports/P62_training_curves.md`
- `reports/P62_equal_exposure_comparison.md`
- `reports/P62_equal_training_time.md`
- `reports/P62_preregistered_analysis.md`
- `reports/P62_diversity_novelty_analysis.md`
- `reports/P62_property_control.md`

实际路径以服务器文件系统为准。

## 2.1 P62 核心结果

C2 下训练集外合理唯一结构：

| 方法 | 数量/500 | 产出率 |
|---|---:|---:|
| 原始排序 MLE | 345 | 69.0% |
| 多视图 MLE | 371 | 74.2% |
| BFS | 377 | 75.4% |
| TLS | 392 | 78.4% |
| 标准 EML | 393 | 78.6% |
| 温度化 EML | 382 | 76.4% |
| 外部 K2 | 405 | 81.0% |
| 外部 W3 | 387 | 77.4% |

标准 EML 相对多视图 MLE：

+4.4 pp，95% CI [0.8, 5.0]。

TLS 相对多视图 MLE：

+4.2 pp，95% CI [0.8, 5.0]。

标准 EML 和 TLS 均通过单 Seed 预注册门槛。

但是：

- EML 未超过外部 K2 的点估计。
- TLS 相对 BFS 的区间包含零。
- TLS 的 C0 产出相对多视图 MLE 下降6.8 pp。
- 温度化 EML 未显示独立增量收益。
- 标准 EML 的概率权重几乎全部集中在原始视图。

因此本轮优先复验标准 EML。

## 2.2 P46 强基线复核

必须保留以下历史事实：

- K2 相对等曝光 MLE，C2 合理唯一率提高9.67 pp。
- C0 合理唯一率下降4.20 pp。
- K2 的 C2 训练集外合理唯一率为80.33%。
- 冻结起点对应指标为89.00%。

不能只与继续训练后的 MLE 比较。

冻结模型必须纳入本轮实际生成评价。

但历史89.00%不能直接作为 P63 的固定基线数字，必须在本轮相同请求、相同解码和相同新颖性参考库下重新测量。

---

# 三、P63-A：统计正确性复核

正式训练前，优先检查 P62 的统计实现。

P62 的 TLS 和 EML 区间上界均为5.0 pp，需要确认集合级统计是否合理。

## A1. 逐请求复核

重新计算：

- 全部请求数量。
- 合理结构数量。
- 合理唯一结构数量。
- 训练集外合理唯一结构数量。
- 各方法差值。
- 原始 Bootstrap 区间。

核对500条请求是否全部进入分母。

## A2. 集合级唯一性

唯一结构数量不是普通独立 Bernoulli 指标。

必须检查：

- 重复抽取同一个请求时，是否错误地计为多个新结构。
- 不同请求生成同一结构时，是否正确去重。
- Bootstrap 后的结构池大小是否发生系统性变化。
- 各实验臂是否保持请求级配对。
- StructureMatcher 的匹配和去重顺序是否影响结果。

## A3. 统计方法验证

使用合成数据验证：

1. 两个完全相同方法的差值必须为零。
2. 大量重复结构不能虚增唯一结构数。
3. 已知差值的合成结构池能够被正确识别。
4. 请求失败不能从分母消失。
5. 统计结果不依赖任意输入排序。

同时报告：

- 原始 P62 Bootstrap 方法。
- 配对无放回子采样敏感性分析。
- 不同请求池大小下的唯一产出曲线。
- 如预算允许，独立请求池重复评价。

不能默认普通 Bootstrap 对固定规模唯一结构计数一定具有正确覆盖率。

如果发现统计估计偏差，保留原始结果并明确修正原因。

不得静默修改 P62 历史结果。

## A4. 三 Seed 统计口径

正式报告必须区分：

- 每个训练 Seed 的独立结果。
- 三个训练 Seed 的平均差值。
- 训练 Seed 间标准差。
- 固定 Checkpoint 下的请求级不确定性。

不能把三个 Seed 共1,500条生成请求当成1,500个独立训练重复。

三个 Seed 只能提供有限的跨训练随机性证据。

输出：

`reports/P63_P62_statistical_reaudit.md`

`reports/P63_unique_yield_statistics.md`

---

# 四、P63-B：冻结 EML 数学定义

设同一个晶体 G 具有 K 个经过认证的等价 SLICES 视图：

\[
\mathcal S_K(G)=
\{s^{(1)},\dots,s^{(K)}\}
\]

每个视图的完整序列负对数似然：

\[
\ell_k=
-\sum_{t=1}^{T_k}
\log p_\theta(s_t^{(k)}
\mid s_{<t}^{(k)},c)
\]

其中 c 为目标属性条件。

## B1. 普通多视图 MLE

\[
L_{\mathrm{Mean}}
=
\frac{1}{K}\sum_{k=1}^{K}\ell_k
\]

## B2. 标准 EML

\[
L_{\mathrm{EML}}
=
-\log\left(
\frac{1}{K}
\sum_{k=1}^{K}e^{-\ell_k}
\right)
\]

梯度：

\[
\nabla_\theta L_{\mathrm{EML}}
=
\sum_{k=1}^{K}
w_k\nabla_\theta\ell_k
\]

其中：

\[
w_k=
\frac{e^{-\ell_k}}
{\sum_{j=1}^{K}e^{-\ell_j}}
\]

本轮保持 P62 的标准 EML 实现。

不使用温度化 EML。

不加入熵正则。

不加入额外辅助 Loss。

## B3. 硬选择最低损失视图

\[
L_{\mathrm{Hard}}
=
\min_{k=1,\dots,K}\ell_k
\]

动态选择当前模型最容易学习的视图。

每个训练更新都重新计算全部视图的 NLL。

仅选中的视图参与有效梯度。

固定并记录平局处理规则。

## B4. 固定最优视图

使用冻结初始 MatterGPT 对训练集中每个晶体的所有等价视图计算 NLL。

选择：

\[
k^*(G)
=
\arg\min_k\ell_k(\theta_0)
\]

训练目标：

\[
L_{\mathrm{Fixed}}
=
\ell_{k^*(G)}(\theta)
\]

训练开始后不再改变选中的视图。

不得使用验证或测试结构选择训练视图。

## B5. 数学边界

当前 EML 是有限认证视图集合上的概率质量优化。

不是：

- 全部晶体结构等价类的精确边缘似然。
- 完整图自同构积分。
- 完整变分推断模型。
- 全部可能生成路径的无偏似然估计。

论文必须准确说明算法边界。

---

# 五、P63-C：正式实验矩阵

| 编号 | 方法 | 作用 |
|---|---|---|
| A0 | Frozen MatterGPT | 实际生成能力基线 |
| A1 | 原始排序 MLE | 标准训练基线 |
| A2 | 多视图平均 MLE | 数据增强基线 |
| A3 | Hard-Min 动态最低损失视图 | 硬选择机制对照 |
| A4 | Fixed-Best 固定最优视图 MLE | 固定视图机制对照 |
| A5 | 标准 EML | 核心算法 |
| A6 | 标准 K2 MTP | 强训练算法对照 |

A0 不训练。

A1—A6 分别训练三个独立 Seed。

最多18次正式训练。

如果 A4 的固定最优视图与 A1 原始视图完全相同，并且数据顺序、Loss Reduction、计算路径和训练预算均相同，可以复用等价实验。

必须先提供等价性证明。

不能仅因为两种方法在大部分样本上相同，就合并结果。

## C1. A0：冻结 MatterGPT

复用 P62 所有训练臂的共同初始化 Checkpoint。

如果三个训练 Seed 共享同一个冻结起点，明确记录这一事实。

A0 可以在三个请求 Seed 下重新生成，但不能将其描述为三个独立训练模型。

## C2. A1：标准 MLE

使用原始 SLICES 表示。

保持原始 Transformer。

与其他方法匹配晶体曝光、Token 曝光和训练更新。

## C3. A2：多视图平均 MLE

使用 P62 已冻结的等价视图集合。

这是 A5 最重要的 Loss 对照。

## C4. A3：动态 Hard-Min

计算全部视图 NLL。

动态选择最低损失视图。

必须确保：

- 选择规则正确。
- 未选中视图没有有效 Loss 梯度。
- 不引入测试信息。
- 训练预算与 EML 公平。

## C5. A4：Fixed-Best

基于冻结起始模型预先选择每个晶体的最优视图。

记录：

- 选择原始视图的比例。
- 选择替代视图的比例。
- 各视图 NLL 差值。
- 与原始排序完全一致的样本比例。

## C6. A5：标准 EML

完全复用 P62 B2。

保持：

- 相同视图数量。
- 相同视图集合。
- 相同序列概率计算。
- 相同 LogSumExp。
- 相同 Loss Reduction。
- 相同属性条件。

不得为了提升 P63 结果修改 P62 EML 实现。

## C7. A6：标准 K2

复用 P46 已核验的 Parallel MTP 实现。

尽量使用：

- 与 P63 相同的初始模型。
- 相同训练晶体。
- 相同原始 Token 曝光。
- 相同训练更新次数。

辅助头和 Loss 权重沿用冻结标准 K2 配置。

额外参数量及计算成本必须单独报告。

历史 K2 作为外部参考，P63 新训练 K2 作为匹配训练预算对照。

W3 仅作为历史参考，本轮不重新训练 W3。

---

# 六、P63-D：数据和训练预算

## D1. 数据

完全复用 P62 已认证等价视图。

不扩展材料数据库。

不增加 DFT 标签。

不修改原始训练、验证、测试划分。

A2、A3、A4、A5 必须使用相同的候选视图集合。

特别检查：

- Crystal Group。
- 视图重复。
- 周期图等价。
- 属性条件一致性。
- EOS。
- Padding。
- 最大上下文长度。

## D2. 三个独立训练 Seed

优先选择三个尚未参与 P62 开发实验的新 Seed。

建议：

- Seed 101。
- Seed 102。
- Seed 103。

先核实历史使用记录。

如存在重复，选择其他未使用 Seed，并在训练前冻结。

同一个 Seed 内所有实验臂共享：

- Backbone 初始化。
- Batch Manifest。
- 数据组顺序。
- Optimizer。
- Learning Rate。
- Effective Batch Size。
- Gradient Accumulation。
- Precision。
- Gradient Clipping。

## D3. 训练步数

沿用 P62：

每个正式训练臂2,000次 Optimizer Updates。

保存：

- Step 0。
- Step 250。
- Step 500。
- Step 1000。
- Step 1500。
- Step 2000。

主要生成评价使用 Step 2000。

中间 Checkpoint 仅用于预注册的等时间比较和训练机制诊断。

不得根据正式生成测试结果选择最佳 Checkpoint。

## D4. 公平计算预算

重点匹配：

- Equal Crystal Exposure。
- Equal Token Exposure。
- Equal Optimizer Updates。
- Equal Active GPU Time。

对 A2/A3/A5，所有视图必须实际完成前向。

对 A3，记录未选中视图的前向和梯度开销。

对 A4，分别报告：

1. 固定视图的高效实际实现。
2. 与 EML 匹配训练曝光的对照实现。

如果固定视图不需要计算其他视图，其效率优势应当保留。

不能为了证明 EML 有优势，故意隐藏简单方法的计算效率。

同时确保所有实验臂采用一致的组间权重与有效 Token 归一化。

---

# 七、P63-E：EML 机制归因

这是本轮最重要的研究内容之一。

P62 已经发现 EML 的视图权重几乎全部集中在原始视图。

必须判断：

EML 是否实际上退化为 Hard-Min 或 Fixed-Best。

## E1. 视图 NLL 差值

定义：

\[
\Delta\ell
=
\ell_{\mathrm{alternative}}
-
\ell_{\mathrm{original}}
\]

分别记录：

- 初始化。
- Step 250。
- Step 500。
- Step 1000。
- Step 1500。
- Step 2000。

统计：

- 均值。
- 中位数。
- 分位数。
- 不同训练 Seed。
- 原始与替代视图分别占优的比例。

## E2. 视图权重熵

\[
H(w)
=
-\sum_kw_k\log w_k
\]

## E3. 有效视图数量

\[
ESS
=
\frac{1}{\sum_kw_k^2}
\]

统计 EML 在多少样本上真正使用多个等价视图。

例如：

- 最大权重超过0.90的比例。
- 最大权重超过0.99的比例。
- 最大权重超过0.999的比例。
- 有效视图数接近1的比例。

## E4. 视图选择切换

记录同一个晶体在训练不同阶段的最优视图是否改变。

重点回答：

1. 初始最优视图是否始终占优？
2. EML 是否发生动态视图选择切换？
3. Hard-Min 与 EML 的主要梯度来源是否一致？
4. Fixed-Best 是否已经足以解释全部收益？

## E5. 梯度归因

在预先冻结的一组训练 Batch 上比较：

- EML Gradient。
- Hard-Min Gradient。
- Fixed-Best Gradient。
- Multi-view MLE Gradient。

统计：

- 梯度余弦相似度。
- 梯度范数。
- 相对梯度差异。
- 不同 Transformer 层的梯度差异。
- LM Head 梯度差异。

必要时执行少量同优化器状态的反事实单步更新。

判断 EML 与 Hard-Min 是否实际产生不同的参数更新。

不能只依据 Loss 数值不同，就认定两个算法具有不同训练行为。

## E6. 结构生成归因

进一步分析：

- EML 是否降低训练结构复现率。
- 是否提高训练集外新颖性。
- 是否改变生成序列化顺序。
- 是否改善长距离引用。
- 是否降低早 EOS。
- 是否减少结构重复。
- 是否增加几何模式覆盖。

视图级概率集中不等于晶体级生成分布坍缩。

两者必须分别评价。

输出：

`reports/P63_view_probability_dynamics.md`

`reports/P63_hard_selection_equivalence.md`

`reports/P63_gradient_attribution.md`

---

# 八、P63-F：微调过程中的生成分布变化

结合历史 P46 的冻结起点优势，增加一项独立机制诊断。

研究：

**训练为什么可能提高合法率，却降低训练集外新颖性？**

## F1. 中间 Checkpoint 评价

从三个 Seed 中预先选择一个诊断 Seed。

对 A1、A2、A3、A5、A6 的中间 Checkpoint 执行固定小规模开发请求评价。

建议：

- Step 0。
- Step 500。
- Step 1000。
- Step 1500。
- Step 2000。

每个 Checkpoint 使用100条固定 C2 开发请求。

开发请求不得混入正式确认请求。

## F2. 观察指标

- 合理率。
- 合理唯一率。
- 训练集外合理唯一率。
- 训练集匹配率。
- 几何多样性。
- 形成能代理 MAE。
- 目标属性有效命中率。
- 生成 Token 熵。
- EOS 分布。
- 相对冻结起点的预测 KL。

KL 评价必须明确是在相同固定上下文上的预测分布差异，还是自由生成轨迹上的统计差异。

不能混为一谈。

## F3. 目标

判断：

- 新颖性是否随着训练逐渐下降。
- EML 是否能够减缓这种退化。
- EML 的收益是否来自更少的分布偏移。
- Hard-Min 是否具有相同效果。
- K2 是否出现明显的训练结构复现增加。

本轮只做诊断。

不加入 KL Loss。

不训练新的防遗忘算法。

输出：

`reports/P63_finetuning_distribution_shift.md`

---

# 九、P63-G：正式端到端生成评价

## G1. 请求数量

每个训练 Seed、每个方法：

- C0：500条。
- C2：500条。

如果全部七臂、三个 Seed 均按此执行，预计21,000条正式生成请求。

固定请求规模必须在正式结果揭盲前确定。

资源不足时，允许统一降低至每臂每种解码300条，但必须优先保证三个完整训练 Seed。

不能根据某个方法的中间效果选择性增加样本。

## G2. 请求清单

使用新的 Sampling Seed。

同一个 Seed 内各方法共享相同请求清单。

统一：

- 目标属性条件。
- Sampling Seed。
- Temperature。
- Top-k。
- Top-p。
- 最大序列长度。
- C0/C2。
- Tokenizer。
- CIF 重构。
- StructureMatcher。
- CPU Worker 数量。

保持历史材料数据划分。

新请求 Seed 不等于全新材料测试集。

## G3. 主指标

C2 下：

\[
Y_{\mathrm{novel}}
=
\frac{
N_{\mathrm{reasonable,unique,novel}}
}{
N_{\mathrm{requests}}
}
\]

即：

**训练集外合理唯一结构数除以全部生成请求数。**

主指标必须与 P62 保持一致。

## G4. 其他生成指标

- Syntax Validity。
- Parser Success。
- Reconstruction Rate。
- Reasonable Rate。
- Reasonable Unique Rate。
- Training-set Match Rate。
- Training-set-excluded Reasonable Unique Rate。
- Geometry Diversity。
- Formation Energy Proxy MAE。
- Target Hit Rate。
- End-to-end Throughput。

所有失败请求保留在分母。

## G5. 新颖性参考库

使用相同冻结参考结构库。

尽可能覆盖所有比较模型实际接触过的训练结构。

如果冻结 MatterGPT 的完整预训练结构库不可获得，必须明确：

本轮新颖性是相对已审计参考库的新颖性，不能宣称相对全部历史预训练数据都属于新结构。

## G6. 几何多样性

复用 P30/P62 冻结指纹。

报告：

- 平均两两几何距离。
- 平均最近邻距离。
- 独立角度指纹。
- 结构簇数量。
- 相同组成分层多样性。

采用等样本规模比较。

## G7. 属性控制

使用冻结 P0 形成能代理。

报告：

- 形成能代理 MAE。
- 代理模型覆盖率。
- 目标窗口命中率。
- 全部请求有效命中率。
- 共同请求组误差。

属性代理不等于 DFT。

不得将不同方法生成的不同结构称为同一结构上的配对物理属性误差。

---

# 十、P63-H：主要比较与预注册门槛

正式训练和生成前冻结主要统计协议。

本轮分开判断：

1. 跨 Seed 可复现性。
2. 独立算法机制。
3. 实际生成系统价值。

不要将三个问题混为一个结论。

## H1. 一级：复现门

主要比较：

A5 EML vs A2 多视图 MLE。

建议要求：

- 三个 Seed 平均主指标提高至少3 pp。
- 三个 Seed 方向一致，或者至少不存在明确的单 Seed 严重退化。
- 预先冻结的请求级统计分析支持正向收益。
- 几何、合理率和属性护栏通过。

同时报告三个训练 Seed 的实际差值及标准差。

不能仅使用合并1,500条请求的区间代替跨 Seed 结论。

## H2. 二级：独立机制门

重点比较：

- A5 vs A3 Hard-Min。
- A5 vs A4 Fixed-Best。
- A5 vs A1 原始排序 MLE。

建议将2 pp 作为具有实际意义的额外机制收益参考门槛。

必须在正式训练前冻结具体判定标准。

如果 EML 优于普通多视图 MLE，但无法超过 Hard-Min 或 Fixed-Best：

只能证明相对平均多视图训练具有收益，不能证明软概率边缘化是必要机制。

如果区间较宽，标记 INCONCLUSIVE。

不能仅因为差异不显著就认定两个方法等价。

## H3. 三级：实际部署门

比较：

- A5 EML vs A0 Frozen MatterGPT。
- A5 EML vs A6 K2。

判断 EML 是否超过当前最强实际生成系统。

如果只优于普通 MLE，却低于冻结模型和 K2：

可以保留为训练目标层面的正向研究结果，但不能宣称已经获得最优生成系统。

后续可以研究 EML+K2，但不在本轮提前执行。

## H4. 质量护栏

沿用 P62 主要护栏：

- 合理率下降原则上不超过2 pp。
- 主要几何多样性至少保留对应强基线的90%。
- 形成能代理 MAE 恶化不超过0.05 eV/atom。

报告点估计与统计不确定性。

C0 必须完整报告。

如果 EML 仅改善 C2，而损害 C0：

准确定位为 C2 部署条件下的训练方法。

## H5. 多重比较

预先确定：

- 主要复现对照：A5 vs A2。
- 主要机制对照：A5 vs A3/A4。
- 实际系统对照：A5 vs A0/A6。

分别报告原始区间及适当的多重比较控制。

不能事后从多个对照中只选择最有利的结果。

---

# 十一、P63-I：计算效率分析

必须记录：

## I1. 训练成本

- GPU Active Time。
- 任务墙钟时间。
- Forward Time。
- Backward Time。
- Optimizer Time。
- 峰值显存。
- 可训练参数量。
- 有效 Token/s。
- 每次更新的视图数量。

## I2. 等训练时间

使用保存的中间 Checkpoint 进行近似等活跃 GPU 时间比较。

不能根据正式生成结果挑选时间匹配点。

## I3. 推理成本

由于 EML 不增加原始 MatterGPT 推理网络参数，理论上应保持原有模型计算结构。

但实际生成长度和 CPU 重构开销仍可能变化。

必须实测：

- Token/s。
- 平均生成长度。
- CIF 重构时间。
- StructureMatcher 时间。
- 合理唯一结构/分钟。
- 训练集外合理唯一结构/分钟。

不能只根据模型参数量相同，就宣称实际端到端速度完全相同。

---

# 十二、P63-J：最终 GO/STOP 判定

分别给出以下三个判定。

## J1. Replication

EML 相对多视图 MLE 的收益是否得到三 Seed 复现？

## J2. Mechanism

EML 是否具有独立于硬视图选择和固定视图选择的收益？

## J3. Deployment

EML 是否达到或超过冻结 MatterGPT 和 K2？

### 情况一：全部通过

EML 具备较强的第二算法候选证据。

允许进入 P64：

EML + K2 联合训练及最终论文消融。

### 情况二：复现通过，机制通过，但实际部署未通过

保留 EML 作为有效训练目标候选。

允许研究 EML+K2 的互补性。

不能宣称已经超越最强系统。

### 情况三：复现通过，但 Hard-Min 或 Fixed-Best 达到相同或更好效果

优先分析简单视图选择机制。

不能将 EML 的全部收益归因于软边缘化。

如果简单方法具有实际价值，可以重新定位论文贡献，但必须进行独立验证。

### 情况四：复现不通过

停止当前标准 EML 配置。

不重新搜索温度参数。

不增加熵正则。

不立即修改网络结构。

保留 TLS 作为下一独立复验候选。

### 情况五：证据不足

标记 INCONCLUSIVE。

区分：

- 计算预算不足。
- 统计功效不足。
- 工程失败。
- 科学假设未获支持。

不得将所有情况统一描述为算法无效。

---

# 十三、P64 联合训练预案

本轮只生成预案，不实际启动。

如果 EML 的独立收益通过 P63 验证，下一阶段研究：

\[
L_{\mathrm{total}}
=
L_{\mathrm{EML}}
+
\lambda L_{\mathrm{MTP}}
\]

至少设置：

| 方法 | 主任务 | 辅助任务 |
|---|---|---|
| MLE | 标准 MLE | 无 |
| EML | 边缘似然 | 无 |
| K2 | 标准 MLE | MTP |
| EML+K2 | 边缘似然 | MTP |

如果使用多视图 MTP，必须明确：

- 辅助损失是否对全部视图平均。
- 是否使用 EML 权重。
- 权重是否 Stop Gradient。
- 是否存在辅助头与主任务梯度冲突。

不能默认 EML 与 K2 的收益可以直接相加。

---

# 十四、执行环境与资源配置

服务器：

`compute-2`

允许使用物理 GPU：

**GPU 0、GPU 5。**

允许与其他任务共享。

不得独占。

不得终止其他任务。

不得修改其他任务配置。

## 14.1 启动检查

```bash
nvidia-smi
nvidia-smi -L
nvidia-smi pmon -c 1
lscpu
free -h
df -h
```

记录 GPU 物理设备映射、可用显存、其他进程及 CPU 资源。

## 14.2 调度

建议建立统一实验队列：

- 每张 GPU 使用独立任务 Worker。
- 按 Seed 和实验臂分层调度。
- 共同基线完成后继续执行剩余任务。
- 尽可能让指定 GPU 保持有效工作。
- 不抢占其他任务资源。
- 定期保存 Checkpoint 和队列状态。

如果共享负载差异明显，记录运行环境，不能将资源争用解释为算法速度差异。

## 14.3 GPU 预算

本轮建议上限：

**4 GPU·h。**

包括：

- 正确性冒烟。
- 最多18次训练。
- 中间 Checkpoint 诊断。
- 正式 C0/C2 生成。
- 等训练时间复评。

P62 实际消耗0.548 GPU·h。

本轮根据实际 Benchmark 重新估算，不将历史消耗直接视为本轮时间承诺。

如果4 GPU·h无法支持完整三 Seed 训练和公平评价：

优先保留 A2、A3、A4、A5 的完整机制比较。

同时保证冻结模型和 K2 的必要评价。

不得在查看正式结果后选择性缩减弱基线。

如仍不能完成，报告资源限制。

## 14.4 CPU 超时管理

沿用 P62 已通过的 CPU 重构超时处理。

必须：

- 单候选独立超时。
- 卡死 Worker 自动回收。
- 请求级断点保存。
- 支持重启和继续。
- 超时计为失败。
- 所有方法使用相同规则。

避免再次出现 P61-C 单个 CPU 重构阻塞整个正式队列的问题。

---

# 十五、执行顺序

1. 核查 P62 全部结果与 EML 源码。
2. 复核集合级 Bootstrap 实现。
3. 冻结数据、视图和共同初始化。
4. 实现动态 Hard-Min。
5. 实现 Fixed-Best。
6. 验证 Loss Reduction 和梯度正确性。
7. 审计公平训练曝光。
8. 完成小规模训练冒烟。
9. 冻结三个新训练 Seed。
10. 冻结正式请求与统计门槛。
11. 完成三个 Seed 的 A1—A6 训练。
12. 完成中间 Checkpoint 分布诊断。
13. 完成冻结模型评价。
14. 完成全部正式 C0/C2 生成。
15. 完成 CIF 重构和结构去重。
16. 完成视图权重和梯度归因。
17. 完成新颖性、多样性和属性分析。
18. 完成实际计算成本比较。
19. 分别给出复现、机制、部署判定。
20. 提出 P64 是否放行的最终建议。

不要只输出计划。

完成审计和工程正确性验证后，必须实际执行预算内训练。

---

# 十六、交付目录与报告

新建：

`experiments/P63_eml_multiseed_mechanism_attribution/`

P14—P62 历史文件全部只读。

核心报告：

1. `reports/P63_P62_statistical_reaudit.md`
2. `reports/P63_unique_yield_statistics.md`
3. `reports/P63_data_and_initialization_audit.md`
4. `reports/P63_hard_min_implementation.md`
5. `reports/P63_fixed_best_implementation.md`
6. `reports/P63_gradient_correctness.md`
7. `reports/P63_training_configuration.md`
8. `reports/P63_training_budget.md`
9. `reports/P63_preregistered_analysis.md`
10. `reports/P63_training_results.md`
11. `reports/P63_per_seed_generation_results.md`
12. `reports/P63_multiseed_summary.md`
13. `reports/P63_view_probability_dynamics.md`
14. `reports/P63_hard_selection_equivalence.md`
15. `reports/P63_gradient_attribution.md`
16. `reports/P63_finetuning_distribution_shift.md`
17. `reports/P63_frozen_baseline_comparison.md`
18. `reports/P63_k2_baseline_comparison.md`
19. `reports/P63_diversity_novelty_analysis.md`
20. `reports/P63_property_control.md`
21. `reports/P63_equal_compute_analysis.md`
22. `reports/P63_replication_decision.md`
23. `reports/P63_mechanism_decision.md`
24. `reports/P63_deployment_decision.md`
25. `reports/P63_P64_execution_plan.md`
26. `reports/P63_final_decision.md`
27. `reports/P63_experiment_summary.csv`

保存：

- 全部训练配置。
- 数据和视图 Manifest。
- 初始 Checkpoint 哈希。
- 训练 Batch Manifest。
- 三 Seed Checkpoint。
- 训练曲线。
- 每个视图的 NLL。
- Hard-Min 选择记录。
- Fixed-Best 选择记录。
- EML 权重。
- 梯度诊断。
- 原始生成 Token。
- CIF。
- StructureMatcher 结果。
- 几何指纹。
- 代理属性结果。
- GPU/CPU 时间。
- 全部失败和超时记录。
- 统计脚本。
- 输入输出 SHA256。

---

# 十七、最终必须提供的核心结果表

## 表一：三个 Seed 的主指标

| 方法 | Seed1 | Seed2 | Seed3 | Mean | SD |
|---|---:|---:|---:|---:|---:|
| Frozen MatterGPT | | | | | |
| 原始 MLE | | | | | |
| 多视图 MLE | | | | | |
| Hard-Min | | | | | |
| Fixed-Best | | | | | |
| EML | | | | | |
| K2 | | | | | |

指标为 C2 训练集外合理唯一率。

冻结模型的三列对应请求 Seed，不代表独立训练。

## 表二：EML 核心对照

| 比较 | Seed1差值 | Seed2差值 | Seed3差值 | 平均差值 | 判定 |
|---|---:|---:|---:|---:|---|
| EML vs 多视图 MLE | | | | | |
| EML vs Hard-Min | | | | | |
| EML vs Fixed-Best | | | | | |
| EML vs 原始 MLE | | | | | |
| EML vs Frozen | | | | | |
| EML vs K2 | | | | | |

## 表三：完整生成质量

| 方法 | C0新颖唯一率 | C2新颖唯一率 | 合理率 | 几何距离 | 代理MAE | 吞吐 |
|---|---:|---:|---:|---:|---:|---:|
| Frozen | | | | | | |
| MLE | | | | | | |
| 多视图 MLE | | | | | | |
| Hard-Min | | | | | | |
| Fixed-Best | | | | | | |
| EML | | | | | | |
| K2 | | | | | | |

## 表四：机制归因

| 指标 | 初始化 | Step500 | Step1000 | Step2000 |
|---|---:|---:|---:|---:|
| 原始视图占优比例 | | | | |
| EML 平均最大权重 | | | | |
| 有效视图数量 ESS | | | | |
| 视图选择切换率 | | | | |
| EML/Hard-Min 梯度余弦 | | | | |
| EML/Fixed-Best 梯度余弦 | | | | |

---

# 十八、最终必须回答的问题

1. P62 的统计结果是否可靠？
2. EML 是否正确实现有限视图概率边缘化？
3. 三个新训练 Seed 是否复现 P62 的收益？
4. EML 是否优于多视图 MLE？
5. EML 是否优于原始 MLE？
6. EML 是否优于 Hard-Min？
7. EML 是否优于 Fixed-Best？
8. EML 是否事实上只学习原始视图？
9. EML 与 Hard-Min 的梯度差异有多大？
10. 是否存在动态视图选择切换？
11. 软边缘化是否具有独立价值？
12. EML 是否降低训练结构复现率？
13. EML 是否保持几何多样性？
14. EML 是否保持属性控制？
15. EML 是否改善 C0？
16. EML 是否改善 C2？
17. EML 是否超过冻结 MatterGPT？
18. EML 是否超过等预算 K2？
19. 微调是否造成生成分布退化？
20. EML 是否能够减缓这种退化？
21. EML 的实际训练成本是多少？
22. EML 是否值得与 K2 联合训练？
23. EML 是否具有成为第二核心算法贡献的条件？

---

# 十九、严格执行纪律

1. 不覆盖 P62 历史结果。
2. 不修改 C0/C2。
3. 不修改 MatterGPT Backbone。
4. 不修改原始 Tokenizer。
5. 不新增材料数据。
6. 不开展 DFT。
7. 不重新搜索 EML 温度。
8. 不增加熵正则。
9. 不引入新的辅助 Loss。
10. 不重新训练 TLS。
11. 不提前启动 EML+K2。
12. 不使用测试结果选择最优视图。
13. 不允许不同多视图实验臂使用不同数据。
14. 不将额外数据曝光解释为 Loss 收益。
15. 不隐瞒 Hard-Min 或 Fixed-Best 的效率优势。
16. 不删除生成失败请求。
17. 不将等价字符串计为不同晶体。
18. 不将代理属性评价称为 DFT。
19. 不将请求级统计当成训练 Seed 统计。
20. 不将未显著差异直接解释为算法等价。
21. 不只与普通 MLE 比较。
22. 必须保留冻结 MatterGPT。
23. 必须保留 K2 强基线。
24. 不超过冻结 GPU 预算。
25. 不终止其他 GPU 任务。
26. 不为了获得 GO 而修改预注册标准。
27. 所有阴性结果完整归档。
28. 所有交付文件完成 SHA256 核验。

---

# 二十、最终执行指令

现在开始执行 P63。

使用 compute-2 物理 GPU 0、5，共享模式。

本轮只研究标准 EML 的三 Seed 可复现性和独立算法机制。

最重要的三个比较：

**EML vs 多视图 MLE。**

证明收益是否来自训练目标，而不是数据增强。

**EML vs Hard-Min / Fixed-Best。**

证明软边缘似然是否真的具有独立价值，而不是简单视图选择。

**EML vs Frozen MatterGPT / K2。**

证明新算法是否具有当前实际生成系统中的应用价值。

必须完成训练、端到端生成、结构评价、机制归因及最终科学判定。

不要继续无目标地寻找新的算法。

当前目标是将 P62 已经取得的真实生成收益转化为可复现、可解释、具有完整消融证据的硕士论文算法贡献。