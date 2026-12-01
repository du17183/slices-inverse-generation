# P85：Transformer 成熟架构横向对照与第二创新点筛选
# Transformer Architecture Benchmark for Conditional Crystal Generation

## 一、研究目标

项目目录：

`@PROJECT_ROOT@`

毕业论文：

《基于深度学习的材料逆向生成》

本人为计算机专业硕士研究生，需要两个具有实际收益、可复现性和一定计算机算法深度的创新点。

不要求达到顶级会议的创新程度。

允许参考成熟论文中的 Transformer 架构，并针对 MatterGPT、SLICES 序列和晶体条件生成进行有实际收益的改进。

当前第一核心算法候选：

**C2：动态端点引用与闭合预算约束解码。**

当前第二核心算法：

尚未确定。

现有强基线：

- Frozen MatterGPT。
- Frozen MatterGPT + C2。
- Frozen MatterGPT + C2 + Temperature 1.08。
- D20000 Conditional MLE。
- K2 Parallel MTP。

本轮重新转向 Transformer 网络架构研究。

不再优先研究：

- BSP。
- LoRA。
- AdaLoRA。
- PCF。
- K2 预测头变体。
- CVAE。
- 离散扩散。
- 几何重构。
- 多样性搜索。
- 重复的数据审计。

本轮核心研究问题：

**已有成熟 Transformer 架构改进，能否在保持 MatterGPT 原始预训练能力的基础上，提高 SLICES 晶体条件生成性能？**

首先验证成熟架构的实际收益。

如果存在有效架构，再针对 SLICES 的节点声明、端点引用、周期边事件和属性条件设计改进机制。

---

## 二、历史研究证据

### 2.1 数据基础

P81 已恢复：

- 22,821个外部 MP-20 结构的形成能与带隙标签。
- 24,522个可用于监督训练的结构。
- D20000 大规模真实标签训练集。

本轮统一使用 P81/P82 封存的 D20000。

不再局限于历史1847条小规模训练数据。

不新增伪标签。

### 2.2 当前训练基线

P83 已确认：

| 训练预算 | MLE联合产出 | K2联合产出 | K2−MLE |
|---|---:|---:|---:|
| 等更新步数 | 48.89% | 49.00% | +0.11 pp |
| 等主任务Token | 37.56% | 43.00% | +5.44 pp |
| 等CUDA更新时钟 | 43.11% | 43.44% | +0.33 pp |

等主任务 Token 下，K2 的训练 Seed 级95% CI 为 [+1.71,+9.18]。

K2 保留为强训练基线。

P83 的 STOP 表示没有确认等训练时间优势，不表示 K2 在所有预算下均无收益。

本轮不重新研究 K2 变体。

### 2.3 历史架构失败证据

重点核查：

- P17：Cross-Attention/Gate。
- P18：Graph Bias。
- P20：多视图对比学习。
- P21：属性条件编码。
- P57：GA-SRM。
- P68：Conditional Transformer VAE。
- P76—P78：BSP。

本轮必须说明新候选架构与历史失败机制之间的区别。

不得把原有失败模块重新命名后再次训练。

历史核查只做必要的源码确认，不开启新的长期诊断阶段。

---

## 三、P85-A：成熟论文与官方源码复现

本轮优先验证四种架构。

开始实现前必须读取原始论文和可获得的官方源码，确认真实公式、模块位置、初始化方式和训练设置。

如果此前提供的论文链接、版本或代码地址有误，必须核实并修正。

### A1. ResFormer

论文：

**Value Residual Learning**

参考地址：

https://aclanthology.org/2025.acl-long.1375/

重点研究：

- Value Residual Learning。
- 跨层 Value 复用。
- 浅层信息保留。
- Value 残差融合。
- 参数和数据效率。

基本机制：

传统 Attention：

\[
O_l=
\operatorname{Softmax}
\left(
\frac{Q_lK_l^\top}{\sqrt d}
\right)V_l
\]

引入浅层 Value：

\[
\widetilde V_l
=
\alpha_lV_1+\beta_lV_l
\]

\[
O_l=
\operatorname{Softmax}
\left(
\frac{Q_lK_l^\top}{\sqrt d}
\right)\widetilde V_l
\]

实际融合公式以原论文为准。

研究假设：

SLICES 结构序列包含前部节点声明和后续节点引用，跨层 Value 信息复用可能有利于保留原始元素、节点和局部结构信息。

与 P57 的区别：

不建立独立外部节点记忆，不增加 SSM 模块，不直接修改 Attention Score，而是在 Transformer 内部进行 Value 信息复用。

本轮只验证静态或原论文标准 Value 残差机制。

不加入结构事件门控。

### A2. Canon Layers

论文：

**Physics of Language Models: Part 4.1, Architecture Design and the Magic of Canon Layers**

参考地址：

https://arxiv.org/abs/2512.17351

代码：

https://github.com/zhuzeyuan/PhysicsLM4

重点研究：

- 局部 Token 特征融合。
- 因果局部卷积或混合。
- Canon 模块插入位置。
- 局部信息传播。
- Transformer 序列建模效率。

简化表示：

\[
z_t=\sum_{j=0}^{k-1}W_jh_{t-j}
\]

实际实现遵循原论文和官方代码。

SLICES 存在明确的结构事件，例如：

`U V 周期标签`

因此，局部 Token 融合可能有助于学习边事件内部的组合关系。

注意：

必须核查当前 Tokenizer 的实际事件宽度。

不能直接假设所有周期边事件都恰好占三个模型 Token。

本轮采用普通 Canon 机制。

不使用事件类型、周期图或未来结构信息。

不修改 SLICES 序列顺序。

### A3. DenseFormer

论文：

**DenseFormer: Enhancing Information Flow in Transformers via Depth Weighted Averaging**

论文：

https://arxiv.org/abs/2402.02622

官方代码：

https://github.com/epfml/DenseFormer

核心机制：

Depth Weighted Averaging，DWA。

\[
\widetilde h_l=
\sum_{i=0}^{l}\alpha_{l,i}h_i
\]

通过跨层特征加权融合，使高层 Transformer 能够利用前面多个层级的表示。

研究假设：

MatterGPT 的不同 Transformer 层可能分别包含：

- 元素和节点身份信息。
- 局部结构关系。
- 周期图关系。
- 属性条件信息。
- 高层序列生成信息。

DenseFormer 可能改善这些信息在网络深度方向上的传递。

本轮仅验证原始 DWA 机制。

不新增属性感知动态权重。

### A4. Gated Attention

论文：

**Gated Attention for Large Language Models: Non-linearity, Sparsity, and Attention-Sink-Free**

论文：

https://arxiv.org/abs/2505.06708

官方代码：

https://github.com/qiuzh20/gated_attention

重点研究：

- Attention 输出门控。
- Head-specific gating。
- 非线性信息选择。
- Attention Sink。
- 训练稳定性。

简化形式：

\[
O_l=
g_l(x)\odot\operatorname{Attention}(Q_l,K_l,V_l)
\]

实际门控位置和形式以原论文为准。

本轮优先复现论文中具有明确收益的 Attention 输出门控版本。

与 P17 的区别：

P17 主要研究属性条件融合与 Cross-Attention/Gate。

本轮修改原始自注意力内部的信息传递机制，不引入额外属性编码器或 Cross-Attention 分支。

### A5. 后续候选暂不启动

本轮暂不训练：

- SATFormer。
- Attention Residuals。
- Depth-Attention。
- Differential Transformer。
- Engram。
- MoE。

如果第一批成熟架构出现收益，再从中选择最相关的成熟方法作为深化对照。

不一次引入十余种复杂架构。

---

## 四、P85-B：预训练权重兼容与函数保持初始化

这是本轮最重要的工程要求。

上述论文的大部分正向收益来自从头预训练。

本项目使用已有 MatterGPT 权重进行架构改造，因此不能直接采用会破坏原模型输出的随机初始化。

必须优先保证：

**新增架构在训练开始前尽可能保持原始 MatterGPT 的计算函数。**

### B1. ResFormer 初始化

可采用：

\[
\widetilde V_l=V_l+\gamma_lV_1
\]

初始：

\[
\gamma_l=0
\]

或者使用原论文融合公式的等价恒等初始化。

要求：

- 初始 Attention 输出保持一致。
- 新增融合参数具有有效梯度。
- 不修改原始 Q/K/V 权重。
- 不引入未来 Token 泄漏。

### B2. Canon 初始化

新增局部融合残差：

\[
\widetilde h_t
=
h_t+\operatorname{Canon}(h_{\leq t})
\]

初始新增残差输出为零。

必须避免同时将多个串联参数初始化为零而导致新增分支无法学习。

验证：

- 初始输出保持。
- 局部融合参数可获得梯度。
- 只能访问当前及历史 Token。
- Padding 和序列边界正确处理。

### B3. DenseFormer 初始化

初始 DWA 权重：

\[
\alpha_{l,l}=1
\]

\[
\alpha_{l,i}=0,\quad i<l
\]

即初始只使用当前层表示。

训练过程中允许学习其他层的融合权重。

验证：

- 初始 Hidden State 保持。
- 跨层融合参数存在梯度。
- 不产生非因果信息泄漏。

### B4. Gated Attention 初始化

原始 Sigmoid 门控在零输入时通常为0.5，直接插入可能改变原始预训练 Attention 输出。

因此需要采用能够保持初始单位门控的适配方式。

例如：

\[
g(x)=2\sigma(W_gx+b_g)
\]

当新增门控权重和偏置为零时：

\[
g(x)=1
\]

此时：

\[
g(x)\odot O=O
\]

注意：

上述方式属于函数保持迁移适配，并不自动等同于论文原始门控参数化。

必须明确记录差异。

不能把适配版本的实验结果直接宣称为原论文完整复现。

### B5. 统一工程验收

所有新增架构必须通过：

1. 原始 Checkpoint 正确加载。
2. 原始参数未被错误覆盖。
3. Step0 Logits 一致性测试。
4. 全序列与增量 KV Cache 推理一致性。
5. Forward 正常。
6. Backward 正常。
7. 新增模块梯度非零。
8. 因果 Mask 正确。
9. Padding Mask 正确。
10. Checkpoint 保存恢复正确。
11. C0/C2 推理兼容。
12. 无未来 Token 或目标属性标签泄漏。

使用 FP32 参考测试确定合理数值误差门槛。

不能要求不同计算内核和低精度模式一定逐位一致。

如果某一架构不能实现可靠的预训练权重迁移：

单独标记 ENGINEERING BLOCKED。

其他架构继续执行。

不能因为一个架构失败而停止全部实验。

---

## 五、P85-C：正式横向对照实验

### C1. 实验组

| 实验臂 | 模型架构 | 训练目标 |
|---|---|---|
| A0 | Frozen MatterGPT | 不训练 |
| A0-T | Frozen MatterGPT，T=1.08 | 不训练 |
| A1 | 原始 Transformer | MLE |
| A2 | 原始 Transformer + K2 | Parallel MTP |
| A3 | ResFormer | MLE |
| A4 | Canon Transformer | MLE |
| A5 | DenseFormer | MLE |
| A6 | Gated Attention Transformer | MLE |

共6个训练臂和2个冻结基线。

本轮新增架构全部使用普通 MLE。

不同时加入 K2，以便判断架构本身是否具有独立贡献。

如果新增架构获得收益，再在后续进行：

新架构 × MLE/K2

联合消融。

### C2. 训练数据

所有训练方法使用：

**P81/P82 封存的 D20000。**

统一：

- 数据 Manifest。
- 原始初始化权重。
- Tokenizer。
- 形成能条件。
- 最大序列长度。
- 验证集。
- 训练 Seed。
- Batch Size。
- 数据顺序。

带隙暂不作为新增评价变量。

不修改原始训练条件合同。

### C3. 训练预算

第一轮采用单 Seed Pilot。

建议训练 Seed：

8501。

所有训练方法最多训练2000 Updates。

保存：

- Step0。
- Step250。
- Step500。
- Step1000。
- Step1500。
- Step2000。

根据实际 Benchmark 冻结训练上限。

如果资源允许，可以为所有方法统一增加一个后期 Checkpoint，用于判断新增架构是否收敛不足。

不得只增加某个有利候选的训练预算。

### C4. 优化器配置

优先复用 P82 的成熟 MLE/K2 配置。

新增架构首先使用相同基础学习率和优化器。

允许一次有限的开发调参，检查新增模块的学习率与梯度尺度。

但必须：

- 给原始 MLE 基线相近的调参机会。
- 使用独立开发集。
- 记录调参成本。
- 不使用正式测试结果调参。

不进行大规模超参数搜索。

---

## 六、P85-D：公平训练预算

本轮不要求所有算法必须在每一种预算口径下同时获胜。

但必须明确收益属于哪种预算，并完整报告实际代价。

### D1. 相同主任务曝光量

主要比较使用相同有效主任务 Token 的训练快照。

记录：

- 有效非 Padding Token。
- Optimizer Updates。
- 样本曝光数量。
- 实际训练时间。
- 新增架构计算成本。

### D2. 相同训练时间

复用 P82/P83 的训练时间记录方式。

在正式实验前 Benchmark，并冻结共同 CUDA 更新时钟预算。

优先使用与 P83 可比较的60秒时间点；如果硬件环境或吞吐不同，应在正式实验前统一确定新的时间预算。

保存真实预算快照。

不使用事后插值伪造等时性能。

### D3. 独立验证集早停

沿用 P78—P82 的成熟验证集选步原则。

所有方法使用相同开发请求和选择规则。

允许 Step0 被选中。

正式测试前冻结选定 Checkpoint。

不能根据正式测试结果重新选步。

### D4. 完整成本

记录：

- 总参数量。
- 新增参数量。
- 可训练参数量。
- 峰值显存。
- 单步耗时。
- 有效 Token/秒。
- GPU持卡时间。
- CUDA更新时钟。
- 推理延迟。
- KV Cache 开销。
- CPU重构时间。

如果某个架构增加参数和计算但提高生成性能，仍可以具有研究价值。

但不能将其称为计算效率提升。

---

## 七、P85-E：正式生成评价

### E1. 全新请求

建议每个入选 Checkpoint 使用500条全新配对请求。

主属性目标：

\[
E_f=-1.00\pm0.35\ \mathrm{eV/atom}
\]

与 P76—P83 保持一致。

开发请求、正式测试请求和历史请求必须隔离。

所有方法使用相同正式 Request Manifest。

### E2. C2 主评价

所有正式模型使用：

- 原始 C2。
- 原始 Temperature。
- Top-k。
- Top-p。
- 最大序列长度。
- 首 EOS 截断。
- 原始 CIF 重构。
- 原始合理性规则。
- P81/P82 共同参考库。

A0-T 单独使用 Temperature 1.08。

不引入 P75 工程补丁作为额外变量。

### E3. C0 辅助评价

为了区分架构收益与 C2 约束收益，建议额外进行 C0 自然解码评价。

优先针对：

- Frozen。
- MLE。
- 四种新增架构。

每臂100—200条配对请求。

如果预算不足，可以在正式执行前统一缩小或取消 C0 辅助评价。

C2 正式评价为优先任务。

不能根据 C0/C2 哪个结果更好来改变主要评价口径。

### E4. 属性评价器

主评价器：

**官方冻结 ALIGNN。**

辅助评价器：

**P0。**

不重新开启属性评价准入审计。

不要求新增 DFT 验证后才能训练。

本轮属于计算机算法探索性实验。

P84 的 DFT 任务独立进行。

不得将代理属性评价称为真实 DFT 属性验证。

### E5. 核心指标

主要评价指标：

\[
Y_{\mathrm{joint}}
=
\frac{
N_{\mathrm{reasonable,unique,novel,proxyhit}}
}{
N_{\mathrm{requests}}
}
\]

即合理、唯一、共同参考库外且命中目标属性代理窗口的结构产出率。

全部失败请求进入分母。

同时报告：

- 合理结构率。
- 合理唯一率。
- 共同库外合理唯一率。
- ALIGNN联合产出率。
- P0联合产出率。
- 目标形成能MAE。
- 属性评价覆盖率。
- 重复结构率。
- 微调训练集匹配率。
- E2/E3覆盖。
- 几何多样性。
- 验证NLL。
- 训练成本。
- 推理成本。

验证 NLL 改善不能直接替代自由生成收益。

---

## 八、P85-F：快速架构机制分析

本轮不开展大规模理论诊断。

优先完成正式生成。

只对有明显收益或明确负向结果的架构进行有限机制分析。

### F1. ResFormer

统计：

- 各层 Value 残差权重。
- 浅层 Value 复用比例。
- 不同 Attention Head 的变化。
- 节点声明阶段的 Token NLL。
- U/V端点引用阶段的 Token NLL。
- 周期标签预测准确率。
- EOS预测表现。

重点回答：

跨层 Value 复用是否改善了周期结构序列建模？

### F2. Canon

统计：

- 局部融合参数范数。
- 不同位置的局部融合变化。
- 边事件完整预测准确率。
- U/V节点引用预测。
- 周期标签预测。
- 边事件边界附近的预测误差。

重点回答：

局部特征融合是否对 SLICES 边事件生成有价值？

### F3. DenseFormer

统计：

- DWA 权重矩阵。
- 各层跨层融合比例。
- 浅层、中层、深层信息利用。
- 表征相似度。
- 原始生成分布漂移。

重点回答：

跨层信息融合是否提供独立生成收益？

### F4. Gated Attention

统计：

- 门控系数分布。
- Attention Head 激活情况。
- 不同 Token 类型的门控差异。
- Attention Entropy。
- 输出稀疏性。
- 生成稳定性。

重点回答：

Attention 输出门控是否改善了信息选择和结构生成？

### F5. 机制证据限制

权重大小、门控变化和梯度范数只能提供候选机制证据。

不能仅凭这些统计认定某个模块产生了因果收益。

如果架构出现正向生成结果，使用独立 Checkpoint 副本开展有限的模块关闭或恒等恢复干预。

模块关闭导致性能下降，也不能自动证明所有收益均来自论文所声称的机制。

---

## 九、P85-G：如何判断候选算法是否有效

本轮采用单 Seed 探索性实验。

不要求第一次实验就达到最终论文确认标准。

首先判断是否存在值得深入研究的实际收益。

### G1. 生成性能收益

建议候选架构满足：

- 相比原始 MLE，ALIGNN联合产出至少提高3 pp。
- 配对请求级区间支持正向收益。
- P0没有明确相反结果。
- 共同库外合理唯一率没有明显退化。
- 相比 K2 和 Frozen T1.08 具有实际竞争力。

建议结构质量探索性护栏：

共同库外合理唯一率下降不超过2 pp。

具体门槛在正式测试前冻结。

### G2. 结构生成收益

如果某个架构：

- 显著提高 C0 合理唯一产出。
- 或显著提高 C2 共同库外合理唯一产出。
- 且属性联合产出没有明显损失。

也可以作为有效候选。

本轮不强制所有候选都必须通过属性命中率提升获得研究资格。

但如果架构的收益仅在 C0 下出现，而 C2 下完全消失，需要明确其与第一创新点是否重复。

### G3. 数据与学习效率收益

如果在相同有效主任务 Token 下：

- 新架构获得更高生成联合产出。
- 或较少训练曝光达到相近性能。
- 且实际计算成本可接受。

也可以作为正向研究信号。

即使等训练时间结果未获胜，也不能直接否定该算法在监督学习效率方面的价值。

但必须明确额外计算代价。

### G4. CONDITIONAL GO

出现以下情况之一：

- 候选比 MLE 有正向收益，但区间较宽。
- 候选达到 K2 的生成性能，但具有其他明确结构优势。
- 候选在特定结构规模或序列长度下具有稳定收益迹象。
- 候选架构存在明确且可改善的性能缺陷。

允许进行一次针对性复验。

不立即认定第二创新点已经成立。

### G5. STOP

如果某种架构：

- 自由生成没有明显收益。
- 仅改善 Teacher-forced NLL。
- 破坏原有生成能力。
- 显著增加计算成本且无相应性能收益。
- 不能保持因果推理或预训练权重兼容。

停止当前具体架构适配版本。

不无限增加复杂度挽救阴性结果。

由于本轮主要是从已有 Checkpoint 迁移微调，STOP 不等于证明该架构在从头预训练条件下无效。

### G6. 统计方法

使用 Request Group 配对 Bootstrap。

建议4000次。

正确处理合理唯一和参考库外集合型统计。

单训练 Seed 的请求区间不能视为跨训练 Seed 的置信区间。

多个架构的横向筛选具有选择偏差。

因此，表现最好的架构必须使用全新请求和新训练 Seed 独立复验，不能直接将本轮最大收益作为最终论文结论。

---

## 十、P85-H：有效架构的针对性创新

本轮只验证成熟算法。

如果获得收益，再依据实际机制选择一个方向深化。

### H1. ResFormer 有收益

下一步候选：

**结构事件感知的 Value 残差 Transformer。**

研究：

\[
\widetilde V_{l,t}
=
(1-g_{l,t})V_{l,t}
+
g_{l,t}V_{1,t}
\]

门控可以依赖：

- 当前可见 Token 类型。
- 当前已知结构事件。
- 节点引用状态。
- 序列位置。

必须比较：

- 原始 Transformer。
- 标准 ResFormer。
- SATFormer 或其他成熟动态 Value 残差机制。
- 针对 SLICES 的结构事件适配。

不得把普通动态门控称为全新算法。

### H2. Canon 有收益

下一步候选：

**结构事件感知的局部融合 Transformer。**

普通 Canon 使用固定局部窗口。

候选改进：

根据当前已知的结构事件边界和 Token 角色，调整局部融合范围或融合权重。

研究：

- 固定窗口局部融合。
- 边事件内局部融合。
- 跨事件局部融合。
- 局部信息与全局 Attention 联合建模。

必须保证因果性。

生成当前 Token 时，不能读取尚未生成的端点或周期标签。

### H3. DenseFormer 有收益

下一步候选：

**结构与属性条件感知的跨层特征聚合。**

原始 DenseFormer 使用深度加权融合。

候选改进：

根据当前序列状态动态选择不同 Transformer 层的表示。

必须与：

- 标准 DenseFormer。
- 通用 Attention Residuals。
- 固定跨层融合。

进行比较。

### H4. Gated Attention 有收益

下一步候选：

**结构状态感知的 Attention 输出门控。**

研究不同结构生成阶段是否需要不同的信息通道选择。

必须超过普通 Gated Attention。

不能仅仅把 Token 类型输入 Gate 就宣称创新。

### H5. 多个架构有收益

如果两个以上架构具有收益：

优先选择：

1. 收益较大。
2. 结构质量保持较好。
3. 工程改动较小。
4. 有明确的成熟算法缺陷。
5. 易于解释和消融。

的单个架构。

不立即将 ResFormer、Canon、DenseFormer 和 Gated Attention 全部堆叠到一个模型中。

### H6. 所有架构均无收益

如果四种架构都没有可复现的正向信号：

明确归档当前迁移微调实验。

只在出现明确证据表明初始化或训练阶段限制其学习时，考虑一次有限的从头训练对照。

不能自动追加大量新架构。

---

## 十一、服务器与资源配置

服务器：

`compute-2`

建议使用物理 GPU：

**0、6。**

共享模式。

启动前确认设备使用权限和实际可用资源。

不得独占显卡。

不得终止其他进程。

不得修改其他任务配置。

GPU 总预算上限：

**4 GPU·h。**

包括：

- 四种架构工程测试。
- 六个正式训练臂。
- 开发集选步。
- 正式 C2 生成评价。
- 等训练曝光量对照。
- 等训练时间对照。
- 必要的 C0 和机制诊断。

启动检查：

```bash
hostname
nvidia-smi
nvidia-smi -L
nvidia-smi pmon -c 1
lscpu
free -h
df -h
```

执行策略：

- CPU 并行负责论文源码检查、模块实现和结构重构。
- GPU 并行或排队执行实际训练。
- 完成一个架构的必要测试后，可以立即启动其训练。
- 不必等待全部架构实现完毕后再开始使用 GPU。
- 支持断点续传。
- 资源不足时优先减少次要机制分析和 C0 评价规模。
- 必须保留 MLE、K2 与冻结基线。
- 不得在查看正式测试结果后单独减少某个方法的预算。

P84 DFT 任务与本轮独立。

不需要等待 DFT 计算完成。

---

## 十二、交付目录

新建：

`experiments/P85_transformer_architecture_benchmark/`

P14—P84 历史文件全部只读。

核心报告：

1. `reports/P85_protocol.md`
2. `reports/P85_related_work_and_implementation.md`
3. `reports/P85_function_preserving_validation.md`
4. `reports/P85_training_results.md`
5. `reports/P85_generation_results.md`
6. `reports/P85_equal_budget_and_efficiency.md`
7. `reports/P85_architecture_mechanism_analysis.md`
8. `reports/P85_next_innovation_recommendation.md`
9. `reports/P85_final_decision.md`
10. `reports/P85_experiment_summary.csv`

保存：

- 原始论文与代码版本。
- 新增架构源码。
- Git Commit。
- 原始 Checkpoint SHA256。
- 训练配置。
- 新增参数清单。
- 初始化一致性测试。
- 因果性单元测试。
- 训练 Checkpoint。
- 训练曲线。
- 开发集 Manifest。
- 正式请求 Manifest。
- SLICES。
- CIF。
- ALIGNN/P0预测。
- 结构匹配结果。
- Bootstrap。
- GPU/CPU资源账本。
- SHA256SUMS。

不生成大量重复 Markdown。

主要精力投入实际架构实现、训练与生成评价。

---

## 十三、最终必须提供的结果表

### 表一：核心生成性能

| 模型 | 选定Step | 合理唯一率 | 共同库外唯一率 | ALIGNN联合产出 | P0联合产出 |
|---|---:|---:|---:|---:|---:|
| Frozen | 0 | | | | |
| Frozen T1.08 | 0 | | | | |
| MLE | | | | | |
| K2 MTP | | | | | |
| ResFormer | | | | | |
| Canon | | | | | |
| DenseFormer | | | | | |
| Gated Attention | | | | | |

### 表二：训练与资源效率

| 模型 | 新增参数 | 验证NLL | 主任务Token | 训练时间 | 峰值显存 | 推理耗时 |
|---|---:|---:|---:|---:|---:|---:|
| MLE | | | | | | |
| K2 MTP | | | | | | |
| ResFormer | | | | | | |
| Canon | | | | | | |
| DenseFormer | | | | | | |
| Gated Attention | | | | | | |

### 表三：等预算对照

| 模型 | 等主任务Token联合产出 | 等训练时间联合产出 | 独立早停联合产出 |
|---|---:|---:|---:|
| MLE | | | |
| K2 | | | |
| ResFormer | | | |
| Canon | | | |
| DenseFormer | | | |
| Gated Attention | | | |

### 表四：C0/C2 解码效果

| 模型 | C0合理唯一率 | C2合理唯一率 | 架构独立收益 | 是否与C2互补 |
|---|---:|---:|---|---|
| MLE | | | | |
| ResFormer | | | | |
| Canon | | | | |
| DenseFormer | | | | |
| Gated Attention | | | | |

### 表五：第二创新点候选

| 架构 | 实际收益 | 额外成本 | 真实缺陷 | 针对性改进空间 | 裁决 |
|---|---|---|---|---|---|
| ResFormer | | | | | |
| Canon | | | | | |
| DenseFormer | | | | | |
| Gated Attention | | | | | |

---

## 十四、最终必须回答的问题

1. 四种成熟 Transformer 架构是否完成实际实现？
2. 是否成功迁移 MatterGPT 预训练权重？
3. 函数保持初始化是否通过测试？
4. 哪些架构具有实际生成收益？
5. 哪些架构仅改善验证 NLL？
6. 哪些架构能够保持原有生成能力？
7. 哪些架构提高库外合理唯一产出？
8. 哪些架构提高属性代理联合产出？
9. ResFormer 是否优于普通 MLE？
10. Canon 是否优于普通 MLE？
11. DenseFormer 是否优于普通 MLE？
12. Gated Attention 是否优于普通 MLE？
13. 是否有架构超过 K2？
14. 是否有架构超过 Frozen T1.08？
15. 等主任务 Token 下收益是否成立？
16. 等训练时间下收益是否成立？
17. 新架构是否增加显存和推理成本？
18. 架构收益是否与 C2 互补？
19. 哪个成熟架构最值得进一步研究？
20. 该架构存在哪个明确可改善的缺陷？
21. 如何针对 SLICES 提出具有独立收益的算法改进？
22. 是否值得进入三 Seed 独立复验？
23. 是否具备作为第二核心创新点的潜力？

---

## 十五、研究纪律

- 不修改 P83 历史 STOP 裁决。
- 不修改 C2。
- 不修改 Tokenizer。
- 不改变属性目标窗口。
- 不改变合理性评价标准。
- 不改变共同参考库。
- 不重新进行数据审计。
- 不以 DFT 未完成阻塞训练。
- 不新增伪标签。
- 不将代理属性预测称为真实 DFT。
- 不将原论文预训练收益直接外推至 MatterGPT。
- 不将函数保持适配版本冒充完整原论文复现。
- 不将成熟架构简单重新命名为原创算法。
- 不引入未来 Token 泄漏。
- 不使用正式测试结果选步。
- 不将请求级统计当作训练 Seed 级统计。
- 不强求所有算法必须在所有预算口径下同时获胜。
- 不隐瞒新增参数、计算和推理开销。
- 不为了增加创新深度而堆叠复杂模块。
- 不超过4 GPU·h。
- 不终止其他任务。
- 所有阴性结果完整保留。

---

## 十六、开始执行

现在开始执行 P85。

使用 compute-2，建议物理 GPU 0、6，共享模式。

首先阅读四篇论文的原始算法与官方源码，确认架构实现。

直接复用 P81/P82 的 D20000 真实监督训练数据和 MatterGPT 预训练 Checkpoint。

依次或并行完成：

1. ResFormer 实现与函数保持初始化。
2. Canon Layers 实现与因果性验证。
3. DenseFormer DWA 实现。
4. Gated Attention 实现与单位门控初始化。
5. 必要 GPU Forward/Backward 冒烟。
6. MLE、K2及四种新增架构的实际训练。
7. 独立开发集早停。
8. 全新请求下的 C2 生成评价。
9. 等主任务 Token 和等训练时间对照。
10. 必要的 C0 辅助评价。
11. 有效架构的最小机制分析。
12. 第二创新点候选排序。

不要只输出计划。

不要再进行多轮前置理论诊断。

不要等待 DFT。

本轮必须实际完成预算内的四种成熟 Transformer 架构训练与横向比较。

如果某个架构获得实际收益，下一轮直接围绕该架构的真实缺陷设计针对 SLICES 的改进。

如果存在多个有效架构，选择一个最具研究价值的方向深化。

最终目标：

**找到一种具有成熟论文基础、能够在 MatterGPT 上获得实际生成收益的 Transformer 架构，再通过结构感知、跨层融合、局部信息建模或注意力机制改进，使其成为具有计算机算法深度的第二核心创新点。**