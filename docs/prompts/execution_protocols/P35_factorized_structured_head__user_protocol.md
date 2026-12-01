# P35：基于 Pointer Network 的 SLICES 因子化结构化输出头研究

## 一、研究目标

项目目录：

`@PROJECT_ROOT@`

毕业论文：

《基于深度学习的材料逆向生成》

本阶段重点研究一个新的计算机方向算法：

**Factorized Structured Output Head for Autoregressive SLICES Generation**

中文：面向自回归 SLICES 生成的因子化结构化输出头。

核心研究问题：

当前 MatterGPT 使用标准 Transformer Language Modeling Head，对整个 SLICES 词表进行统一的 Next Token Prediction。

但 SLICES 中的部分 Token 具有明确的结构化语义：

- 节点声明。
- 节点编号引用。
- 边的第一个端点。
- 边的第二个端点。
- 周期平移标签。
- EOS 终止。

这些内容不完全等同于普通自然语言 Token。

因此研究：

**能否将普通 Flat LM Head 中负责边关系预测的部分，改造成基于 Pointer Network 和条件分类的因子化结构输出头，提高端点预测准确率和完整结构生成质量？**

### 算法来源

重点借鉴：

1. Pointer Networks，NeurIPS 2015。
   https://arxiv.org/abs/1506.03134

2. Structured Prediction。
   https://arxiv.org/abs/1412.6312

3. Autoregressive Structured Generation。

4. Hierarchical / Factorized Output Modeling。

必须实际核查论文、公式和开源实现。

不能把普通辅助分类头直接称为 Pointer Network。

### 当前研究基础

P14：MatterGPT v4.0.2 基线。

P16：C2 结构约束解码。

P18：增量 Prefix Parser 和因果性验证。

P19：合法端点集合归一化损失，STOP。

P30：C2 在 9 个 Checkpoint 上均提高合理结构产出，但几何多样性下降。

P34：MAP-Elites、GRPO 均 STOP。

当前结论：

C2 仍然是最强的结构生成基线。

第二个独立算法创新尚未确定。

### 本阶段的基本原则

1. 不修改 Transformer Backbone。
2. 不修改 C2 原始约束规则。
3. 不修改 Tokenizer 和词表。
4. 不重新设计材料物理约束。
5. 不增加无关的 Attention 模块。
6. 优先研究输出层的参数化方式。
7. 先做冻结 Backbone 机制验证。
8. 只有通过 CPU 门禁才进行 GPU Pilot。

新目录：

`experiments/P35_factorized_structured_head/`

P14—P34 的历史文件、Checkpoint、报告全部只读。

---

# 二、P35-A：SLICES 真实语法与输出位置审计

这是整个研究最重要的前置步骤。

不能直接假设 SLICES 的边一定以三个独立 Token 表示。

首先重新检查：

- SLICES 官方项目。
- MatterGPT v4.0.2 Tokenizer。
- MatterGPT 数据预处理代码。
- P18 增量 Prefix Parser。
- P19 合法端点损失实现。
- P19 真实端点数据。
- C2 约束解码器。

重点读取：

`experiments/P18_graph_attention_cpu/`

`experiments/P19_legal_endpoint_loss/`

以及：

`reports/code_audit.md`

### A1. 解析真实 SLICES 结构

必须从真实源码中确认：

1. 原子节点如何声明。
2. 节点编号如何表示。
3. 边的起始端点如何表示。
4. 边的第二端点如何表示。
5. 周期平移如何表示。
6. 一条边具体对应几个 Token。
7. 数字是否可能被拆分成多个 Token。
8. 是否存在多位数节点编号。
9. 同一节点能否被多条边引用。
10. 无向边的端点顺序是否具有规范性。
11. 自环和周期性自连接如何表示。
12. EOS 在什么情况下合法。

输出完整的语法解析图：

```text
SLICES Sequence
      |
      v
Node Declaration
      |
      v
Edge Record
      |
      +------ Endpoint U
      |
      +------ Endpoint V
      |
      +------ Periodic Translation
      |
      v
Completed Edge
      |
      v
Next Edge / EOS
```

上图仅为研究假设，必须根据真实 Parser 调整。

### A2. 建立 Token 到结构事件的映射

对每条训练和验证序列，建立：

- Token Position。
- Token ID。
- Token Type。
- Structure Event ID。
- Node ID。
- Edge ID。
- Endpoint Role。
- Periodic Label。
- Event Completion Position。

重点确定：

哪些 Token 可以直接映射到一个结构化预测事件。

如果端点编号由多个 Token 组成，必须研究是否可以通过确定性的序列化函数重新映射。

不能在没有验证 Token 映射的情况下，把多个 Token 随意合并为一个端点类别。

### A3. 输出审计

生成：

`reports/P35_slices_grammar_audit.md`

必须回答：

1. 当前词表中哪些 Token 表示节点。
2. 哪些 Token 表示端点。
3. 哪些 Token 表示周期平移。
4. 边记录是否能被唯一分解。
5. 分解是否与原始 Token 序列一一对应。
6. 是否存在无法因子化的特殊情况。
7. 能否保持原始自回归生成顺序。
8. 能否实现结构化输出与原始 SLICES 之间的无损序列化。

**如果边记录无法稳定映射到结构化事件，必须标记 BLOCKED，不能强行设计网络。**

---

# 三、P35-B：与 P19 的机制去重

这是第二个关键前置步骤。

P19 已经研究过：

- 原始 Flat LM Head。
- 普通端点加权损失。
- 合法端点集合归一化损失。

P19 的结论是：

合法集合内交叉熵有小幅改善，但没有可靠改善端点排名。

因此 P35 必须证明自己研究的是不同机制。

### P19 与 P35 的区别

| 维度 | P19 | P35 |
|---|---|---|
| 网络输出结构 | Flat LM Head | Factorized Structured Head |
| 端点表示 | 普通 Token ID | 节点 Pointer |
| 第一个端点 | 词表预测 | Pointer Selection |
| 第二个端点 | 词表预测 | 条件 Pointer |
| 周期标签 | 普通词表预测 | 独立分类头 |
| 主要改动 | Loss | 网络输出参数化 |
| 核心目标 | 改善合法集合内概率 | 学习结构化边关系 |

### 必须检查的情况

如果所谓 Pointer Head 实际上只是：

将节点编号映射到一个合法类别集合，然后在该集合上执行普通 Softmax。

那么它可能只是 P19 合法集合损失的另一种实现。

必须明确区分：

1. 对已有 Token Logits 进行合法集合归一化。
2. 通过节点隐藏表示构建 Key。
3. 通过当前边预测状态构建 Query。
4. 通过 Pointer Attention 直接选择节点。
5. 根据第一个端点条件化预测第二个端点。

只有后面这些真正改变了输出参数化，才有独立架构研究价值。

输出：

`reports/P35_p19_mechanism_dedup.md`

---

# 四、P35-C：设计因子化结构化输出头

## C1. 原始 MatterGPT 架构

原始模型：

\[
h_t=\operatorname{Transformer}(s_{<t},c)
\]

\[
z_t=W_{\mathrm{LM}}h_t
\]

\[
P(s_t|s_{<t},c)=\operatorname{Softmax}(z_t)
\]

其中：

- \(h_t\)：当前隐藏状态。
- \(W_{\mathrm{LM}}\)：原始 LM Head。
- \(z_t\)：整个词表的 Logits。

所有 Token 统一通过 Flat LM Head 预测。

## C2. 新架构总体设计

保留 Transformer Backbone：

\[
h_t=\operatorname{Transformer}(s_{<t},c)
\]

增加结构化输出分支：

```text
                 Transformer Backbone
                          |
                          v
                   Hidden State h_t
                          |
               +----------+----------+
               |                     |
               v                     v
          Original LM Head      Structured Head
               |                     |
               |              +------+------+
               |              |      |      |
               |              v      v      v
               |            Ptr-U  Ptr-V  Periodic
               |              |      |      |
               |              +------+------+
               |                     |
               +----------+----------+
                          |
                          v
                 Structured Serialization
                          |
                          v
                    SLICES Tokens
```

必须保留原始 LM Head 对非边结构 Token 的预测能力。

只对经过语法审计确认的结构化边事件替换输出路径。

不能将所有 Token 都强行改成 Pointer Prediction。

## C3. 节点表示

对于已经声明的节点 \(i\)，使用该节点声明位置对应的因果隐藏状态构造节点表示：

\[
k_i=W_k h_{p_i}
\]

其中：

- \(p_i\)：节点声明位置。
- \(h_{p_i}\)：节点声明时的 Transformer Hidden State。
- \(W_k\)：可训练 Key Projection。

必须使用当前序列中已经生成的节点。

不能使用未来节点。

不能使用完整 CIF 或完整晶体图。

不能使用测试结构信息。

所有节点表示必须来自当前可用的因果前缀。

## C4. 第一个端点 Pointer Head

当前边预测位置隐藏状态：

\[
q_u=W_qh_t
\]

对于已声明节点：

\[
e_i^{(u)}
=
\frac{q_u^\top k_i}{\sqrt d}
\]

合法候选集合：

\[
\mathcal N_t
\]

第一个端点概率：

\[
\boxed{
P(u=i|h_t,G_t)
=
\operatorname{Softmax}_{i\in\mathcal N_t}
(e_i^{(u)})
}
\]

其中 \(\mathcal N_t\) 必须来自真实 C2 和 Parser 允许的候选集合。

不能自行修改端点合法性规则。

## C5. 第二个端点条件 Pointer Head

第二个端点应当考虑第一个端点的选择结果。

可以设计：

\[
q_v=W_v[h_t;e_u]
\]

其中 \(e_u\) 为已选择第一个端点的节点表示。

然后：

\[
e_j^{(v)}
=
\frac{q_v^\top k_j}{\sqrt d}
\]

\[
\boxed{
P(v=j|u,h_t,G_t)
=
\operatorname{Softmax}_{j\in\mathcal N_t(u)}
(e_j^{(v)})
}
\]

候选集合 \(\mathcal N_t(u)\) 必须由真实 SLICES 语法和 C2 状态决定。

如果允许同一节点作为两个端点，必须保留该可能性。

如果某些边类型不允许自连接，则按照原始语法排除。

不能自行引入新的物理约束。

## C6. Periodic Label Head

在端点确定后，预测周期平移标签：

\[
q_\tau=W_\tau[h_t;e_u;e_v]
\]

\[
\boxed{
P(\tau|u,v,h_t,G_t)
=
\operatorname{Softmax}(q_\tau)
}
\]

Periodic Label 的类别数和具体含义必须从原始词表及 Parser 中读取。

不能预设标签数量。

如果周期平移由多个 Token 组成，需要根据实际 Tokenizer 设计相应的因子化输出。

## C7. 完整联合概率

对于一条边：

\[
e=(u,v,\tau)
\]

使用因子化概率：

\[
\boxed{
P(e|h_t,G_t)
=
P(u|h_t,G_t)
P(v|u,h_t,G_t)
P(\tau|u,v,h_t,G_t)
}
\]

需要证明该分解与实际 SLICES 序列化顺序一致。

如果原始 Token 顺序不是 U、V、Periodic，则按照实际语法重新排列条件分解。

不能为了方便改变 SLICES 的原始表示规则。

## C8. Structured Serialization

预测出：

\[
(u,v,\tau)
\]

之后，通过确定性 Serializer 转换回原始 SLICES Token。

必须保证：

- 节点编号正确。
- 多位数编号正确。
- 周期标签正确。
- Token 顺序正确。
- EOS 正确。
- 不丢失原始信息。

执行完整 Round-trip：

\[
S
\rightarrow
\text{Parse}
\rightarrow
\text{Structured Events}
\rightarrow
\text{Serialize}
\rightarrow
S'
\]

要求：

\[
S'=S
\]

对于所有纳入正式实验的训练和验证序列，必须完成 Round-trip 测试。

如果原始 SLICES 允许多种等价序列化形式，应采用规范化比较，同时保留原始 Token 序列对照。

---

# 五、P35-D：建立五种输出头对照

这是本阶段最重要的实验。

所有方法使用相同的 Transformer Backbone Hidden States。

第一阶段冻结 Backbone，只训练输出头。

设置：

| 编号 | 模型 | 目的 |
|---|---|---|
| H0 | Original Flat LM Head | 原始基线 |
| H1 | Endpoint Classification Head | 普通端点分类对照 |
| H2 | Endpoint Pointer Head | 验证 Pointer 机制 |
| H3 | Factorized Pointer U + V + Periodic | 完整结构化输出 |
| H4 | Parameter-matched Flat Head | 排除参数量因素 |

### H0：原始 Flat LM Head

完全复现 MatterGPT 原始输出。

### H1：Endpoint Classification Head

在相同合法节点集合上构建普通分类输出。

不使用 Pointer Attention。

用于区分普通分类和 Pointer Network。

### H2：Endpoint Pointer Head

只把端点预测替换为 Pointer Network。

周期标签暂时保留原始 LM Head。

### H3：完整因子化输出头

包括：

- Endpoint U Pointer。
- Conditional Endpoint V Pointer。
- Periodic Label Classifier。

### H4：参数量匹配的 Flat Head

增加与 H3 接近的可训练参数量，但仍使用普通 Flat LM Head。

用于排除仅仅因为增加参数而得到收益。

### P19 对照

必须将 P19 的历史结果纳入机制对照。

如果 P19 的训练数据、Checkpoint 和候选集合能够严格对齐，允许额外重跑一次小规模 CPU 对照。

不能将 P19 的失败结果简单忽略。

---

# 六、P35-E：冻结 Backbone 的 CPU 实验

## E1. 使用现有 Checkpoint

优先使用：

- P17 M1 Seed 42。
- P17 M1 Seed 43。
- P17 M1 Seed 44。

如果存在更合适的干净初始化 Checkpoint，也可以作为补充。

但必须说明各 Checkpoint 已经接受过哪些训练。

不能把不同训练阶段的 Checkpoint 混在同一个对照中。

## E2. 数据划分

使用 P26 冻结的 Crystal Group ID。

- Train：只训练输出头。
- Validation：选择模型和超参数。
- Test：保持封存。

同一晶体的不同 SLICES 等价表示必须属于同一个 Group。

同一个晶体的多个边事件不能跨 Train 和 Validation。

## E3. 特征提取

冻结 Transformer Backbone。

使用 Teacher-forced Evaluation 提取：

- 当前边预测位置的 Hidden State。
- 节点声明位置的 Hidden State。
- 当前 Prefix Graph State。
- 当前合法端点集合。
- 当前边事件标签。

所有特征必须能够从真实因果前缀获得。

不能使用完整未来结构构造输入。

缓存提取的 Hidden States，减少重复前向成本。

## E4. 输出头训练

分别训练 H0—H4。

所有实验：

- 相同训练样本。
- 相同验证样本。
- 相同训练 Seed。
- 相同优化器。
- 相同 Batch Size。
- 相同有效监督 Token 数。
- 相同训练预算。

由于输出头形式不同，必须分别报告参数量和每个事件的监督量。

如果 H3 使用一个边事件监督三个字段，不能简单拿它的三项 Loss 总和与 H0 的一个 Token Loss 直接比较。

需要统一报告：

1. 每个边事件的 NLL。
2. 每个真实 Token 的 NLL。
3. 完整序列 NLL。
4. 端点事件准确率。

## E5. 主要评价指标

### Endpoint U

- Top-1 Accuracy。
- Top-5 Accuracy。
- NLL。
- MRR。
- Brier Score。

### Endpoint V

- Top-1 Accuracy。
- Top-5 Accuracy。
- NLL。
- MRR。
- 按候选节点数量分组的准确率。

### Periodic Label

- Accuracy。
- NLL。
- Confusion Matrix。

### 完整边事件

- Edge Exact Match。
- 完整边记录准确率。
- 完整序列 NLL。
- Token Accuracy。

### 按难度分组

根据当前前缀的合法候选数量：

- 2—4 个候选。
- 5—8 个候选。
- 9 个以上候选。

必须确认这些分组在训练和验证中有足够样本。

重点检查 Pointer 是否只在候选集合很小时有效。

## E6. CPU 放行条件

GO：

1. H2 优于 H1。
2. H3 优于 H0。
3. H3 优于参数量匹配 H4。
4. U 和 V 的端点预测均有稳定收益。
5. Periodic Label 预测没有明显退化。
6. 三个 Checkpoint 的方向基本一致。
7. 结果不依赖未来信息。
8. Round-trip Serializer 正确。

CONDITIONAL GO：

如果端点预测明显改善，但完整序列 NLL 没有改善，可以允许进入小规模生成 Pilot，但不能直接认定网络架构有效。

STOP：

- H3 不优于 H0。
- H3 不优于 H4。
- H2 不优于 H1。
- 只在少数候选节点组中有效。
- Periodic Label 明显退化。
- 无法实现无损序列化。
- 因果信息泄漏。
- 端点映射错误。

输出：

`reports/P35_frozen_head_probe.md`

---

# 七、P35-F：P19 机制对照与因果验证

必须特别检查 P35 是否真正解决了 P19 没有解决的问题。

### F1. 机制比较

比较：

1. Flat LM Head。
2. Flat LM Head + Legal Endpoint Loss。
3. 普通 Endpoint Classifier。
4. Pointer Endpoint。
5. Factorized Pointer。

重点分析：

P19 的失败是否来自：

- 合法集合归一化本身无效。
- 全词表真值概率下降。
- 输出头不能利用节点表示。
- 第二端点预测具有条件依赖。
- 端点类别与节点表示缺少直接关联。

这些都只是待验证假设。

不能预先断言 P19 失败的根因。

### F2. 因果性

随机替换未来 Token。

检查：

- 节点 Key 是否发生变化。
- 当前 Pointer Logits 是否发生变化。
- 当前合法候选集合是否发生变化。
- 过去位置的 Hidden State 是否变化。

只允许依赖当前前缀中已声明的节点。

### F3. 端点顺序测试

对于允许端点交换的边，检查：

\[
(u,v,\tau)
\]

与：

\[
(v,u,-\tau)
\]

是否在原始 SLICES 语义下等价。

只有在原始表示规则明确允许的情况下，才进行等价性归并。

不能自行将无向边的端点顺序规范化。

输出：

`reports/P35_p19_ablation_and_causality.md`

---

# 八、P35-G：GPU Pilot 与完整模型训练

只有 CPU 输出头对照通过后，才允许进入 GPU。

### G1. 单 Seed Pilot

使用一个训练 Seed。

比较：

- G0：原始 MatterGPT。
- G1：MatterGPT + H3 Factorized Structured Head。
- G2：MatterGPT + H4 Parameter-matched Flat Head。

第一阶段只进行小规模端到端训练。

建议从 200—357 个更新开始。

具体预算根据实际训练速度确定。

保持：

- 相同初始化。
- 相同数据。
- 相同优化器。
- 相同监督 Token 预算。
- 相同训练更新数。
- 相同 C2。

不允许只延长 H3 训练时间。

### G2. 完整微调

如果冻结 Backbone 的 H3 已经显示稳定收益，再考虑解冻顶部 Transformer 层。

比较：

- Frozen Backbone + H3。
- Partial Unfreeze + H3。
- Full Fine-tuning + H3。

但这属于后续消融，不应在首个 Pilot 中同时扩展过多配置。

### G3. 生成评价

所有模型都必须完成：

- C0 原始采样。
- C2 结构约束采样。

主要评价：

1. Syntax Validity。
2. Parse Success。
3. Reconstruction Success。
4. Reasonable Structure Rate。
5. Unique Valid Structures。
6. Endpoint Error Rate。
7. Periodic Label Error Rate。
8. C2 Constraint Intervention Rate。
9. Geometric Diversity。
10. Novelty。
11. 每分钟合理且唯一结构产出。

特别关注：

**如果 H3 端点准确率提高，但 C2 的约束拒绝次数没有减少，合理唯一结构产出也没有增加，就不能认为结构化输出头改善了实际生成能力。**

---

# 九、P35-H：公平比较与统计

所有正式对照必须：

- 使用同一 Checkpoint。
- 使用同一数据划分。
- 使用同一 Tokenizer。
- 使用同一词表。
- 使用同一结构解析后端。
- 使用同一 C2。
- 使用同一首 EOS 读取程序。
- 使用同一结构合理性标准。

必须分别报告：

### 1. 输出头层面的效果

H0、H1、H2、H3、H4 的事件预测指标。

### 2. 完整模型层面的效果

完整序列生成与结构重构结果。

### 3. 计算成本

- 新增参数量。
- 单 Token 计算量。
- 每边事件计算量。
- GPU 显存。
- 单样本推理时间。
- C2 Parser 时间。
- 完整 Pipeline 时间。

### 4. Seed

先进行单 Seed Pilot。

通过后至少使用：

Seed 42、43、44。

正式结果必须报告三个 Seed。

不能将同一个模型的数万个端点事件视为数万个独立训练 Seed。

置信区间按照 Crystal Group 分组 Bootstrap。

---

# 十、P35-I：创新性与已有工作对照

必须检索：

1. Pointer Networks。
2. Neural Combinatorial Optimization。
3. Structured Prediction。
4. Graph-to-Sequence。
5. Molecular Graph Generation。
6. SMILES Pointer-based Generation。
7. Crystal Structure Autoregressive Generation。
8. Grammar-Constrained Generation。
9. PICARD。
10. XGrammar。
11. SLICES 原始生成和解码方法。

重点回答：

1. Pointer Network 是否已经用于分子或晶体序列生成？
2. 是否已有工作将端点引用从词表预测改为 Pointer Selection？
3. 是否已有因子化边预测头？
4. P35 的新颖性究竟来自哪里？
5. 是否只是标准 Pointer Network 在 SLICES 上的迁移？
6. 是否有独立的架构设计或概率建模贡献？

如果只是标准 Pointer Network 迁移，不得称为原创网络架构。

可以定位为：

**面向 SLICES 结构化边事件的 Pointer-based Output Parameterization。**

如果在此基础上增加了有实验支持的条件端点因子化机制，才能进一步讨论独立算法贡献。

输出：

`reports/P35_novelty_audit.md`

---

# 十一、P35 交付物

建立：

`experiments/P35_factorized_structured_head/`

生成：

1. `reports/P35_slices_grammar_audit.md`
2. `reports/P35_p19_mechanism_dedup.md`
3. `reports/P35_structured_head_architecture.md`
4. `reports/P35_token_event_mapping.md`
5. `reports/P35_roundtrip_serialization.md`
6. `reports/P35_frozen_head_probe.md`
7. `reports/P35_endpoint_prediction_analysis.md`
8. `reports/P35_periodic_label_analysis.md`
9. `reports/P35_p19_ablation_and_causality.md`
10. `reports/P35_gpu_pilot.md`
11. `reports/P35_C0_C2_generation_results.md`
12. `reports/P35_novelty_audit.md`
13. `reports/P35_decision.md`
14. `reports/P35_experiment_summary.csv`

所有实验保存：

- Config。
- Checkpoint。
- Token Event Manifest。
- Node Representation Cache。
- Endpoint Candidate Set。
- Prefix Graph State。
- 逐事件预测结果。
- 逐序列生成结果。
- 结构重构结果。
- 统计脚本。
- SHA256 清单。

---

# 十二、最终 GO / STOP 标准

### GO

必须同时满足：

1. SLICES 边事件可以稳定因子化。
2. Serializer 无损。
3. H2 优于 H1。
4. H3 优于 H0。
5. H3 优于参数量匹配的 H4。
6. P19 机制对照明确。
7. 三个 Seed 结果具有一致性。
8. 完整序列生成质量改善。
9. C2 合理且唯一结构产出改善。
10. 几何多样性没有明显恶化。
11. 计算成本合理。
12. 相对于已有 Pointer Network 工作存在清楚的技术贡献。

### CONDITIONAL GO

如果端点和边事件预测显著改善，但完整结构生成尚无充分证据：

允许补充单 Seed 生成实验。

不得直接进入论文核心创新结论。

### STOP

出现以下任意情况：

- 边事件无法无损分解。
- H3 不优于 H0。
- H3 不优于 H4。
- H2 不优于普通 Endpoint Classifier。
- 只改善局部端点指标。
- 完整生成没有改善。
- C2 约束介入次数没有下降。
- 结构多样性明显恶化。
- 计算成本过高。
- 没有区别于已有结构化输出方法的技术贡献。

---

# 十三、执行纪律

1. P14—P34 历史文件只读。
2. 不覆盖历史 Checkpoint。
3. 不修改 C2 规则。
4. 所有 C0 使用首 EOS 截断。
5. 不使用未经认证的旧 Alex 数据。
6. 不使用完整未来图构造 Pointer Key。
7. 不把 P19 合法集合损失冒充 Pointer Network。
8. 不把普通分类头冒充 Pointer Network。
9. 不把增加参数量带来的提升冒充结构化建模收益。
10. 不只报告端点准确率。
11. 不只报告最佳 Seed。
12. 不把代理模型预测当作 DFT。
13. 不在 CPU 门禁失败后启动完整 GPU 训练。
14. 不为了得到 GO 结果无限调整输出头结构。

如果语法审计发现因子化不成立，立即 BLOCKED。

如果冻结 Backbone 输出头没有独立收益，停止当前方案，不直接堆叠更多输出分支。

**本阶段最高优先级：证明 Pointer-based Factorized Output Head 相比普通 Flat LM Head 和参数量匹配对照，确实更适合 SLICES 的动态节点引用与边关系预测，并且这种局部改善能够转化为完整结构生成收益。**

现在开始执行 P35。