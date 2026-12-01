# P43：面向 SLICES 的结构化序列生成算法研究
# Structured Sequence Generation for SLICES-based Inverse Material Generation

## 一、研究任务与方向调整

项目：

`@PROJECT_ROOT@`

毕业论文：

《基于深度学习的材料逆向生成》

专业方向：

计算机科学与技术、深度学习、Transformer、生成式模型。

### 1. 本阶段研究目标

本阶段正式将研究重点从材料性质建模转向计算机算法创新。

不再把扩大 DFT 数据集、形成能计算协议认证、同组成材料排序作为当前主线。

前期 P42 已经证明：

- 1,847 个形成能训练结构对应 1,819 种独立组成。
- 只有 27 种组成具有两个及以上独立结构。
- 能核实同一计算口径的结构对为 0。
- 当前数据不适合直接开展组成残差生成和严格 Pairwise Structure Ranking。

因此，暂时停止 P43-D 数据扩展计划。

P42 和 P43-D 的历史报告保持只读，不删除，不覆盖。

本阶段不开展新的材料数据库大规模采集。

### 2. 现有数据基础

优先使用已经审计的数据：

| 数据 | 已有规模 | 用途 |
|---|---:|---|
| 无标签 SLICES 语料 | 24,668 条 | 自监督学习、结构化序列建模 |
| 额外 MP-20 结构 | 22,821 组 | 无标签结构序列学习 |
| 形成能监督训练结构 | 1,847 组 | 条件生成 |
| 带隙监督训练结构 | 1,847 组 | 条件生成 |
| P18 解析与 Token 映射记录 | 已有 | 结构事件提取 |
| P30 C2 生成基线 | 已验证 | 生成评价 |

实际使用前必须核查 P26 数据清单，确认这些数字之间的包含关系，不能将 24,668 和 22,821 直接相加。

不使用未经认证的旧 Alex 数据。

### 3. 两个核心算法候选

本阶段重点研究两个方向。

**方向 A：Grammar-aware Hierarchical Autoregressive Generation**

中文：语法感知的层次化自回归生成。

研究问题：

当前 MatterGPT 直接预测下一个 SLICES Token，能否改为先预测结构事件，再生成事件对应的 Token 内容？

计算机研究属性：

- Hierarchical Transformer。
- Event-level Sequence Modeling。
- Coarse-to-fine Generation。
- Structured Autoregressive Modeling。
- Hierarchical Decoding。

**方向 B：Grammar-aware Self-supervised Denoising**

中文：语法感知的结构化序列去噪预训练。

研究问题：

能否根据 SLICES 的真实语法和结构事件，对完整节点、边记录或事件片段进行破坏，再训练 Transformer 恢复原始结构？

计算机研究属性：

- Self-supervised Learning。
- Denoising Autoencoding。
- Span Corruption。
- Structured Sequence Modeling。
- Multi-task Pretraining。

这两个方向分别研究：

- 如何组织生成过程。
- 如何学习结构化序列表示。

不能预先认定它们具有独立收益，必须分别进行验证。

---

# 二、P43-A：历史实验审计与研究边界

首先读取 P14—P42 的相关报告。

重点：

### MatterGPT 基线

`experiments/` 中 MatterGPT v4.0.2 的基线报告。

### SLICES 语法

`experiments/P18_graph_attention_cpu/`

重点：

- 增量 Prefix Parser。
- Token Event Mapping。
- Causality Audit。
- 边端点和周期标签解析。

### 数据和预训练

`experiments/P26_dataset_reconstruction/`

`experiments/P27_pretrain_transfer/`

重点：

- 无标签语料来源。
- 数据分组。
- 自监督预训练结果。
- 等算力直接训练对照。
- 预训练与生成收益的关系。

### 约束生成

`experiments/P30_constrained_curriculum/`

重点：

- C2 结构约束解码。
- 结构有效率。
- 几何多样性。
- 端到端吞吐。

### 其他失败算法

重点读取：

- P17 Cross-Attention。
- P19 Legal Endpoint Loss。
- P20 Contrastive Learning。
- P27 Pretraining。
- P29 CFG。
- P34 MAP-Elites / GRPO。
- P35 Pointer Head。
- P36 Offline KD。
- P37 On-Policy GKD。
- P39 EOS Branching。
- P41 Hierarchical Coarse Plan。

建立算法去重表。

特别注意：

P41 的节点数—边密度粗计划已经 STOP。

本阶段的层次化生成不能再次采用同样的两个计划变量作为核心机制。

本阶段研究的是：

**基于真实 SLICES 语法事件的层次化序列生成，而不是预测材料结构规模后进行普通解码。**

### 研究边界

1. 不修改 P14—P42 历史实验。
2. 不覆盖历史 Checkpoint。
3. 不修改 C2。
4. 不修改原始 Tokenizer。
5. 不使用未经认证的数据。
6. 不启动 DFT。
7. 不启动 GPU 正式训练。
8. 不重复已经 STOP 的算法配置。
9. 不为了得到两个创新点而降低实验门槛。

新实验目录：

`experiments/P43_structured_sequence_research/`

---

# 三、P43-B：建立 SLICES 结构事件表示

这是两个方向共同的基础。

必须首先确认 SLICES 是否能够被稳定地转换为结构事件序列。

不能直接假设一条边对应三个独立 Token。

必须从真实 Parser 和 Tokenizer 中读取实际语法。

## B1. 结构事件定义

根据 P18 的实际解析结果，尝试提取：

- Node Declaration。
- Node Identifier。
- Edge Declaration。
- First Endpoint。
- Second Endpoint。
- Periodic Translation。
- Edge Completion。
- EOS。

具体事件边界以真实语法为准。

如果一个完整结构事件包含多个 Token，必须保留其原始 Token Span。

例如，候选结构：

```text
SLICES Token Sequence
        |
        v
Node Declaration Event
        |
        v
Node Declaration Event
        |
        v
Edge Event
        |
        +---- Endpoint U
        |
        +---- Endpoint V
        |
        +---- Periodic Label
        |
        v
Edge Completion Event
        |
        v
EOS
```

上图只是概念示意，必须依据官方 SLICES 语法和 P18 实际实现修正。

## B2. 事件表示格式

每个事件至少保存：

- Event ID。
- Event Type。
- Start Token Position。
- End Token Position。
- Original Token IDs。
- Event Payload。
- Prefix Graph State。
- Event Completion State。
- Next Event ID。

例如：

```python
event = {
    "event_type": "EDGE",
    "token_start": 15,
    "token_end": 20,
    "token_ids": [...],
    "payload": {...},
    "prefix_state": {...}
}
```

以上仅为数据格式示意。

真实字段必须根据 Parser 实现确定。

## B3. 无损往返验证

建立：

\[
S
\rightarrow
\operatorname{Parse}(S)
\rightarrow
E(S)
\rightarrow
\operatorname{Serialize}(E)
\rightarrow
S'
\]

要求：

\[
S'=S
\]

如果原始序列存在多种合法表示形式，则使用官方规范化规则进行比较，同时保存原始 Token ID。

必须检查：

- 多位数节点编号。
- 特殊 Token。
- 未完成边。
- 周期标签。
- EOS。
- 边记录顺序。
- 重复边。
- 不同合法序列化形式。

要求对至少 2,141 条已有训练和验证序列进行完整 Round-trip 检查。

如果失败，逐项定位，不允许静默丢弃。

## B4. 事件统计

统计：

- 每种 Event Type 的数量。
- 每个 SLICES 的事件数。
- 每个 Event 对应的 Token 长度。
- 不同事件的频率分布。
- 事件转移矩阵。
- 事件序列长度分布。
- 事件与图状态的对应关系。
- 事件预测难度。

特别分析：

Token 序列长度与 Event 序列长度的关系。

如果事件序列并没有明显减少建模复杂度，需要如实报告。

输出：

`reports/P43_event_representation_audit.md`

`reports/P43_event_statistics.md`

---

# 四、P43-C：方向 A——Grammar-aware Hierarchical Autoregressive Generation

这是本阶段第一优先级。

## C1. 研究动机

原始 MatterGPT：

\[
P(S|c)
=
\prod_{t=1}^{T}
P(s_t|s_{<t},c)
\]

直接预测每个 Token。

但 SLICES 包含具有不同语义层级的结构事件。

我们希望研究：

\[
P(E|c)
=
\prod_{k=1}^{K}
P(e_k|e_{<k},c)
\]

其中：

\[
E=(e_1,e_2,\ldots,e_K)
\]

每个 \(e_k\) 表示一个完整的结构事件。

最终：

\[
S=\operatorname{Serialize}(E)
\]

研究重点：

**能否将 Token-level Autoregressive Generation 改为 Event-level Hierarchical Autoregressive Generation？**

## C2. 候选架构一：Event-level Transformer

架构：

```text
Target Condition
       |
       v
Event Embedding
       |
       v
Event-level Transformer
       |
       v
Event Prediction
       |
       v
Event Payload Decoder
       |
       v
Original SLICES Tokens
       |
       v
C2 Constraint
```

Event-level Transformer 负责预测下一个结构事件。

Event Payload Decoder 负责生成事件内部的具体 Token。

必须保留原始 SLICES 语义。

不能因为事件级生成就改变材料结构表示。

## C3. 候选架构二：Hierarchical Event + Token Decoder

进一步研究两个层次：

第一层：

\[
P(e_k|e_{<k},c)
\]

第二层：

\[
P(x_k|e_k,e_{<k},c)
\]

其中：

- \(e_k\)：当前结构事件类型。
- \(x_k\)：该事件对应的 Token Payload。

最终：

\[
P(S|c)
=
\prod_k
P(e_k|e_{<k},c)
P(x_k|e_k,e_{<k},c)
\]

这里的事件预测和 Payload 生成必须遵循原始 SLICES 序列化顺序。

不能为了方便改变合法 Token 顺序。

## C4. 候选架构三：Event Planning + Frozen MatterGPT

为了降低实现成本，优先评估一个混合方案：

```text
           Event Prefix
                |
                v
       Lightweight Event Planner
                |
                v
         Next Event Prediction
                |
                v
       Frozen MatterGPT Decoder
                |
                v
         Event Payload Tokens
                |
                v
          Event Completion
                |
                v
          Next Event
```

这个方案允许复用原始 MatterGPT。

但必须检查：

- 原模型能否接受事件级条件。
- 是否需要新增特殊 Token。
- 是否需要修改 Embedding。
- 是否可以使用现有隐藏状态。
- 是否需要解冻 Transformer。
- 是否存在未来信息泄漏。

不能假定 MatterGPT 的已有权重能够直接迁移到 Event-level Transformer。

必须给出实际兼容性分析。

## C5. 与 P35 的区别

P35 使用 Pointer Network 替换原始 LM Head，结果明显退化。

P43-A 不是重复 Pointer Network。

必须证明：

- P35 改变的是输出层的预测参数化。
- P43-A 改变的是自回归生成的基本建模单位。
- P43-A 不依赖随机初始化的低维 Pointer Key。
- P43-A 保留原始 Token Payload 的生成能力。

如果实际实现仍然只是增加一个普通分类头，不能称为层次化生成。

## C6. 与 P41 的区别

P41 研究节点数、边密度等粗粒度计划，最终 STOP。

P43-A 不使用节点数和边密度作为主要规划目标。

P43-A 研究：

- 结构事件序列。
- 事件之间的条件依赖。
- Event-to-Token 生成。
- 事件级自回归预测。

两者研究问题不同。

但必须检查二者是否存在其他机制重叠。

## C7. 主要实验指标

CPU 首检：

- Event Type Accuracy。
- Event Type NLL。
- Event Payload Exact Match。
- Event Sequence Accuracy。
- Token Round-trip Accuracy。
- Event Length。
- Event Transition Prediction。
- Long Event Sequence Error。

完整生成阶段再评价：

- SLICES Parse Success。
- CIF Reconstruction Success。
- Reasonable Structure Rate。
- Unique Valid Structures。
- Geometric Diversity。
- EOS Error Rate。
- 每分钟合理唯一结构。

不能只因为 Event Type Prediction Accuracy 提高就认定完整结构生成改善。

输出：

`reports/P43_hierarchical_generation_design.md`

---

# 五、P43-D：方向 B——Grammar-aware Self-supervised Denoising

这是第二优先级。

## D1. 研究动机

P27 已经尝试普通自监督预训练。

结果表明：

- 无标签序列可以改善序列建模。
- 但计入预训练成本后，没有获得可靠的生成收益。
- 等算力直接训练表现更好。

因此，本阶段不重复普通 Next Token Prediction 预训练。

我们要研究：

**利用 SLICES 的结构语法构造结构事件级去噪任务，让 Transformer 学习节点、边、端点和周期关系之间的依赖。**

## D2. 原始序列去噪

给定原始序列：

\[
S=(s_1,\ldots,s_T)
\]

经过结构事件解析：

\[
E=(e_1,\ldots,e_K)
\]

对事件进行破坏：

\[
\tilde E=\operatorname{Corrupt}(E)
\]

模型恢复：

\[
\hat E=\operatorname{Denoise}(\tilde E)
\]

目标：

\[
L_{\mathrm{denoise}}
=
-\log P_\theta(E|\tilde E,c)
\]

必须根据实际 MatterGPT 架构设计兼容的训练目标。

不能假设原模型是 Encoder-Decoder。

如果当前模型是 Decoder-only，需要明确：

- Corrupted Prefix 如何构造。
- Missing Event 如何表示。
- 是否需要新的特殊 Token。
- 如何保证输入与 Target Mask 正确。
- 是否需要额外的 Encoder。
- 是否能够复用原始 LM Head。

## D3. 破坏策略

比较以下方法。

### D0：普通随机 Token Mask

随机遮蔽 Token。

作为简单对照。

### D1：Span Corruption

随机遮蔽连续 Token Span。

借鉴 T5、BART 的去噪思想。

### D2：Complete Event Masking

遮蔽完整结构事件。

例如完整节点声明或完整边事件。

不允许只遮蔽一个端点而留下无法解析的半条边，除非将其作为单独的困难任务。

### D3：Event Span Corruption

连续遮蔽多个完整结构事件。

模型需要根据剩余事件恢复缺失片段。

### D4：Structure-aware Event Corruption

根据事件依赖关系，遮蔽与某个节点或边有关联的多个事件。

必须仅根据原始训练结构构造破坏位置。

不能使用未来测试信息。

### D4 的重点

研究结构事件之间的依赖关系是否能够为自监督学习提供比普通 Span Corruption 更有价值的训练信号。

不能直接假设它一定优于随机 Span。

## D4. 去噪任务类型

至少比较：

1. Masked Event Recovery。
2. Event Span Reconstruction。
3. Event Order Recovery。
4. Event-to-Token Reconstruction。

不要求全部进入正式训练。

先通过 CPU 统计确定最有价值的两个任务。

## D5. 与 P27 的区别

P27：

普通自回归 Next Token Prediction。

P43-D：

结构事件级破坏与恢复。

必须使用以下对照：

- 普通 MLE。
- 普通 Token Span Denoising。
- Event-level Denoising。
- Structure-aware Event Denoising。

不能仅比较去噪 Loss 大小。

必须最终验证对 C0/C2 自由生成的影响。

## D6. 重要理论风险

去噪目标不一定提高自回归生成。

可能出现：

- 训练目标和推理目标不一致。
- 模型学会恢复上下文，却不会自主规划结构。
- 事件级遮蔽破坏结构依赖。
- 训练数据中相邻结构事件存在捷径。
- 去噪目标改善，但完整生成没有收益。

必须设置停止条件。

输出：

`reports/P43_grammar_denoising_design.md`

---

# 六、P43-E：两条方向的开源论文和代码调查

必须实际联网检索和核查论文、GitHub、训练脚本和预训练权重。

不能只凭论文标题推荐算法。

## E1. 层次化序列生成

重点调查：

- Hierarchical Autoregressive Models。
- Hierarchical Transformers。
- Event-based Language Modeling。
- Structured Sequence Generation。
- Program Generation。
- Grammar-aware Generation。
- Graph-to-Sequence。
- Molecular Sequence Generation。
- Hierarchical Molecular Generation。

重点寻找：

2023—2026 年的开源研究，同时保留经典基础方法。

## E2. 自监督去噪

重点调查：

### BART

论文：

Denoising Sequence-to-Sequence Pre-training for Natural Language Generation, Translation, and Comprehension.

ACL 2020。

https://aclanthology.org/2020.acl-main.703/

代码：

https://github.com/facebookresearch/fairseq

### T5

论文：

Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer.

JMLR 2020。

https://arxiv.org/abs/1910.10683

代码：

https://github.com/google-research/text-to-text-transfer-transformer

### MASS

论文：

MASS: Masked Sequence to Sequence Pre-training for Language Generation.

ICML 2020。

https://arxiv.org/abs/1905.02450

代码：

https://github.com/microsoft/MASS

以上作为基础参考。

必须检查它们的真实网络架构、去噪方式和与 MatterGPT 的兼容性。

## E3. 分子和结构化序列生成

重点调查：

- SMILES 自监督预训练。
- Molecular Transformer。
- Graph-to-Sequence。
- Hierarchical Molecular Generation。
- Molecular Denoising。
- Structured Event Prediction。

重点寻找真实 GitHub：

- 是否有完整训练代码。
- 是否提供数据处理脚本。
- 是否提供预训练权重。
- 是否支持自定义 Tokenizer。
- 是否能处理结构化事件。
- 是否能够迁移到 SLICES。

## E4. 必须区分的概念

不能把以下方法混为一谈：

- Masked Language Modeling。
- Span Corruption。
- Denoising Autoencoder。
- Autoregressive Generation。
- Hierarchical Autoregressive Generation。
- Event-level Modeling。
- Graph Generation。

每个方法必须明确其输入、输出和训练目标。

## E5. 文献调研规模

至少调查：

- 15 篇真实论文。
- 10 个真实 GitHub 项目。
- 5 个重点推荐方案。

每项记录：

1. 论文名称。
2. 作者。
3. 年份。
4. 会议或期刊。
5. 论文链接。
6. GitHub。
7. 是否有训练代码。
8. 是否有预训练权重。
9. 原始任务。
10. 原始架构。
11. 迁移到 SLICES 的具体方式。
12. 是否能复用 MatterGPT 权重。
13. 预计 GPU 成本。
14. 兼容性问题。

如果仓库无法访问或训练代码未经确认，明确标记未核实。

不能编造仓库、模型权重或实验收益。

输出：

`reports/P43_literature_and_open_source_audit.md`

---

# 七、P43-F：评估 MatterGPT 权重兼容性

这是必须完成的工程工作。

不能默认事件级模型可以直接加载 MatterGPT 权重。

建立兼容性矩阵：

| 模块 | 原始 MatterGPT | Event-level Model | Denoising Model |
|---|---|---|---|
| Token Embedding | 原始权重 | 评估兼容 | 评估兼容 |
| Position Embedding | 原始权重 | 评估兼容 | 评估兼容 |
| Transformer Backbone | 原始权重 | 可能部分复用 | 可能复用 |
| LM Head | 原始权重 | 可能需要修改 | 尽量复用 |
| Event Embedding | 无 | 新增 | 可选 |
| Event Decoder | 无 | 新增 | 可选 |
| Denoising Head | 无 | 可选 | 新增 |

### F1. Event-level 模型

重点检查：

- Event Vocabulary 大小。
- Event Embedding 维度。
- Event Sequence Length。
- Token Payload 长度。
- Transformer 位置编码。
- 事件与 Token 的对齐。
- 预训练权重迁移。

如果事件序列与原始 Token 序列的词表完全不同，不允许直接复制原始 LM Head 权重。

### F2. Denoising 模型

重点检查：

- MatterGPT 是否支持双向 Attention。
- 是否支持 Prefix-LM。
- 是否支持 Encoder-Decoder。
- 是否需要额外特殊 Token。
- 是否可以在现有 Causal LM 上实现自回归去噪。
- 是否需要从头训练。
- 是否需要修改 Attention Mask。

优先选择能够最大程度复用现有 Backbone 的方案。

### F3. 训练成本

分别估计：

- 从头训练。
- 冻结 Backbone + 新增模块。
- 部分解冻。
- 完整微调。

不能给出虚构的实测速度。

必须根据模型参数量、序列长度和现有训练日志估算。

输出：

`reports/P43_checkpoint_compatibility.md`

---

# 八、P43-G：CPU 机制验证

本阶段最重要的执行部分。

不启动 GPU 训练。

只使用：

- Python。
- 现有 SLICES Parser。
- CPU。
- 传统机器学习工具。
- 必要的冻结模型 CPU 前向（仅当资源允许）。

## G1. Event Representation CPU Test

完成：

- 2,141 条训练与验证序列 Round-trip。
- 事件数量统计。
- Event Vocabulary。
- Event Transition。
- Event Span。
- Event Length。

必须检查事件级表示是否真正减少了建模复杂度。

## G2. Event Prediction Probe

使用传统模型或轻量 CPU 模型，比较：

- Token-level 预测基线。
- Event Type Prediction。
- Event Payload Prediction。
- Event Transition Prediction。

如果使用冻结 MatterGPT Hidden State：

必须使用严格因果前缀。

不能使用完整未来结构。

如果 CPU 资源不足以执行 Backbone Replay，先完成 Parser 和传统模型探针，不要转为 GPU。

重点评价：

- Event Type Accuracy。
- Event Type NLL。
- Event Exact Match。
- Event Payload Exact Match。
- 按事件类型分组的错误率。

## G3. Denoising Corruption CPU Test

对现有无标签语料构造：

- Random Token Mask。
- Random Span Corruption。
- Complete Event Masking。
- Event Span Corruption。
- Structure-aware Event Corruption。

检查：

1. 被破坏位置是否完整。
2. 原始序列能否准确恢复。
3. 是否产生非法事件。
4. 是否存在不唯一恢复。
5. 是否破坏结构事件依赖。
6. 各种破坏策略的样本覆盖率。

重点统计：

- 可恢复率。
- 事件完整性。
- 破坏比例。
- 不同事件类型的覆盖。
- 生成目标 Token 数。
- 输入和 Target 长度。

不能只报告随机 Mask 的恢复率。

## G4. 训练目标可行性

用 CPU 小模型或传统预测器进行轻量探针。

比较：

- 普通 Token Prediction。
- Event Prediction。
- Random Span Denoising。
- Event Denoising。

不允许将 CPU Probe 结果冒充完整 Transformer 训练结果。

## G5. 负样本和困难样本

特别检查：

- 节点编号缺失。
- 边端点缺失。
- 周期标签缺失。
- 连续事件遮蔽。
- EOS 附近遮蔽。
- 不完整边记录。

不能人为制造违反语法的样本后，又把模型恢复它们当作正常去噪能力。

输出：

`reports/P43_cpu_mechanism_validation.md`

---

# 九、P43-H：建立公平的基线和消融矩阵

必须使用相同的训练数据分组和验证协议。

## H1. 层次化生成方向

| 编号 | 方法 | 作用 |
|---|---|---|
| A0 | 原始 MatterGPT Token-level | 强基线 |
| A1 | Event Type + Payload 预测 | 验证事件建模 |
| A2 | Hierarchical Event Transformer | 完整候选 |
| A3 | Event Planner + Original Decoder | 检查权重复用 |
| A4 | Parameter-matched Token Transformer | 排除参数量因素 |

如果 A2 不能优于 A0 和 A4，就不进入 GPU。

## H2. 自监督去噪方向

| 编号 | 方法 | 作用 |
|---|---|---|
| D0 | 原始 MLE | 基线 |
| D1 | Random Token Mask | 简单去噪 |
| D2 | Random Span Corruption | 通用 NLP 去噪 |
| D3 | Complete Event Masking | 结构事件去噪 |
| D4 | Event Span Corruption | 连续事件恢复 |
| D5 | Structure-aware Event Corruption | 结构依赖去噪 |

必须与 P27 普通自监督预训练进行公平比较。

特别设置：

**相同数据、相同有效 Token 曝光、相同训练预算的普通 MLE 对照。**

如果结构去噪只降低预训练 Loss，却不能改善最终自回归生成，不得判定成功。

## H3. 独立性检查

必须回答：

- A2 和 D3 是否解决不同问题？
- D3 是否只是 A2 的训练数据生成方式？
- 是否能够独立使用 D3 改善原始 MatterGPT？
- 是否能够在不使用 D3 的情况下独立验证 A2？
- 两者是否存在严重机制重叠？

不能为了凑两个创新点强行将两者组合。

输出：

`reports/P43_ablation_and_independence_design.md`

---

# 十、P43-I：生成评价与最终收益标准

本阶段不进行正式生成训练，但必须为未来 Pilot 冻结评价协议。

今后生成评价统一采用：

### Pilot

- 单 Seed。
- 每臂、每种解码至少 128 条请求。

### 正式实验

- 至少三个独立训练 Seed。
- 每臂、每种解码目标 500 条请求。
- 资源不足最低 300 条。
- 关键结论不稳定时根据预注册功效分析决定是否扩大。

### 主要生成指标

1. Syntax Validity。
2. SLICES Parse Success。
3. CIF Reconstruction Success。
4. Reasonable Structure Rate。
5. Unique Valid Structures。
6. Training-set-excluded Valid Structures。
7. Geometric Diversity。
8. EOS Error Rate。
9. Event Prediction Error。
10. 每分钟合理且唯一结构产出。

### 必须同时比较

- C0。
- C2。

C0 用于检查模型是否真正学会结构生成。

C2 用于检查新方法是否能够进一步改善现有强约束基线。

### 多样性护栏

至少报告：

- 平均几何指纹距离。
- 平均最近邻距离。
- 结构簇数量。
- 训练集外结构数量。

不能把 Token Diversity 当作几何多样性。

### 统计要求

- 95% CI。
- Crystal Group Bootstrap。
- 多 Seed 分别报告。
- 配对 Sampling Seed。
- 固定生成预算。
- 固定 Token 预算。
- 端到端吞吐。

不能将同一 Checkpoint 的数百条请求视为数百个独立训练 Seed。

---

# 十一、P43-J：候选算法量化排序

至少提出 20 个不同候选。

重点覆盖：

### 方向 A：层次化生成

1. Event-level Autoregressive Transformer。
2. Hierarchical Event + Token Decoder。
3. Event Planner + Frozen MatterGPT。
4. Coarse-to-fine Event Generation。
5. Grammar-aware Event Transformer。
6. Event-conditioned Autoregressive Generation。
7. Hierarchical Token Prediction。
8. Event Sequence Modeling。

### 方向 B：结构化自监督学习

9. Complete Event Masking。
10. Event Span Corruption。
11. Structure-aware Denoising。
12. Graph-dependent Event Recovery。
13. Event Order Recovery。
14. Masked Edge Event Modeling。
15. Multi-task Event Denoising。
16. Event-to-Token Reconstruction。

### 方向 C：其他计算机方法

17. Prefix-conditioned Event Prediction。
18. Grammar-aware Curriculum Learning。
19. Structured Sequence Contrastive Learning。
20. Event-level Knowledge Transfer。

可以增加其他更成熟的计算机算法，但必须先检查 P14—P42 的失败记录，避免重复。

### 评分权重

| 评价维度 | 权重 |
|---|---:|
| 计算机算法属性 | 25% |
| 开源代码与复现便利性 | 20% |
| 算力和实现难度 | 20% |
| 创新性与可解释性 | 15% |
| 实验可量化程度 | 15% |
| 毕业答辩适配性 | 5% |

总分 100。

不能所有方案都给高分。

重点展开前五名。

每个方案必须说明：

- 原始论文。
- GitHub。
- 代码是否可访问。
- 是否有训练脚本。
- 是否有预训练权重。
- 原始架构。
- 具体改动。
- MatterGPT 权重兼容性。
- GPU 需求。
- 最小可行实现。
- 消融实验。
- 失败风险。
- 停止条件。

输出：

`reports/P43_candidate_ranking.md`

---

# 十二、P43-K：进入下一阶段的严格门禁

最终只能选择最多两个方向进入下一阶段。

## GO-A：Hierarchical Event Generation

必须满足：

1. SLICES 事件表示无损。
2. Event Sequence 具有合理的统计压缩或建模优势。
3. Event Type Prediction 有稳定增量。
4. Event Payload Prediction 不明显退化。
5. 可以复用或合理迁移 MatterGPT 权重。
6. 与 P35 Pointer Head 机制不同。
7. 与 P41 粗结构计划机制不同。
8. 有清楚的完整生成评价方案。

## GO-B：Grammar-aware Denoising

必须满足：

1. 结构事件遮蔽可以稳定构造。
2. 破坏任务具有明确恢复目标。
3. Event Denoising 优于普通 Token Mask 或 Span Corruption 的 CPU 探针。
4. 能够与 P27 普通 MLE 自监督预训练形成明确区别。
5. 有可复用的训练架构。
6. 不需要大量新增材料属性标签。
7. 能够设计公平的等 Token、等算力对照。

## CONDITIONAL GO

如果 CPU 机制通过，但完整模型收益尚未验证：

允许进入单 Seed GPU Pilot。

不得直接认定为核心算法创新。

## STOP

如果：

- Event Representation 无法无损构造。
- Event-level 建模没有优于 Token-level 的证据。
- Denoising 任务只是普通 Masking 的重复实现。
- 无法复用 MatterGPT 权重且从头训练成本过高。
- 两个方向机制高度重叠。
- 生成收益没有可量化的验证方式。

允许两个方向全部 STOP。

不能为了满足论文需要强行 GO。

---

# 十三、P43-L：资源和执行纪律

首先检查：

```bash
nvidia-smi
lscpu
free -h
df -h
```

本阶段：

- 不使用 GPU 训练。
- 不启动 DFT。
- 不提交材料计算任务。
- 不大规模下载新材料数据库。
- 不修改历史 Checkpoint。
- 不修改 C0/C2。
- 不修改原始 Tokenizer。
- 不覆盖历史数据。

优先使用 CPU 完成：

1. Parser 审计。
2. Event Representation。
3. Round-trip。
4. Event Statistics。
5. Corruption Construction。
6. CPU Probe。
7. 文献与代码核查。

如果冻结 MatterGPT 前向需要 GPU，先完成 CPU 工作并单独报告，不要擅自启动 GPU 任务。

---

# 十四、P43-M：交付物

建立：

`experiments/P43_structured_sequence_research/`

建议目录：

```text
P43_structured_sequence_research/
├── README.md
├── scripts/
├── manifests/
│   ├── event_manifest.csv
│   ├── event_vocabulary.json
│   ├── corruption_manifest.csv
│   └── source_manifest.csv
├── processed/
│   ├── event_sequences/
│   ├── corrupted_sequences/
│   └── roundtrip_results/
├── reports/
└── SHA256SUMS
```

必须生成：

1. `reports/P43_event_representation_audit.md`
2. `reports/P43_event_statistics.md`
3. `reports/P43_hierarchical_generation_design.md`
4. `reports/P43_grammar_denoising_design.md`
5. `reports/P43_literature_and_open_source_audit.md`
6. `reports/P43_checkpoint_compatibility.md`
7. `reports/P43_cpu_mechanism_validation.md`
8. `reports/P43_ablation_and_independence_design.md`
9. `reports/P43_candidate_ranking.md`
10. `reports/P43_resource_estimation.md`
11. `reports/P43_P44_execution_plan.md`
12. `reports/P43_decision.md`
13. `reports/P43_experiment_summary.csv`

保存：

- 原始 SLICES Token ID。
- Event Manifest。
- Event Vocabulary。
- Event-to-Token Mapping。
- Round-trip 结果。
- Corruption Manifest。
- CPU Probe 结果。
- 论文与仓库核查结果。
- 数据划分。
- 统计脚本。
- SHA256 清单。

---

# 十五、最终必须回答的问题

### 关于结构化序列表示

1. SLICES 是否能够稳定表示为完整结构事件？
2. 事件级序列是否具有更好的建模单位？
3. 事件序列与 Token 序列的长度差异是多少？
4. Event Type 是否具有可预测性？
5. Event Payload 是否可以无损生成？
6. 是否可以保留原始 MatterGPT 权重？

### 关于层次化生成

7. Event-level Transformer 是否比 Token-level Transformer 更适合 SLICES？
8. Event Planner 是否具有独立价值？
9. Event-to-Token Decoder 是否可以复用原始 LM Head？
10. 是否会产生事件预测误差累积？
11. 是否有可能提高长序列生成质量？

### 关于自监督去噪

12. 完整事件遮蔽是否优于随机 Token Mask？
13. Event Span Corruption 是否具有独立收益？
14. Structure-aware Corruption 是否真的利用了结构依赖？
15. 是否优于 P27 普通 Next Token Pretraining？
16. 是否能够改善后续自回归生成？

### 关于论文创新

17. 哪两个方案最具有计算机算法属性？
18. 哪两个方案最容易复用现有开源代码？
19. 哪个方案最适合当前 24,668 条无标签数据？
20. 哪个方案可以在单机 GPU 上完成？
21. 哪个方案最有可能产生可量化生成收益？
22. 两个方向是否具有相对独立性？
23. 是否有资格进入 P44 单 Seed Pilot？

---

# 十六、最终决策要求

最终只能从以下结果中选择：

- **GO-A：Hierarchical Event Generation**
- **GO-B：Grammar-aware Denoising**
- **GO-BOTH：两个方向均通过 CPU 机制验证**
- **CONDITIONAL GO：需要有限补充验证**
- **STOP：当前两个方向都缺少可行证据**

必须给出：

1. 最推荐的主方向。
2. 最推荐的第二方向。
3. 对应的真实论文和 GitHub。
4. 具体网络架构。
5. 最小可行实现。
6. 是否需要从头训练。
7. 预计 GPU 成本。
8. 预计训练周期。
9. 正式实验设计。
10. 失败后的备选路线。

不能因为毕业论文需要两个创新点，就强行选择两个方案。

---

# 十七、执行纪律

1. P14—P42 历史数据和 Checkpoint 全部只读。
2. P43-D 原数据扩展计划暂停，不执行数据库大规模采集。
3. 不提交 DFT 任务。
4. 不使用未经认证的旧 Alex 数据。
5. 不修改 C2。
6. 不修改 C0。
7. 不修改原始 Tokenizer。
8. 不把 Event-level 建模与 Pointer Network 混为一谈。
9. 不把 Event Denoising 与普通 Masked Language Modeling 混为一谈。
10. 不把训练 Loss 降低等同于生成质量改善。
11. 不将 CPU Probe 结果冒充完整模型训练结果。
12. 不假定 MatterGPT 权重能够直接迁移到不同 Tokenizer。
13. 不只根据论文标题推荐开源项目。
14. 所有 GitHub 必须实际核查。
15. 不编造模型权重、训练脚本和实验收益。
16. 不提前启动 GPU 正式训练。
17. 不通过降低数据划分标准制造收益。
18. 不把同一晶体的多个序列化形式当作独立结构。
19. 两个候选方向必须独立评价。
20. 所有 STOP 结果完整保留。

**本阶段最高优先级：研究如何让 Transformer 从普通 Token 预测转向真正理解和生成 SLICES 结构事件，同时研究结构事件级自监督去噪能否改善自回归生成。**

最终必须从真实语法、真实源码、真实开源项目和 CPU 验证结果出发，决定 P44 应该训练什么，而不是先决定算法名称再寻找应用场景。

现在开始执行 P43。