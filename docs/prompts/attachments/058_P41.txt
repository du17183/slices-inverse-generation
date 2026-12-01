# P41：Coarse-to-Fine Hierarchical SLICES Generation
# 基于粗结构计划引导的层次化材料逆向生成

## 一、研究目标

项目目录：

`@PROJECT_ROOT@`

毕业论文：

《基于深度学习的材料逆向生成》

本阶段研究计算机领域的：

- Hierarchical Autoregressive Generation
- Coarse-to-fine Sequence Modeling
- Conditional Generation
- Latent Structural Planning
- Multi-stage Transformer
- Structured Sequence Generation

### 1. 研究背景

P40 已完成 MatterGPT 条件生成能力诊断和层次化生成调研。

目前已确认：

1. MatterGPT 确实使用形成能条件。
2. 形成能经过线性投影，进入属性特征流。
3. 固定相同 Prefix 时，不同形成能目标会改变序列预测分布。
4. 条件信息没有明显的深层衰减。
5. 条件变化会影响重构结构，但组成之外的属性控制收益尚未得到充分验证。
6. 在 238 个验证结构上，加入形成能后，节点数分桶预测 NLL 降低 0.1302 nat。
7. 加入形成能后，边密度分桶预测 NLL 降低 0.2172 nat。

这说明：

**目标属性可能包含有助于预测全局结构规模和拓扑复杂度的信息。**

但当前 MatterGPT 直接通过自回归 Transformer 生成完整 SLICES，没有显式的全局结构规划阶段。

因此本阶段研究：

能否先生成一个粗粒度结构计划，再根据计划生成具体 SLICES，从而改善长序列生成和结构闭合能力？

### 2. 核心架构假设

传统 MatterGPT：

```text
Target Property
      |
      v
Condition Encoder
      |
      v
Autoregressive Transformer
      |
      v
Complete SLICES
      |
      v
C2 Constraint
      |
      v
3D Reconstruction
```

候选层次化架构：

```text
Target Property
      |
      v
Coarse Structural Planner
      |
      v
Structural Plan
      |
      v
Local SLICES Decoder
      |
      v
Complete SLICES
      |
      v
C2 Constraint
      |
      v
3D Reconstruction
```

第一阶段的粗计划只考虑两个变量：

\[
z_{\mathrm{coarse}}=(N_{\mathrm{nodes}},D_{\mathrm{edge}})
\]

其中：

- \(N_{\mathrm{nodes}}\)：节点数量。
- \(D_{\mathrm{edge}}\)：边密度。

具体定义必须沿用 P40 的真实数据处理方式。

不能自行改变节点和边的统计口径。

### 3. 本阶段的目标

验证三个问题：

1. 目标条件能否预测粗结构计划？
2. 粗结构计划是否包含超出组成、晶系和序列长度的信息？
3. 使用预测计划指导 MatterGPT 生成，能否在相同计算预算下改善合理唯一结构产出？

本阶段先做 CPU 预测验证和冻结模型生成 Pilot。

不进行完整 Transformer 训练。

新目录：

`experiments/P41_coarse_to_fine_generation/`

P14—P40 历史文件、Checkpoint 和报告全部只读。

---

# 二、P41-A：P40 历史结果与数据审计

首先读取：

`experiments/P40_condition_hierarchical_generation/`

重点文件：

- `reports/P40_condition_path_audit.md`
- `reports/P40_counterfactual_condition_analysis.md`
- `reports/P40_condition_data_audit.md`
- `reports/P40_architecture_proposals.md`
- `reports/P40_hierarchical_generation_survey.md`
- `reports/P40_P41_execution_plan.md`
- `reports/P40_decision.md`

同时读取：

- P26 数据划分。
- P30 C2 生成结果。
- P30 几何多样性分析。
- P28 首 EOS 读取修复。
- P16 约束解码独立验证。

### A1. 数据来源

必须使用 P26 和 P40 已冻结的数据划分。

训练数据只能来自训练 Crystal Group。

验证集和测试集保持隔离。

所有相同晶体的等价 SLICES 表示归入同一个 Crystal Group。

不能让同一晶体的不同表示跨训练集和验证集。

### A2. 粗结构标签复核

逐项复核：

- Node Count。
- Unique Edge Count。
- Periodic Edge Count。
- Edge Density。
- Crystal Group ID。
- SLICES Sequence Length。
- Composition。
- Crystal System。

重点核查边密度定义。

必须明确：

- 是否统计无向边。
- 是否区分不同周期平移。
- 是否存在同一节点之间的多条周期边。
- 是否进行了重复边去重。
- 是否按照节点数归一化。
- 是否存在自环。
- 是否与 P40 使用相同定义。

不能直接将原始 Token 数量当作边数量。

不能将普通图的边数统计直接套用到周期图。

### A3. 标签 Round-trip

从原始结构和 SLICES 分别计算节点数、边数及边密度。

核对两种来源是否一致。

如果不一致，逐项定位：

- SLICES 解析。
- 周期平移。
- 无向边去重。
- CIF 结构处理。
- 节点映射。

输出：

`reports/P41_coarse_label_audit.md`

---

# 三、P41-B：建立粗结构计划预测器

这是第一项正式 CPU 实验。

## B1. 预测目标

第一版使用：

\[
z=(N_{\mathrm{bin}},D_{\mathrm{bin}})
\]

其中：

- \(N_{\mathrm{bin}}\)：节点数量区间。
- \(D_{\mathrm{bin}}\)：边密度区间。

优先复用 P40 的分桶定义。

如果需要调整，必须说明原因，并且只允许根据训练集重新拟合分桶边界。

不能根据验证或测试集选择分桶。

### B2. 连续预测作为辅助实验

除分类分桶外，同时尝试直接预测：

\[
\hat z=(\hat N,\hat D)
\]

比较：

- Classification。
- Regression。
- Joint Prediction。

分类是主实验，回归是辅助分析。

不能因为分类准确率较高就忽略回归误差。

### B3. Planner 模型

优先使用小型模型：

**方案 P0：统计基线**

- Mean Predictor。
- Majority Class。
- 条件分布频率。

**方案 P1：线性模型**

- Logistic Regression。
- Linear Regression。

**方案 P2：小型 MLP**

```text
Condition Vector
       |
       v
Linear Projection
       |
       v
MLP
       |
       +----------+
       |          |
       v          v
 Node Count   Edge Density
 Classifier   Classifier
       |          |
       +-----+----+
             |
             v
      Structural Plan
```

不需要大型 Transformer。

不使用 VLM。

不引入 GNN。

不训练额外大型模型。

### B4. Planner 输入设计

必须区分部署输入和诊断输入。

**部署模型输入：**

- 目标形成能。
- 当前任务明确提供的其他生成条件。

不允许使用推理时不可获得的真实组成、真实节点数、真实边数和真实序列长度。

**诊断模型输入：**

可以额外加入：

- 元素组成。
- 晶系。
- 真实序列长度。
- 真实节点数量。

但这些仅用于混杂因素分析，不能作为部署模型。

### B5. 条件增量实验

建立以下对照：

| 编号 | 输入 | 目的 |
|---|---|---|
| P0 | 训练集先验 | 最简单基线 |
| P1 | 形成能条件 | 检查条件预测能力 |
| P2 | 元素组成 | 检查组成捷径 |
| P3 | 晶系 | 检查晶系信息 |
| P4 | 组成 + 晶系 | 强诊断基线 |
| P5 | 形成能 + 组成 + 晶系 | 检查形成能增量 |
| P6 | 组成 + 晶系 + 序列长度 | 检查规模信息 |
| P7 | 形成能 + 组成 + 晶系 + 长度 | 检查控制长度后的条件增量 |

P6、P7 仅为诊断对照，不能用于推理部署。

重点比较：

\[
P5-P4
\]

以及：

\[
P7-P6
\]

这两项可以判断形成能是否在控制组成、晶系和长度后，仍然提供额外的结构计划预测信息。

### B6. 评价指标

Node Count：

- Accuracy。
- Macro-F1。
- NLL。
- MAE。
- Confusion Matrix。

Edge Density：

- Accuracy。
- Macro-F1。
- NLL。
- MAE。

联合计划：

- Joint Accuracy。
- Joint NLL。
- Calibration。
- 预测区间覆盖率。

统计：

- Crystal Group Bootstrap。
- 95% CI。
- 不同形成能区间分组。
- 不同晶系分组。

输出：

`reports/P41_planner_prediction.md`

---

# 四、P41-C：验证粗结构计划是否具有真正的结构价值

仅仅预测节点数和边密度准确，并不代表它们能够改善 SLICES 生成。

必须进一步验证：

**粗计划是否能够解释或预测长序列生成中的结构闭合失败？**

## C1. 失败预测

使用 P30 的历史 C2 生成记录。

统计：

- 序列长度。
- 节点数量。
- 边数量。
- EOS 位置。
- 图覆盖状态。
- 结构重构结果。
- 是否合理。

建立失败预测模型：

### F0：只使用长度

\[
P(\mathrm{Success}|L)
\]

### F1：长度 + 节点数量

\[
P(\mathrm{Success}|L,N)
\]

### F2：长度 + 节点数量 + 边密度

\[
P(\mathrm{Success}|L,N,D)
\]

### F3：增加目标形成能

\[
P(\mathrm{Success}|L,N,D,c)
\]

评价：

- AUC。
- PR-AUC。
- NLL。
- Brier Score。
- Calibration。

重点判断粗计划是否提供超过序列长度和节点数量的独立信息。

不能只看训练集表现。

必须使用独立验证 Crystal Group。

## C2. 结构计划与闭合关系

重点分析：

1. 节点数量是否影响闭合成功率？
2. 边密度是否影响闭合成功率？
3. 两者是否存在交互？
4. 长序列是否只是节点数较多的结果？
5. 控制节点数后，边密度是否仍有独立解释力？
6. 预测计划是否能够提前识别高风险生成区域？

不能直接将统计相关性解释为因果关系。

输出：

`reports/P41_plan_closure_analysis.md`

---

# 五、P41-D：验证 Oracle Plan 的理论上限

这是正式生成实验前的关键门禁。

Oracle Plan 使用真实晶体提取的节点数量和边密度。

它只能作为理论上限，不能作为实际方法。

## D1. Oracle Plan

\[
z_{\mathrm{oracle}}
=
(N_{\mathrm{true}},D_{\mathrm{true}})
\]

在推理时使用真实结构计划指导生成。

这在实际逆向生成中不可用。

只用于回答：

如果计划完全正确，是否有可能改善局部 SLICES 生成？

## D2. Predicted Plan

\[
z_{\mathrm{pred}}
=
P_\psi(z|c)
\]

使用训练集训练的 Planner，根据目标条件预测计划。

这是实际可部署的候选方案。

## D3. No Plan

直接使用：

MatterGPT + C2。

作为原始强基线。

## D4. Permuted Plan

将不同样本的计划随机交换。

必须尽量在相同晶系、相近形成能条件下进行分层置换。

用于排除：

只要额外输入一个计划，就能带来收益的假象。

如果 Permuted Plan 与 Predicted Plan 表现相同，说明计划内容可能没有提供有效信息。

### D5. 计划信息价值判断

必须同时满足：

- Oracle Plan 相对 No Plan 有可解释的改善。
- Predicted Plan 能够复现其中一部分收益。
- Permuted Plan 没有获得同样收益。

如果 Oracle Plan 无效，直接停止当前计划引导方案。

如果 Oracle Plan 有效但 Predicted Plan 无效，说明瓶颈在 Planner，而不是局部解码器。

输出：

`reports/P41_oracle_predicted_plan_comparison.md`

---

# 六、P41-E：检查粗计划如何接入 MatterGPT

这是本阶段最重要的工程审计。

不能假设冻结 MatterGPT 可以直接接收额外计划向量。

必须先检查真实模型结构。

## E1. 检查条件接口

确认：

- MatterGPT 是否支持多个条件向量。
- 属性流是否支持扩展。
- Condition Encoder 的维度。
- Transformer 输入位置。
- KV Cache。
- Prefix Embedding。
- 是否存在额外的可用控制 Token。
- 是否能够无损添加计划信息。

如果现有模型没有计划输入接口，不允许直接修改权重或伪造接口。

## E2. 三种候选接入方式

### M0：Plan-aware C2 Decoding

保留原始 MatterGPT。

在当前 Prefix Graph State 中读取：

- 当前节点数量。
- 当前边数量。
- 当前边密度。
- 预测目标计划。

只对 C2 已允许的 Token 调整 Logit Score。

定义：

\[
\tilde z_t(v)
=
z_t(v)
-
\lambda\Delta\Phi(v;z_{\mathrm{plan}})
\]

其中：

- \(z_t(v)\)：原始模型 Logit。
- \(\Delta\Phi\)：候选结构事件导致的计划偏差变化。
- \(\lambda\)：固定的计划引导权重。

必须根据真实结构事件定义 \(\Delta\Phi\)。

只允许对完整解析的结构事件更新计划状态。

对于跨多个 Token 的结构字段，必须等事件完整提交后再更新。

重要：

- C2 Legal Mask 保持不变。
- 不删除任何原本合法的 Token。
- 不放宽任何原始约束。
- 不改变原始 EOS 合法性。
- 不允许使用未来结构信息。

该方案只是计划引导解码的工程 Pilot，不应直接称为完整的 Hierarchical Transformer。

### M1：Plan-conditioned Prefix

检查能否将粗计划编码为模型可以识别的条件 Prefix。

必须检查 Tokenizer 和条件接口。

如果需要新增 Token 或修改输入层，必须明确标记为需要训练的架构改造。

本阶段不进行完整训练。

### M2：Plan-conditioned Hidden State

检查能否通过一个轻量计划编码器生成计划表示：

\[
h_{\mathrm{plan}}=E_\psi(z_{\mathrm{plan}})
\]

再将其作为额外条件输入局部 Decoder。

这是未来真正的两阶段网络架构候选。

本阶段只进行接口可行性审计。

不直接训练 AdaLN。

## E3. 接入方案选择

优先顺序：

1. 先检查是否存在现成可复用的条件接口。
2. 如果没有，先实现 M0 作为计划信息价值的诊断。
3. 如果 M0 通过，再设计 M2 进行真正的层次化网络改造。
4. 不要为了冻结模型实验而伪造一个模型并不支持的计划输入接口。

输出：

`reports/P41_plan_decoder_interface.md`

---

# 七、P41-F：冻结 MatterGPT 的计划引导生成 Pilot

只有前面 CPU 门禁通过，才进入这一阶段。

本阶段使用冻结 MatterGPT。

不更新任何模型参数。

## F1. 实验臂

| 编号 | 方法 | 作用 |
|---|---|---|
| G0 | Original C2 | 强基线 |
| G1 | Oracle Plan + C2 | 理论上限 |
| G2 | Predicted Plan + C2 | 实际候选 |
| G3 | Permuted Plan + C2 | 负对照 |
| G4 | Plan-aware C2 Decoding | 计划引导解码 |

G1、G2、G3 如果使用相同的接入方式，必须保证唯一差别是计划来源。

G4 仅在 M0 接口审计通过后执行。

### F2. Pilot 规模

先使用：

- 训练 Seed 42 对应的冻结 Checkpoint。
- 128 个目标条件请求/实验臂。
- 相同 Sampling Seed。
- 相同晶系条件。
- 相同形成能条件分布。

每个实验臂请求数相同。

所有请求保留。

失败结果必须计入分母。

本阶段只用于机制验证，不作为正式论文统计结论。

### F3. 生成预算

必须分别记录：

- Target Model Forward Calls。
- Generated Tokens。
- C2 Parser Calls。
- CPU Reconstruction Calls。
- CPU Worker 数量。
- 总 GPU 时间。
- 总 CPU 时间。
- 端到端 Wall-clock Time。

不能通过让计划引导方法生成更多候选获得更高唯一结构数量。

### F4. 评价指标

主要：

1. Syntax Validity。
2. Parse Success。
3. Reconstruction Success。
4. Reasonable Structure Rate。
5. Unique Valid Structures。
6. Training-set-excluded Valid Structures。
7. Geometric Diversity。
8. Long-sequence Closure Success。
9. 每分钟合理唯一结构数量。

辅助：

- Node Count Error。
- Edge Density Error。
- EOS Position。
- C2 Intervention Rate。
- 结构计划匹配率。

形成能代理 MAE 和 Target Hit Rate 作为辅助评价。

不能把代理模型预测当作 DFT。

---

# 八、P41-G：重点研究长序列闭合问题

P41 的主要目标不是让生成的节点数和边密度更加接近预测计划。

真正目标是改善完整结构生成。

因此重点研究：

### G1. 长序列分层

按照训练集定义的序列长度分位数分组。

分别统计：

- 短序列。
- 中等长度序列。
- 长序列。
- 最长 20% 序列。

分桶边界只使用训练集确定。

### G2. 闭合成功率

分别统计：

- 节点覆盖成功率。
- 边关系闭合成功率。
- 合法 EOS 率。
- 三维重构成功率。
- 合理结构率。

### G3. 计划误差

\[
E_N=|\hat N-N_{\mathrm{true}}|
\]

\[
E_D=|\hat D-D_{\mathrm{true}}|
\]

分析计划预测误差与最终结构生成失败之间的关系。

### G4. 关键判断

如果：

- Oracle Plan 能改善长序列闭合。
- Predicted Plan 不能改善。

说明 Planner 的预测精度仍然不足。

如果：

- Oracle Plan 和 Predicted Plan 都不能改善。

说明节点数和边密度可能不是足够有效的全局计划变量。

如果：

- Predicted Plan 能改善长序列闭合和合理唯一结构。

则进入下一阶段真正的层次化 Transformer 训练。

输出：

`reports/P41_long_sequence_analysis.md`

---

# 九、P41-H：与已有算法的机制区分

必须检索：

1. Hierarchical Autoregressive Generation。
2. Coarse-to-fine Sequence Generation。
3. Graph-to-Sequence Generation。
4. Latent Plan Transformer。
5. VQ-VAE + Transformer。
6. Conditional VAE。
7. Hierarchical Molecular Generation。
8. Two-stage Molecular Generation。
9. Structural Planning for Sequence Generation。
10. Crystal Structure Generative Models。

重点回答：

1. 是否已有分子生成方法先预测粗粒度分子图，再生成 SMILES？
2. 是否已有晶体生成方法先预测节点数、边数，再生成结构？
3. 是否已有 MatterGPT 或其他材料生成模型使用层次化结构计划？
4. 粗结构计划与普通属性条件有什么区别？
5. 粗计划是否只是辅助标签？
6. 真正的算法贡献是否来自全局计划对局部生成的条件控制？
7. 是否存在可复用的开源实现？
8. 是否可以复用 MatterGPT Backbone？

不能把普通的节点数预测器 + MatterGPT 直接宣称为原创架构。

如果只是增加一个规划模块，且没有实际生成收益，应定位为工程适配。

真正的算法创新必须通过：

- 计划预测。
- 计划条件化。
- 局部自回归生成。
- 生成质量改善。

形成完整的技术链路。

输出：

`reports/P41_novelty_audit.md`

---

# 十、P41-I：统计规范和实验预算

### 1. CPU 预测阶段

使用完整训练集和冻结验证集。

报告所有预测指标及 95% CI。

### 2. 冻结模型 Pilot

每臂至少 128 条请求。

同条件、同 Sampling Seed 配对。

### 3. 正式实验

只有 Pilot 通过后才启动：

- 至少三个独立训练 Seed。
- 每个实验臂、每种解码方式目标 500 条请求。
- 资源不足时最低 300 条。
- 关键结论不稳定时依据预注册功效分析扩大到 1,000 条。

### 4. 统计方法

- Crystal Group Bootstrap。
- 配对差值。
- 95% CI。
- 训练 Seed 分别报告。
- 不将同一 Checkpoint 的大量请求当作独立训练 Seed。

### 5. 结构质量护栏

相对原始 C2：

- 合理结构率下降不得超过预先冻结的 5 个百分点。
- 几何多样性至少保留基线的 90%。
- 训练集外结构数量不得明显下降。

### 6. 资源

首先检查：

```bash
nvidia-smi
lscpu
free -h
df -h
```

不得终止其他训练任务。

本阶段优先 CPU。

冻结模型生成只使用必要的 GPU 推理。

不训练完整 Transformer。

不训练 AdaLN。

不训练新的大型 Planner。

---

# 十一、P41-J：正式 GO / STOP 门槛

## GO

必须同时满足：

1. 粗计划标签定义可靠。
2. Planner 在验证集优于简单统计基线。
3. 形成能条件提供超出诊断控制变量的增量预测价值。
4. Oracle Plan 相对 No Plan 有可解释收益。
5. Predicted Plan 能够复现部分 Oracle Plan 收益。
6. Permuted Plan 不具有同样收益。
7. 合理唯一结构产出改善。
8. 长序列闭合成功率改善。
9. 几何多样性通过护栏。
10. 等 Token 和等墙钟比较仍有收益。

## CONDITIONAL GO

如果：

- Planner 预测能力通过。
- Oracle Plan 有收益。
- Predicted Plan 有正向趋势但区间较宽。

允许进行有限的 Planner 改进和单 Seed 生成复核。

不能直接进入三 Seed 训练。

## STOP

出现以下情况：

- 粗计划预测不优于简单基线。
- 控制组成后形成能条件没有增量价值。
- Oracle Plan 没有改善生成。
- Predicted Plan 没有改善生成。
- Permuted Plan 与 Predicted Plan 表现相同。
- 仅改善计划匹配率，不改善结构生成。
- 仅改善短序列，长序列没有收益。
- 合理率或几何多样性明显退化。
- 计算成本超过收益。

如果 STOP，保留诊断结果，不继续堆叠更多粗计划变量。

---

# 十二、P41-K：未来完整网络架构候选

只有 P41 通过后，才考虑正式实现以下架构：

## Coarse-to-Fine Hierarchical Transformer

\[
z_{\mathrm{plan}}=f_\psi(c)
\]

\[
P_\theta(S|c)
=
P_\theta(S|z_{\mathrm{plan}},c)
P_\psi(z_{\mathrm{plan}}|c)
\]

架构：

```text
                  Target Condition
                         |
                         v
              Coarse Structural Planner
                         |
                         v
                Structural Plan Tokens
                         |
                         v
              Plan Embedding / Encoder
                         |
                         v
               Local MatterGPT Decoder
                         |
                         v
                  C2 Constrained
                   SLICES Generation
                         |
                         v
                  CIF Reconstruction
```

第一阶段规划器负责：

- 节点规模。
- 边密度。
- 全局结构复杂度。

第二阶段解码器负责：

- 元素 Token。
- 节点声明。
- 边端点。
- 周期标签。
- 结构终止。

计划信息可以通过：

- Prefix Conditioning。
- Plan Embedding。
- Conditional Layer Modulation。

注入局部 Decoder。

但是 P41 不允许直接训练这一完整模型。

必须先确认 Predicted Plan 对生成有实际收益。

---

# 十三、P41-L：交付物

建立：

`experiments/P41_coarse_to_fine_generation/`

生成：

1. `reports/P41_coarse_label_audit.md`
2. `reports/P41_planner_prediction.md`
3. `reports/P41_condition_increment_analysis.md`
4. `reports/P41_plan_closure_analysis.md`
5. `reports/P41_oracle_predicted_plan_comparison.md`
6. `reports/P41_plan_decoder_interface.md`
7. `reports/P41_frozen_generation_pilot.md`
8. `reports/P41_long_sequence_analysis.md`
9. `reports/P41_diversity_analysis.md`
10. `reports/P41_throughput_analysis.md`
11. `reports/P41_novelty_audit.md`
12. `reports/P41_P42_architecture_proposal.md`
13. `reports/P41_decision.md`
14. `reports/P41_experiment_summary.csv`

保存：

- Planner Checkpoint。
- Planner Config。
- Structural Plan Labels。
- Crystal Group Manifest。
- Predicted Plan。
- Oracle Plan。
- Permuted Plan。
- MatterGPT Checkpoint SHA256。
- C2 配置。
- 逐样本生成 Token。
- Prefix Graph State。
- 结构重构结果。
- 几何指纹。
- 统计脚本。
- SHA256 清单。

---

# 十四、最终必须回答的问题

1. 节点数和边密度是否能够从目标条件预测？
2. 控制组成和晶系后，形成能是否还有独立增量？
3. 粗结构计划能否解释长序列闭合失败？
4. Oracle Plan 是否能够改善冻结 MatterGPT 生成？
5. Predicted Plan 是否能够复现 Oracle Plan 的收益？
6. Permuted Plan 是否能够排除虚假收益？
7. 计划引导是否增加合理唯一结构数量？
8. 是否改善长序列生成？
9. 是否损害几何多样性？
10. 是否增加端到端生成成本？
11. 是否优于原始 MatterGPT + C2？
12. 是否有必要训练 Hierarchical Transformer？
13. 是否应该进一步引入 AdaLN？
14. 是否有资格成为计算机专业硕士论文第二个核心算法？

---

# 十五、执行纪律

1. P14—P40 历史文件只读。
2. 不覆盖任何历史 Checkpoint。
3. 不修改 C0。
4. 不修改 C2。
5. 不使用测试集拟合 Planner。
6. 不使用真实节点数和边密度作为实际推理输入。
7. Oracle Plan 只能作为理论上限。
8. Predicted Plan 才是实际算法。
9. Permuted Plan 必须作为负对照。
10. 不将计划预测准确率等同于生成收益。
11. 不将形成能代理预测当作 DFT。
12. 不把简单的计划分类器包装成独立生成算法。
13. 不提前训练 AdaLN。
14. 不因为 Oracle Plan 有收益就自动放行 Predicted Plan。
15. 所有 C0 使用 P28 修复后的首 EOS 读取。
16. 统一 C2 结构评价。
17. 不只报告最佳 Checkpoint。
18. 不通过增加候选数量制造收益。
19. 所有正式比较使用等 Token、等候选、等墙钟预算。
20. 如果 Predicted Plan 无法在等预算下改善合理唯一结构产出，停止当前方案。

**本阶段最高优先级：证明预测得到的粗结构计划能够真正指导局部 SLICES 生成，而不是只证明真实节点数和边密度能够预测。**

现在开始执行 P41。