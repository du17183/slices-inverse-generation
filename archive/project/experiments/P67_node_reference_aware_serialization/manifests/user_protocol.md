# P67：节点引用感知的联合序列化优化
# Node-Reference-aware Locality Serialization for MatterGPT-SLICES

## 一、研究目标

项目目录：

`@PROJECT_ROOT@`

毕业论文：

《基于深度学习的材料逆向生成》

当前研究状态：

第一核心算法候选：

**C2：动态端点引用与闭合预算约束解码。**

第二核心算法候选：

**NRLS：Node-Reference-aware Locality Serialization。**

强训练基线：

- 原始 MatterGPT MLE。
- BFS + MLE。
- TLS + MLE。
- K2 Parallel MTP。
- Frozen MatterGPT + C2。
- Frozen MatterGPT + Temperature 1.08 + C2。

P66 TLS 三 Seed 复验已经 STOP。

P66 的关键结果：

- TLS 相对 BFS 的 C2 严格训练暴露库外合理唯一率提高2.47 pp。
- 请求组95% CI：[1.25, 3.65]。
- 训练 Seed 95% CI：[-4.42, 9.36]。
- 三个 Seed 的差值：-0.60、+3.20、+4.80 pp。
- 验证集事件距离 J：9.2693 → 8.8890。
- 声明到端点平均距离：66.4178 → 66.4178。
- 128 Token以上引用率：21.371% → 21.345%。

结论：

TLS 改善了边事件局部性，但没有实质改善节点声明到端点的距离，且端到端生成收益未达到预注册标准。

本阶段不再修改 TLS 原始排序目标。

研究一个新的候选机制：

**同时优化节点声明顺序、节点引用编号和完整边事件顺序，使相关节点信息与后续引用尽可能靠近，从而改善 Transformer 的结构序列建模。**

核心问题：

1. 节点重编号是否能够显著降低真实 Token 级引用距离？
2. 联合优化是否优于简单 Degree Ordering、RCM、BFS 和 P66 TLS？
3. 引用距离改善能否转化为模型预测能力改善？
4. 模型预测能力改善能否转化为真实生成收益？
5. NRLS 能否在三个独立训练 Seed 上复现？
6. 是否具备成为第二个独立计算机算法创新点的条件？

本阶段不预先认定 NRLS 有效。

不重新训练 EML。

不重新训练 WiSE-FT。

不重新训练 GA-SRM。

不重新训练 MDLM。

不启动 Conditional VAE。

不修改 C2。

---

# 二、历史数据与源码审计

首先读取：

- P43：结构事件表示。
- P62：TLS 原始实现。
- P65：新颖性参考库审计。
- P66：TLS 三 Seed 复验。

重点文件：

`experiments/P62_serialization_marginal_likelihood/`

`experiments/P65_evaluation_reliability_audit/`

`experiments/P66_tls_multiseed_replication/`

实际目录以服务器为准。

重点读取：

- P43 Event Parser。
- P43 无损 Token 回环。
- P62 TLS 排序源码。
- P62 BFS 实现。
- P66 TLS 完整结果。
- P66 周期图等价证书。
- P66 C2 兼容性。
- P66 新颖性统计。
- P66 训练配置。
- P66 三 Seed 统计。

## 2.1 必须保留 P66 结论

P66 已经验证：

边事件局部性改善，并不意味着节点引用距离改善。

因此 P67 必须把：

**Node Declaration-to-Reference Distance**

作为第一机制指标。

不能再次只优化边事件之间的距离。

## 2.2 读取实际 SLICES 语法

这是最重要的工程前提。

不能直接假设节点声明、元素 Token、节点编号和端点 Token 的具体排列方式。

必须从真实 Parser、Serializer、Tokenizer 和 C2 源码中确认：

- 节点声明的实际语法。
- 元素与节点编号的对应关系。
- 节点编号的合法范围。
- U/V 端点表示。
- 周期平移标签。
- 边方向。
- 多重边。
- 自环。
- EOS。
- Padding。
- C2 节点引用合法集合。
- 闭合预算规则。

如果当前 SLICES 实现不允许任意节点重编号或节点声明重排，必须如实报告。

不得通过修改 Parser 或 C2 来人为使 NRLS 通过。

输出：

`reports/P67_historical_mechanism_audit.md`

`reports/P67_slices_grammar_audit.md`

`reports/P67_source_implementation_audit.md`

---

# 三、P67-A：节点引用距离优化

这是本阶段第一项核心研究。

## A1. 建立节点引用统计

对于每个节点 v，统计：

- 声明位置。
- 声明 Token Span。
- U 端点引用次数。
- V 端点引用次数。
- 总引用次数。
- 第一次引用位置。
- 最后一次引用位置。
- 平均引用位置。
- 最远引用位置。
- 不同边事件的分布。

节点引用次数必须包含真实的周期多重边。

不能将周期图简化为普通简单图。

同一节点在多个周期边中出现的引用必须分别统计。

## A2. Token 级真实距离

定义：

\[
d(v)=\text{Position}(\text{Declaration}(v))
\]

\[
r(v,e)=\text{Position}(\text{Reference}(v,e))
\]

定义：

\[
J_{\mathrm{ref}}
=
\frac{1}{2|E|}
\sum_{e=(u,v)\in E}
\left(
|d(u)-r(u,e)|
+
|d(v)-r(v,e)|
\right)
\]

其中：

- d(v)：节点声明的真实 Token 位置。
- r(v,e)：对应端点引用的真实 Token 位置。
- E：完整周期边事件集合。

必须使用实际 Tokenizer 产生的 Token Offset。

不能仅使用事件编号距离冒充 Token 距离。

同时统计：

- 平均引用距离。
- 中位数引用距离。
- P90。
- P95。
- 最大引用距离。
- 128 Token以上引用比例。
- 256 Token以上引用比例。
- 384 Token以上引用比例。

分别统计 U 和 V。

## A3. 节点重编号

设原始节点集合为：

\[
V=\{v_1,v_2,\ldots,v_n\}
\]

节点重编号为一个双射：

\[
\sigma:V\rightarrow\{0,1,\ldots,n-1\}
\]

对所有边：

\[
e=(u,v,\ell)
\]

同步转换：

\[
e'=(\sigma(u),\sigma(v),\ell)
\]

其中：

- u：原始第一端点。
- v：原始第二端点。
- l：实际周期标签。

必须保持：

- 元素与原节点的对应关系。
- 所有端点引用。
- 周期平移。
- 边方向。
- 多重边。
- 自环。
- 图的完整周期关系。

如果规范化过程中需要交换一条边的方向，必须依据原始 SLICES 约定正确变换周期平移，不能只交换 U/V。

## A4. 声明顺序优化

对节点声明顺序进行优化。

首先计算每个节点的引用频次：

\[
c(v)=\text{NumberOfReferences}(v)
\]

建立以下简单基线：

1. 原始节点顺序。
2. 随机节点顺序。
3. 按引用次数排序。
4. 按引用次数和声明 Token Span 的联合规则排序。
5. Reverse Cuthill–McKee。
6. Spectral Ordering（如果 CPU 成本合理）。

特别注意：

如果所有节点声明均位于边事件之前，且声明 Token Span 相同，则对固定边顺序：

\[
J_{\mathrm{ref}}
=
\text{constant}
-
\sum_v c(v)d(v)
\]

因此，低引用频次节点放在前面、高引用频次节点放在后面，可能已经是该简化目标下的最优解。

当声明 Token Span 不同，应根据真实位置计算目标，不能直接使用简单降序 Degree 排列。

**必须先验证 Degree Ordering 是否已经解决大部分引用距离问题。**

如果简单 Degree Ordering 已经达到最优或近似最优，不能为了算法复杂度而继续包装 NRLS。

## A5. 节点声明与边事件联合优化

研究同时优化：

- 节点声明顺序。
- 节点编号。
- 边事件顺序。

建立：

\[
J_{\mathrm{NRLS}}
=
\lambda J_{\mathrm{ref}}
+
(1-\lambda)J_{\mathrm{event}}
\]

其中：

\[
J_{\mathrm{event}}
=
\frac{1}{|\mathcal A|}
\sum_{(e_i,e_j)\in\mathcal A}
|\pi(e_i)-\pi(e_j)|
\]

A 表示共享节点的完整边事件关系。

第一版不引入复杂的材料属性权重。

lambda 只允许在开发集进行有限选择。

必须进行归一化，避免不同序列长度造成目标尺度不一致。

候选优化方法：

- 基于 Degree 的初始排序。
- RCM 初始化。
- 局部节点交换。
- 局部边事件交换。
- 联合贪心搜索。

优先实现一个简单、确定性、可复现的算法。

如果使用局部交换：

每次交换必须保持图等价。

保存每次接受的交换及目标变化。

冻结：

- 最大搜索次数。
- 停止条件。
- 初始化规则。
- Tie-breaking。
- 随机种子。

不得使用测试集生成指标选择最优排序。

输出：

`reports/P67_reference_distance_objective.md`

`reports/P67_node_relabeling_algorithm.md`

`reports/P67_joint_serialization_algorithm.md`

---

# 四、P67-B：CPU 算法比较与准入

本阶段首先执行 CPU 验证。

不通过 CPU 门槛，不启动 GPU 训练。

## B1. 比较矩阵

| 方法 | 节点顺序 | 节点编号 | 边顺序 |
|---|---|---|---|
| B0 原始 | 原始 | 原始 | 原始 |
| B1 BFS | 原始 | 原始 | BFS |
| B2 TLS | 原始 | 原始 | TLS |
| B3 Degree | Degree | 同步重映射 | 原始 |
| B4 RCM | RCM | 同步重映射 | 原始 |
| B5 NRLS | 联合优化 | 同步重映射 | 联合优化 |

另将随机节点重编号作为诊断基线。

如果 RCM 或 Degree Ordering 的结果明显优于其他简单方法，后续训练必须使用最强简单基线。

## B2. CPU 数据

优先使用：

- P43 已认证结构。
- P62 TLS 数据。
- P66 完整训练、验证数据。
- P65 已核验的结构参考数据。

保持 Crystal Group 划分。

所有同一晶体的等价视图必须在同一数据划分。

## B3. 主要机制门

建议 NRLS 相对最强简单节点排序基线：

- 平均 Token 级引用距离至少降低10%。
- P95 引用距离有明确改善。
- 128 Token以上引用比例有明确下降。
- 事件局部性不能明显恶化。
- 完整周期图等价率100%。
- SLICES 回环通过率100%。

具体门槛必须在 CPU 结果揭盲前冻结。

对配对结构计算差值和置信区间。

不能只比较平均值。

## B4. 失败情况

如果：

- Degree Ordering 已经达到 NRLS 的效果。
- RCM 已经达到 NRLS 的效果。
- NRLS 只能降低事件编号距离，不能降低实际 Token 距离。
- NRLS 导致大量结构不能通过原始 Parser。
- NRLS 无法被原始 C2 接受。

则停止复杂 NRLS 的 GPU 训练。

保留简单排序结果作为成熟算法适配，不将其宣称为原创算法。

输出：

`reports/P67_cpu_algorithm_comparison.md`

`reports/P67_reference_distance_results.md`

`reports/P67_cpu_gate_decision.md`

---

# 五、P67-C：结构等价和 C2 兼容性

这是进入训练前必须通过的工程合同。

## C1. 周期图等价

对于所有转换前后的结构：

必须保证原生周期图完全一致。

逐项核验：

- 元素组成。
- 节点数量。
- 节点属性。
- 节点映射。
- 周期边数量。
- 有向边关系。
- 周期平移标签。
- 多重边。
- 自环。
- 结构连接关系。

保存原始节点到新节点的映射。

## C2. 原生 CIF 回环

使用相同的冻结重构器：

1. 原始 SLICES 重构 CIF。
2. NRLS SLICES 重构 CIF。
3. 对两个 CIF 进行统一 StructureMatcher。
4. 检查周期结构等价。
5. 检查组成和晶胞关系。

如果不同序列重构为相同周期结构，必须保存证书。

## C3. C2 合法性

不修改原始 C2。

检查：

- 节点声明是否合法。
- 端点引用是否合法。
- U/V 映射正确。
- 周期标签合法。
- 闭合预算不变。
- EOS 不变。
- 节点覆盖不变。

所有排序臂使用相同 C2。

如果某种节点顺序不能被 C2 接受：

记录真实失败。

不得修改 C2 使其接受。

## C4. 生成时无目标图泄漏

训练时可以根据完整训练结构生成确定性的目标序列化表示。

推理时不允许：

- 读取目标 CIF。
- 读取目标完整周期图。
- 读取未来边事件。
- 根据目标节点顺序重排生成结果。
- 使用真实测试图优化排列。

模型必须从已有上下文中学习 NRLS 生成顺序。

输出：

`reports/P67_graph_equivalence_contract.md`

`reports/P67_cif_reconstruction_equivalence.md`

`reports/P67_C2_compatibility.md`

`reports/P67_no_target_graph_leakage.md`

---

# 六、P67-D：GPU Pilot 准入

只有以下条件全部满足才进入 GPU 训练：

1. 实际 SLICES 语法允许节点重编号。
2. 元素与节点映射能够正确保持。
3. 周期平移标签没有丢失。
4. 原始 Parser 回环通过。
5. 原始 C2 兼容性通过。
6. NRLS 明显降低真实 Token 级引用距离。
7. NRLS 优于 Degree/RCM 等简单排序，或者在开发集上存在明确的额外机制收益。
8. 训练数据与测试数据严格隔离。
9. 能够冻结唯一的 NRLS 算法配置。

如果任何关键合同失败：

停止 GPU Pilot。

不能为了完成 GPU 实验而降低合同。

## D1. 单 Seed Pilot

只使用一个新的训练 Seed。

建议：

Seed 301。

必须先核实历史使用记录。

如果已经使用，换成未使用 Seed 并冻结。

## D2. Pilot 训练矩阵

| 编号 | 方法 | 作用 |
|---|---|---|
| A0 | 原始排序 + MLE | 原始基线 |
| A1 | BFS + MLE | 简单图排序 |
| A2 | TLS + MLE | P66 参考 |
| A3 | 最强简单节点排序 + MLE | Degree/RCM |
| A4 | NRLS + MLE | 核心候选 |

所有实验臂使用：

- 相同 MatterGPT 初始化。
- 相同 Backbone。
- 相同 Tokenizer。
- 相同训练 Crystal Group。
- 相同 Optimizer。
- 相同学习率。
- 相同有效 Batch Size。
- 相同 Token Exposure。
- 相同训练更新。
- 相同 C0/C2。
- 相同训练预算。

本轮不加入 K2 Loss。

## D3. 训练步数

优先沿用 P66：

2,000次 Optimizer Updates。

保存：

- Step0。
- Step250。
- Step500。
- Step1000。
- Step1500。
- Step2000。

正式生成使用预注册的Step2000 Checkpoint。

如果训练资源不足：

在揭盲前统一减少所有实验臂训练步数。

不能单独缩短某个对照。

## D4. 训练数据

使用 P26 已冻结的训练划分。

相同晶体的所有等价视图进入同一 Crystal Group。

本轮不扩展数据库。

不增加 DFT。

不使用验证和测试结构选择节点排列规则。

输出：

`reports/P67_training_configuration.md`

`reports/P67_training_budget.md`

`reports/P67_pilot_training_results.md`

---

# 七、P67-E：端到端生成评价

单 Seed Pilot 的主要目的是判断 NRLS 是否值得进入三个 Seed 正式复验。

## E1. 生成规模

每个主要实验臂：

- C0：300条。
- C2：300条。

A0—A4共3,000条正式请求。

如实际预算允许，可在正式揭盲前统一提高到每臂每种解码500条。

不得根据中间结果选择性增加NRLS请求数量。

## E2. 请求协议

统一：

- 目标属性请求。
- Sampling Seed。
- Temperature。
- Top-k。
- Top-p。
- 最大序列长度。
- Tokenizer。
- C0。
- C2。
- CIF重构。
- StructureMatcher。
- CPU Worker数量。
- 超时规则。

各实验臂共享相同Request Group。

正式生成前冻结Manifest。

## E3. 主要指标

C2下：

\[
Y_{\mathrm{novel}}
=
\frac{
N_{\mathrm{reasonable,unique,novel}}
}{
N_{\mathrm{requests}}
}
\]

主要比较：

NRLS vs 最强简单节点排序基线。

第二比较：

NRLS vs BFS。

不能只与原始排序比较。

## E4. 结构产出

报告：

- Syntax Validity。
- C2 Replay Success。
- CIF Reconstruction Success。
- Reasonable Rate。
- Reasonable Unique Rate。
- Strict Training-exposure Novel Unique Rate。
- Extended Reference-library Novelty。
- Geometry Diversity。

所有失败进入分母。

## E5. 多样性

沿用 P30/P66 冻结几何指纹：

- 平均两两几何距离。
- 平均最近邻距离。
- 独立角度指纹。
- 结构簇数量。
- 相同组成下的几何多样性。

不能把节点重新编号和边重排序产生的不同字符串当成不同晶体。

## E6. 属性

P0 仅作为探索性诊断。

报告：

- 代理形成能 MAE。
- 代理覆盖率。
- 不同组成下的预测分布。
- 目标窗口命中。

不得以P0代理命中作为本轮唯一GO依据。

不开展DFT。

## E7. 外部强基线

尽可能使用相同请求重新评价：

- Frozen MatterGPT + C2。
- Frozen MatterGPT + Temperature 1.08 + C2。
- K2 + C2。
- W3 + C2。

如果复用历史请求：

明确标记为外部参考。

不能将不同请求、不同新颖性参考库的历史结果直接进行严格配对比较。

输出：

`reports/P67_generation_protocol.md`

`reports/P67_generation_results.md`

`reports/P67_novelty_diversity_analysis.md`

---

# 八、P67-F：机制归因

这是判断 NRLS 是否真正具备独立算法贡献的关键。

## F1. 引用距离

检查：

- 声明到U引用距离。
- 声明到V引用距离。
- 节点总引用距离。
- P95。
- 最大距离。
- 长距离引用比例。

## F2. 预测能力

使用相同验证结构和认证等价视图比较：

- Validation NLL。
- Token Top-1。
- U/V Top-1。
- Complete Edge Exact Match。
- Long-range Reference Accuracy。
- EOS Accuracy。

必须区分：

各自训练排序上的NLL和共同视图上的NLL。

不能只在自己更容易的训练排序上评价。

## F3. 结构分布

检查：

- 元素组成分布。
- 周期图结构分布。
- 训练集复现率。
- 结构重复率。
- 新颖结构数量。
- 不同节点度数结构的覆盖。
- 不同序列长度下的收益。

## F4. 复杂算法是否必要

必须回答：

如果 Degree Ordering 已经获得大部分引用距离改善，那么NRLS是否仍然提供额外收益？

如果 RCM 已经达到相同的生成效果，NRLS是否只是复杂实现？

如果NRLS只提高NLL而不提高生成结构产出，则不具备本轮的核心研究价值。

输出：

`reports/P67_reference_mechanism_attribution.md`

`reports/P67_prediction_analysis.md`

`reports/P67_structure_distribution_analysis.md`

`reports/P67_simple_baseline_attribution.md`

---

# 九、P67-G：预注册GO/STOP标准

正式GPU训练前冻结：

`reports/P67_preregistered_analysis.md`

保存SHA256。

## G1. CPU机制门

NRLS相对最强简单节点排序：

- 平均真实Token级引用距离至少降低10%。
- P95引用距离有明显改善。
- 长距离引用比例下降。
- 事件局部性不能明显恶化。
- 图等价证书100%通过。

## G2. 单Seed生成门

NRLS相对最强简单排序基线：

建议：

C2训练集外合理唯一率至少提高3 pp。

请求组配对95% CI支持正向收益。

同时：

- 合理率下降不超过2 pp。
- 几何多样性至少保留95%。
- C0完整报告。
- 新颖性采用严格训练暴露参考库。

单Seed通过仅允许进入三Seed复验，不代表创新成立。

## G3. 训练机制门

至少存在：

- 引用距离改善。
- 预测能力改善。
- 自由生成改善。

三者之间的证据联系。

不能仅凭排序目标J降低就认定算法有效。

## G4. STOP

以下情况停止当前NRLS配置：

- 简单Degree/RCM已经达到同等效果。
- 真实Token级引用距离没有明显下降。
- C2兼容性失败。
- 周期图等价性失败。
- 生成收益没有超过简单基线。
- 多样性明显下降。
- C0严重退化。
- 排序计算成本抵消实际收益。

如果简单Degree Ordering本身有效，可以保留为成熟算法适配结果，但不能将其包装成新的复杂算法。

---

# 十、P67-H：资源配置

服务器：

`compute-1`

指定物理GPU：

**GPU 0、GPU 1、GPU 2、GPU 3。**

允许与其他进程共享。

不要求独占。

不终止其他任务。

不修改其他任务配置。

## H1. 启动检查

```bash
nvidia-smi
nvidia-smi -L
nvidia-smi pmon -c 1
lscpu
free -h
df -h
```

记录：

- GPU物理型号。
- GPU物理编号。
- 可用显存。
- 当前进程。
- GPU利用率。
- CPU负载。
- 内存。
- 磁盘空间。

必须核实物理GPU与CUDA_VISIBLE_DEVICES的映射。

不能假定物理GPU0一定对应CUDA逻辑设备0。

## H2. 共享资源原则

允许其他训练和推理任务同时运行。

不得：

- kill其他PID。
- 清空其他任务显存。
- 独占指定GPU。
- 修改其他进程环境。
- 将其他任务占用计入本实验。

只在可用显存和计算资源允许时启动新Worker。

如果显存不足，排队执行。

不允许为了让四张卡全部启动而挤占其他任务资源。

## H3. GPU调度

资源允许时：

- GPU0：A0/A1。
- GPU1：A2/A3。
- GPU2：A4。
- GPU3：统一生成评价及后续队列。

实际根据可用资源动态调整。

允许多个独立Seed或实验臂并行。

每个任务保存独立PID、日志和Checkpoint。

## H4. GPU预算

本轮建议总预算上限：

**4 GPU·h。**

包括：

- 训练冒烟。
- 单Seed训练。
- 中间Checkpoint验证。
- C0/C2生成。
- 外部基线必要补测。

CPU阶段不计GPU预算。

先执行真实Benchmark。

如果4 GPU·h不足：

优先保证完整的主要实验臂：

- BFS。
- 最强简单节点排序。
- NRLS。

再保留原始排序和TLS参考。

统一降低请求数量，最低每臂每种解码200条。

不能只减少NRLS或BFS的请求数量。

如果无法完成有意义的单Seed实验，报告INCONCLUSIVE，不得将严重欠训练结果判定为STOP。

## H5. CPU重构

使用固定Worker数量。

每个CIF候选独立执行。

设置统一超时。

支持：

- 失败Worker回收。
- 断点续传。
- 队列状态保存。
- 失败记录。
- 重构进度恢复。

超时进入失败分母。

不能让单个重构任务阻塞全部生成评价。

---

# 十一、P67-I：执行顺序

第一阶段：

读取P43/P62/P65/P66原始数据和源码。

第二阶段：

核实实际SLICES节点声明、节点编号和周期边语法。

第三阶段：

恢复TLS和BFS。

第四阶段：

实现Degree Ordering和RCM。

第五阶段：

实现节点重编号与端点同步映射。

第六阶段：

实现NRLS联合优化。

第七阶段：

完成CPU引用距离、周期图等价、Parser回环和C2兼容性测试。

第八阶段：

冻结CPU算法门槛。

第九阶段：

通过CPU门后进行GPU单Seed Pilot。

第十阶段：

完成统一训练和中间Checkpoint评价。

第十一阶段：

完成C0/C2正式生成。

第十二阶段：

完成CIF重构、StructureMatcher和新颖性评价。

第十三阶段：

完成局部性、预测和生成机制归因。

第十四阶段：

完成实际训练和推理成本评价。

第十五阶段：

给出GO/CONDITIONAL GO/STOP。

不要只输出研究计划。

CPU门通过后，必须实际完成GPU训练和端到端生成。

---

# 十二、交付目录

新建：

`experiments/P67_node_reference_aware_serialization/`

P14—P66全部历史文件只读。

目录：

```text
P67_node_reference_aware_serialization/
├── README.md
├── source_audit/
├── manifests/
├── graph_mapping/
├── serialization/
├── configs/
├── tests/
├── checkpoints/
├── generation/
├── reconstruction/
├── metrics/
├── figures/
├── logs/
├── reports/
└── SHA256SUMS
```

必须生成：

1. `reports/P67_historical_mechanism_audit.md`
2. `reports/P67_slices_grammar_audit.md`
3. `reports/P67_source_implementation_audit.md`
4. `reports/P67_reference_distance_objective.md`
5. `reports/P67_node_relabeling_algorithm.md`
6. `reports/P67_joint_serialization_algorithm.md`
7. `reports/P67_cpu_algorithm_comparison.md`
8. `reports/P67_reference_distance_results.md`
9. `reports/P67_cpu_gate_decision.md`
10. `reports/P67_graph_equivalence_contract.md`
11. `reports/P67_cif_reconstruction_equivalence.md`
12. `reports/P67_C2_compatibility.md`
13. `reports/P67_no_target_graph_leakage.md`
14. `reports/P67_training_configuration.md`
15. `reports/P67_training_budget.md`
16. `reports/P67_pilot_training_results.md`
17. `reports/P67_generation_protocol.md`
18. `reports/P67_generation_results.md`
19. `reports/P67_novelty_diversity_analysis.md`
20. `reports/P67_reference_mechanism_attribution.md`
21. `reports/P67_prediction_analysis.md`
22. `reports/P67_structure_distribution_analysis.md`
23. `reports/P67_simple_baseline_attribution.md`
24. `reports/P67_compute_efficiency.md`
25. `reports/P67_preregistered_analysis.md`
26. `reports/P67_novelty_boundary.md`
27. `reports/P67_final_decision.md`
28. `reports/P67_experiment_summary.csv`

保存：

- 原始SLICES。
- 原始节点映射。
- 新节点映射。
- 元素映射。
- 原始周期边集合。
- 重映射周期边集合。
- 周期平移标签。
- 排序前后Token。
- 真实Token Offset。
- Node Reference Distance。
- Event Dependency Graph。
- 局部性目标值。
- BFS结果。
- TLS结果。
- Degree Ordering结果。
- RCM结果。
- NRLS结果。
- CIF回环。
- C2回放。
- 训练Manifest。
- 初始化Checkpoint SHA256。
- 训练Checkpoint。
- 生成请求。
- 原始生成Token。
- 结构匹配。
- 新颖性。
- 几何指纹。
- GPU/CPU时间。
- 失败和超时。
- 统计脚本。
- 输入输出SHA256。

---

# 十三、最终必须提供的结果表

## 表一：引用距离比较

| 方法 | 平均引用距离 | P95 | 最大距离 | ≥128 Token比例 | ≥256 Token比例 |
|---|---:|---:|---:|---:|---:|
| 原始排序 | | | | | |
| BFS | | | | | |
| TLS | | | | | |
| Degree | | | | | |
| RCM | | | | | |
| NRLS | | | | | |

## 表二：结构局部性

| 方法 | Event J | 平均事件距离 | P95事件距离 | 图带宽 |
|---|---:|---:|---:|---:|
| 原始排序 | | | | |
| BFS | | | | |
| TLS | | | | |
| Degree | | | | |
| RCM | | | | |
| NRLS | | | | |

## 表三：单Seed生成结果

| 方法 | C0合理率 | C0新颖唯一率 | C2合理率 | C2合理唯一率 | C2新颖唯一率 | 几何距离 |
|---|---:|---:|---:|---:|---:|---:|
| 原始MLE | | | | | | |
| BFS MLE | | | | | | |
| TLS MLE | | | | | | |
| Degree MLE | | | | | | |
| NRLS MLE | | | | | | |

## 表四：计算成本

| 方法 | 排序CPU时间 | 训练GPU时间 | 推理GPU时间 | 重构CPU时间 | 新颖结构/分钟 |
|---|---:|---:|---:|---:|---:|
| 原始排序 | | | | | |
| BFS | | | | | |
| TLS | | | | | |
| Degree | | | | | |
| RCM | | | | | |
| NRLS | | | | | |

---

# 十四、最终必须回答的问题

1. SLICES是否允许任意节点重编号？
2. 节点声明顺序是否影响真实Token位置？
3. 节点编号改变是否需要同步修改全部端点？
4. 周期平移标签是否能够完全保持？
5. 简单Degree Ordering能否降低节点引用距离？
6. RCM能否进一步改善？
7. P66 TLS为何无法降低声明到引用距离？
8. NRLS能否同时降低引用距离和事件距离？
9. NRLS是否优于最强简单排序？
10. 是否保持周期图完全等价？
11. 是否保持CIF重构一致？
12. 是否完全兼容原始C2？
13. 是否存在任何目标图信息泄漏？
14. 引用距离改善是否降低验证NLL？
15. 是否改善U/V端点预测？
16. 是否提高完整边事件预测？
17. 是否提高C2合理唯一结构产出？
18. 是否提高训练集外合理唯一结构产出？
19. 是否保持几何多样性？
20. C0是否发生退化？
21. 是否优于Frozen T1.08和K2强参考？
22. 排序成本是否抵消生成收益？
23. 是否存在独立于Degree/RCM的NRLS机制？
24. 是否值得进入三个Seed正式复验？
25. 是否具备成为硕士论文第二核心算法的潜力？

---

# 十五、严格执行纪律

1. P14—P66历史文件全部只读。
2. 不覆盖P66 TLS原始源码。
3. 不修改MatterGPT Transformer。
4. 不修改Tokenizer。
5. 不修改C0/C2。
6. 不修改K2。
7. 不修改StructureMatcher阈值。
8. 不增加材料数据库。
9. 不开展DFT。
10. 不丢失节点元素对应关系。
11. 不丢失周期平移标签。
12. 不改变多重边和自环语义。
13. 不把字符串变化计为结构新颖性。
14. 不使用目标完整图辅助推理。
15. 不将目标图排序结果作为测试时已知条件。
16. 不将简单Degree Ordering或RCM直接宣称为原创。
17. 不将事件距离改善等同于引用距离改善。
18. 不将NLL改善等同于生成收益。
19. 不只与原始排序比较，必须保留BFS和TLS。
20. 不将23,583个结构全部自动视为训练暴露结构。
21. 不将P0代理命中称为真实形成能命中。
22. 不删除失败请求。
23. 不将请求级统计当作训练Seed统计。
24. 不因CPU门未通过而强行启动GPU。
25. 不超过冻结GPU预算。
26. 不独占compute-1指定GPU。
27. 不终止其他进程。
28. 不修改其他任务配置。
29. 不为了获得GO而修改预注册门槛。
30. 所有成功、失败和阴性结果完整归档。
31. 所有交付物完成SHA256核验。

---

# 十六、最终研究定位

第一核心算法候选：

**C2：动态端点引用与闭合预算约束解码。**

第二核心算法候选：

**NRLS：节点引用感知的联合序列化优化。**

其研究目标：

通过联合优化节点声明顺序、节点编号与边事件顺序，减少周期图线性化过程中的结构引用距离，改善Transformer对晶体拓扑的学习。

必须证明：

- 比简单Degree Ordering更好。
- 比RCM更好。
- 比BFS更好。
- 比P66 TLS更好。
- 在真实生成中具有独立收益。

如果简单排序已经解决问题，则采用简单方案，不强行保留NRLS算法名称。

现在开始执行P67。

使用compute-1物理GPU 0、1、2、3，共享模式。

首先完成实际SLICES语法审计和CPU引用距离比较。

如果Degree Ordering或RCM已经达到相同效果，停止复杂联合优化。

只有NRLS相对最强简单排序有明确的机制优势、周期图等价和C2兼容性100%通过后，才启动GPU单Seed Pilot。

最终必须通过端到端生成评价决定是否进入三Seed复验。

不要只输出研究计划。

不要只做CPU探针后给出算法有效的结论。

不要为了继续研究而增加不必要的复杂度。

真正目标是找到一个相对简单强基线具有可重复实际收益、可以被严格解释和复现的第二个计算机算法创新点。