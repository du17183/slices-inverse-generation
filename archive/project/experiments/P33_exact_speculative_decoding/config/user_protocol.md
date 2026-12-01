# P33：SLICES 结构约束下的精确投机解码（Exact Speculative Decoding）

## 一、研究目标

项目目录：

`@PROJECT_ROOT@`

研究方向：

**面向结构化序列生成的精确投机解码算法。**

本阶段研究将 Speculative Decoding 与 MatterGPT 的 C2 约束解码结合。

参考论文和项目：

1. Accelerating Large Language Model Decoding with Speculative Sampling
   https://arxiv.org/abs/2302.01318

2. Fast Inference from Transformers via Speculative Decoding
   https://arxiv.org/abs/2211.17192

3. XGrammar
   https://github.com/mlc-ai/xgrammar

4. EAGLE-3
   https://arxiv.org/abs/2503.01840
   https://github.com/SafeAILab/EAGLE

5. Speculative Decoding in XGrammar
   https://xgrammar.mlc.ai/docs/latest/using_xgrammar/engine_integration.html

### 核心研究问题

1. 如何在 C2 动态合法 Token 约束下实现精确投机采样？
2. 草稿模型能否有效预测 SLICES 后续 Token？
3. 能否利用 SLICES 的节点编号、边关系和周期图状态构造专用 Draft？
4. 批量验证是否能够减少 MatterGPT 的串行前向次数？
5. 能否在保持原始 C2 生成分布的前提下提高 Token 吞吐？
6. GPU 加速能否转化为端到端合理且唯一结构产出提升？

本阶段只进行 CPU 审计、离线分布验证和小规模工程 Pilot。

未经分布一致性验证，不允许开展正式 GPU 训练。

---

## 二、P33-A：历史基线和 C2 实现审计

读取：

- `experiments/P16_constraint_validation/reports/P16_decision.md`
- `experiments/P18_graph_attention_cpu/reports/P18_causality_audit.md`
- `experiments/P30_constrained_curriculum/reports/P30_constrained_decoding_comparison.md`
- `experiments/P30_constrained_curriculum/reports/P30_parallel_throughput.md`
- `experiments/P30_constrained_curriculum/reports/P30_incremental_parser_performance.md`
- `experiments/P30_constrained_curriculum/reports/P30_decoding_novelty_analysis.md`
- `experiments/P32_mrt_graph_dbs/reports/P32_decision.md`
- `experiments/P28_fudge_mbr/reports/P28_P27_C0_readout_reaudit.md`

确认：

1. MatterGPT 当前模型结构。
2. 原始 Tokenizer。
3. Token ID。
4. 原始 LM Head。
5. C2 完整合法性约束。
6. Prefix Graph State。
7. Incremental Parser。
8. 节点引用状态。
9. EOS 合法性。
10. KV Cache 实现。
11. 批量前向能力。
12. GPU 和 CPU 之间的同步开销。

### 特别检查

C2 的合法 Token 集合必须是当前 Prefix 的确定性函数：

\[
\mathcal V_t^{C2}
=
\operatorname{LegalTokens}(s_{<t})
\]

同一个前缀，无论通过普通采样还是投机解码，必须得到完全相同的合法 Token 集合。

输出：

`reports/P33_c2_state_audit.md`

---

## 三、P33-B：实现普通 C2 目标分布

先把当前 C2 采样正式定义成目标概率分布。

MatterGPT 原始 Logits：

\[
z_t=f_\theta(s_{<t},c)
\]

应用 C2 合法性 Mask：

\[
\tilde z_t(v)=
\begin{cases}
z_t(v),&v\in\mathcal V_t^{C2}\\
-\infty,&v\notin\mathcal V_t^{C2}
\end{cases}
\]

再按照现有 Sampling 配置进行概率变换：

\[
p_t=\operatorname{SamplingTransform}(\tilde z_t)
\]

必须冻结：

- Temperature。
- Top-k。
- Top-p。
- 其他已有采样处理。
- C2 合法 Token 集合。
- EOS 规则。

特别要求：

C2 Mask 与 Temperature、Top-k、Top-p 的处理顺序必须与原始 C2 代码完全一致。

不能为了让投机算法更容易实现而修改原始目标分布。

### 建立基线输出

固定一组 Prefix：

- 长度较短的前缀。
- 中等长度的前缀。
- 接近节点覆盖完成的前缀。
- 存在未完成边的前缀。
- 已满足 EOS 条件的前缀。

对每个 Prefix 保存：

- 完整 Vocabulary Logits。
- C2 Legal Mask。
- 最终概率分布。
- Prefix Graph State。
- EOS 状态。

这些结果用于后续验证。

---

## 四、P33-C：精确投机采样算法实现

### C1. Draft Distribution

草稿模型根据当前前缀生成候选：

\[
q_t(v)=P_{\mathrm{draft}}(v|s_{<t},C2)
\]

草稿模型必须使用相同的：

- Tokenizer。
- Vocabulary。
- EOS 定义。
- C2 合法 Token 规则。
- Temperature。
- Top-k。
- Top-p。

第一版优先让 Draft 和 Target 使用同一个 C2 Parser 接口。

每生成一个 Draft Token，必须更新对应的 Prefix Graph State。

不能在整个 Draft Block 中重复使用第一个 Token 对应的合法 Mask。

### C2. Draft Block

设草稿长度为 K：

\[
\tilde S=
(\tilde s_1,\ldots,\tilde s_K)
\]

每个位置的 Draft 分布为：

\[
q_i(v)=
P_{\mathrm{draft}}
(v|s_{<t},\tilde s_{<i},C2)
\]

每生成一个草稿 Token：

1. 检查当前合法候选。
2. 采样 Draft Token。
3. 更新 Prefix Graph State。
4. 记录该位置的 Draft Distribution。
5. 检查 EOS。
6. 如果 EOS 合法且被采样，结束当前草稿。

如果某个 Token 导致状态不可恢复，必须停止继续扩展该 Draft。

### C3. Target Parallel Verification

Target MatterGPT 对草稿序列进行一次批量前向：

\[
p_i(v)=
P_{\mathrm{target}}
(v|s_{<t},\tilde s_{<i},C2)
\]

要求：

- 使用正确的 KV Cache。
- 使用每个 Draft 前缀对应的 C2 Mask。
- 保证所有前缀状态正确。
- 保证 Position ID 正确。
- 保证 Attention Mask 正确。
- 保证不同草稿位置之间不存在未来信息泄漏。

必须检查一次批量前向得到的各位置 Logits，与逐 Token 普通前向得到的 Logits 是否一致。

### C4. Accept / Reject

逐位置执行：

\[
a_i=
\min\left(
1,
\frac{p_i(\tilde s_i)}
{q_i(\tilde s_i)}
\right)
\]

采样均匀随机数：

\[
u_i\sim U(0,1)
\]

如果：

\[
u_i\leq a_i
\]

则接受当前 Draft Token。

否则拒绝，并从：

\[
\boxed{
r_i(v)=
\frac{
\max(0,p_i(v)-q_i(v))
}{
\sum_u\max(0,p_i(u)-q_i(u))
}
}
\]

采样修正 Token。

第一次拒绝后：

- 丢弃后续 Draft Token。
- 回滚 Prefix Graph State。
- 回滚 KV Cache。
- 接受修正 Token。
- 从新的有效前缀继续生成。

如果所有 K 个 Draft Token 都被接受，则按照原始 Speculative Sampling 算法，从下一个 Target 分布采样额外 Token。

必须按照原始精确拒绝采样规则实现，不得简化成 Top-1 一致性判断。

### C5. 数值稳定性

检查：

- q(v)=0。
- p(v)=0。
- 非法 Token。
- 合法集合为空。
- Residual Mass 为零。
- Floating Point 精度。
- Logits 溢出。
- Probability Underflow。

对于 Residual Mass 为零的情况，按照数学规则处理，不得除零。

在 GPU 上使用 FP16/BF16 时，必须检查概率修正误差。

必要时在概率归一化和 Residual Sampling 环节使用 FP32。

输出：

`reports/P33_exact_speculative_algorithm.md`

---

## 五、P33-D：SLICES 专用 Draft 方案

本阶段不直接训练新的 Draft Transformer。

先比较三种候选提议机制。

### D0：N-gram / Prefix Lookup Draft

使用已审核的训练集 SLICES 构建：

- Unigram。
- Bigram。
- Trigram。
- 更长 N-gram。
- Prefix Continuation Table。

输入当前前缀，预测可能的后续 Token。

必须只使用训练集构建，不使用验证和测试结构。

优势：

- CPU 成本低。
- 不需要训练新模型。
- 可以快速验证 Draft Acceptance。

风险：

- 长距离依赖不足。
- 对未见结构泛化能力有限。
- Draft 接受率可能较低。

### D1：SLICES 轻量统计 Draft

在 N-gram 基础上，加入经过训练集统计的：

- Token 类型。
- 当前节点数量。
- 已完成边数量。
- 当前节点引用状态。
- Prefix Graph State。
- EOS 合法状态。

构造轻量概率模型。

注意：

不能直接用完整晶体图作为 Draft 输入。

所有结构特征必须来自当前前缀。

### D2：Early-exit Draft

检查 MatterGPT 是否支持：

- Transformer 中间层输出。
- Early Exit LM Head。
- 中间层 KV Cache。
- 中间层 Logits。

如果支持，研究利用前几层产生 Draft 分布，再用完整 Transformer 验证。

必须检查：

Early-exit Draft 是否真的比 Target 前向便宜。

如果需要额外构建复杂模型或缓存，必须计入成本。

### D3：Compact Draft Model

作为后续候选，不在本阶段直接训练。

如果 D0、D1、D2 均无法获得足够接受率，再考虑训练一个小型 SLICES Draft Transformer。

不允许未经实验就假设小模型 Draft 一定能带来加速。

---

## 六、P33-E：分布一致性验证

这是本阶段最重要的门禁。

### E1. 单步概率验证

固定相同 Prefix。

分别计算：

- 普通 C2 Target 分布。
- 投机算法经过 Accept/Reject 修正后的输出分布。

对以下状态分别测试：

1. 普通 Token 预测。
2. 节点编号预测。
3. 边端点预测。
4. 周期平移 Token 预测。
5. EOS 预测。
6. 未完成边状态。
7. 接近结构闭合状态。

使用固定随机种子和大量 Monte Carlo 采样。

统计：

- Total Variation Distance。
- KL Divergence。
- Jensen-Shannon Divergence。
- Chi-square Goodness-of-fit。
- 各 Token 经验概率差异。

需要区分：

理论上的精确分布保证和有限样本 Monte Carlo 误差。

不能因为经验频率不完全相等就直接认定算法错误。

也不能仅凭小样本统计不显著就声称严格分布一致。

### E2. 完整序列分布验证

在可枚举的小词表或受限测试 Prefix 上，比较：

- 普通 C2 自回归采样。
- 精确投机采样。

比较完整序列的经验分布。

特别关注：

- 合法结构终止。
- EOS 位置。
- 节点覆盖。
- 周期图闭合。

### E3. C2 状态一致性

随机抽取多个 Prefix，执行：

```text
普通 C2 逐 Token
       │
       ▼
Prefix Graph State

投机 Draft
       │
       ▼
Draft Prefix Graph State

Target Verification
       │
       ▼
Accepted / Rejected State
```

要求：

- 接受的 Token 与普通 C2 更新后的状态一致。
- 拒绝后回滚状态与拒绝前状态一致。
- 修正 Token 后的新状态与普通 C2 更新结果一致。
- EOS 后不再提交额外 Token。
- 不允许不同 Beam 或不同请求之间状态污染。

### E4. 关键判断

必须明确：

**精确投机采样保证的是目标分布一致，不是两次采样产生完全相同的 Token 序列。**

如果需要完全相同的 Greedy 输出，应单独实现 Greedy Speculative Decoding，并逐 Token 验证与原始 Greedy C2 完全一致。

不能把 Greedy Exactness 与 Sampling Distribution Exactness 混为一谈。

分布一致性未通过，立即 STOP，不进入速度测试。

输出：

`reports/P33_distribution_equivalence.md`

---

## 七、P33-F：速度和计算成本验证

只有 E 阶段通过，才开始速度测试。

### F1. 测试 Draft 长度

比较：

\[
K\in\{2,4,6,8\}
\]

如果实际接受率很低，可以停止增加 K。

### F2. 统计指标

每次投机循环记录：

- Draft Tokens。
- Accepted Tokens。
- Rejected Tokens。
- Corrected Tokens。
- Extra Target Tokens。
- Target Forward Calls。
- Draft Forward Calls。
- 平均接受长度。
- 接受率。
- 平均循环耗时。

核心指标：

\[
\mathrm{AcceptanceRate}
=
\frac{N_{\mathrm{accepted}}}
{N_{\mathrm{draft}}}
\]

\[
\mathrm{TokensPerTargetCall}
=
\frac{N_{\mathrm{committed}}}
{N_{\mathrm{target\ calls}}}
\]

### F3. 对比基线

| 方法 | 说明 |
|---|---|
| S0 | 普通 C0 自回归 |
| S1 | 普通 C2 自回归 |
| S2 | N-gram Exact Speculative C2 |
| S3 | Graph-aware Statistical Draft |
| S4 | Early-exit Speculative C2 |

不要求所有方案都实现。

根据 CPU 门结果选择。

### F4. 端到端流水线

必须分别报告：

1. Draft 生成时间。
2. Target 验证时间。
3. C2 Parser 时间。
4. KV Cache 更新和回滚时间。
5. CIF 重构时间。
6. StructureMatcher 时间。
7. 完整 Pipeline 墙钟时间。

最终评价：

\[
Q_{\mathrm{unique}}
=
\frac{
N_{\mathrm{reasonable,\ unique}}
}{
T_{\mathrm{wall}}
}
\]

重点比较：

- 普通 C2 每分钟合理唯一结构。
- 投机 C2 每分钟合理唯一结构。

如果 Token 生成加速明显，但完整 Pipeline 吞吐没有改善，必须如实判定。

P30 已经证明 CPU 重构是主要瓶颈，因此不得只报告 Tokens/s。

---

## 八、P33-G：与已有结构化投机解码方法对比

必须重点审计：

- XGrammar Speculative Decoding。
- SGLang Speculative Decoding。
- vLLM Speculative Decoding。
- EAGLE。
- 标准 Draft-Verify。
- Grammar-constrained Speculative Sampling。

特别注意：

XGrammar 已经支持每个 Draft 位置的语法 Mask、Draft Tree 遍历、Matcher Fork 和 Rollback。

因此不能把：

普通 Draft + Target Verification + Grammar Mask

直接宣称为原创。

真正可能的创新需要来自：

1. SLICES 周期图状态的增量更新。
2. 动态端点引用和节点闭合预算。
3. 结构约束下的精确概率修正。
4. C2 状态回滚与 KV Cache 同步。
5. 根据结构状态和接受率动态选择 Draft Horizon。
6. 在严格分布一致条件下优化端到端有效结构吞吐。

以上均为候选研究点，需要与现有方法逐项比较。

如果只是将 XGrammar 接口迁移到 SLICES，论文应定位为工程适配，不得宣称通用算法创新。

输出：

`reports/P33_novelty_analysis.md`

---

## 九、P33-H：GO / STOP 判定

### GO

必须同时满足：

1. C2 目标分布精确性通过理论与实现审计。
2. Draft / Target 概率使用相同的条件与约束口径。
3. Prefix Graph State 与 KV Cache 回滚正确。
4. Draft 接受率足以抵消额外开销。
5. Target Forward Calls 明显减少。
6. GPU Token 吞吐改善。
7. 端到端合理唯一结构吞吐改善。
8. 不改变 C2 结构有效性。
9. 有明确区别于 XGrammar 等已有方法的技术贡献。

### CONDITIONAL GO

如果分布一致性通过，GPU Token 吞吐提高，但 CPU 重构仍然占主导：

保留为推理优化工程成果，不立即列为论文核心创新。

### STOP

出现以下情况立即停止：

- 目标分布不一致。
- C2 Mask 更新错误。
- 拒绝后 Parser 状态无法正确回滚。
- Draft 接受率过低。
- Draft 成本超过节省的 Target 计算。
- 端到端有效结构吞吐没有改善。
- 没有超出已有 Grammar-constrained Speculative Decoding 的算法贡献。

---

## 十、P33 执行纪律

本阶段：

- 优先 CPU。
- 不训练完整 MatterGPT。
- 不训练新 Draft Transformer。
- 不修改 P14—P32 历史 Checkpoint。
- 不修改 C2 规则。
- 不修改 C0/C2 评价程序。
- 不使用未经认证的旧 Alex 数据。
- 不使用测试集构造 Draft。
- 不使用完整晶体图构造前缀状态。
- 不通过近似接受规则冒充精确投机采样。
- 不将 GPU 吞吐改善等同于端到端吞吐改善。
- 不把已有 XGrammar 方法描述为原创。

只有分布一致性通过后，才允许进行小规模 GPU 推理测试。

---

## 十一、P33 交付物

建立：

`experiments/P33_exact_speculative_decoding/`

生成：

1. `reports/P33_c2_state_audit.md`
2. `reports/P33_speculative_source_audit.md`
3. `reports/P33_exact_speculative_algorithm.md`
4. `reports/P33_draft_model_comparison.md`
5. `reports/P33_distribution_equivalence.md`
6. `reports/P33_parser_kv_rollback_audit.md`
7. `reports/P33_acceptance_rate_analysis.md`
8. `reports/P33_token_throughput.md`
9. `reports/P33_end_to_end_throughput.md`
10. `reports/P33_novelty_analysis.md`
11. `reports/P33_decision.md`
12. `reports/P33_experiment_summary.csv`

最终明确回答：

1. 是否实现了精确 C2 投机采样？
2. 批量验证与普通逐 Token 采样是否具有相同目标分布？
3. 哪一种 Draft 最有效？
4. 平均每次 Target Forward 能提交多少 Token？
5. 是否减少 GPU 前向次数？
6. 是否提高 Token 吞吐？
7. 是否提高端到端有效唯一结构吞吐？
8. 是否优于普通 C2？
9. 是否区别于 XGrammar 等已有实现？
10. 是否值得作为毕业论文独立算法创新？

**本阶段最高优先级：先证明 C2 约束下的精确分布一致性，再研究 SLICES 专用 Draft 是否能够带来真实加速。**

现在开始执行 P33。