# P107：C2-Aware Active Row Scheduling 与端到端生成吞吐优化

# Constraint-Aware Active Row Scheduling for Efficient SLICES Generation

## 一、研究目标

项目：

`@PROJECT_ROOT@`

当前第一创新点候选：

C2：Dynamic Endpoint Reference and Closure-Budget Constrained Decoding。

当前强训练基线：

K2：Parallel Multi-Token Prediction。

结构生成适配：

PRA：Pointer Reference Attention。

本轮不再探索新的 Transformer Backbone，也不重新训练模型。

**核心目标：在完全保持 C2 生成语义、Token 概率分布和结构输出合同的条件下，优化自回归生成的动态批调度，减少已经结束的请求继续占用 GPU 计算的问题。**

### P106 已有发现

P106 核查了历史90个批次：

- 约49.7%的行步发生在对应请求已经结束之后。
- 这是可削减计算量的估计，不是真实 GPU 提速比例。
- 活跃行调度已有成熟公开实现。
- C2 约束状态可能为调度策略提供额外信息。
- 必须证明 C2-aware 方法优于成熟调度基线，才有理由将其发展为独立算法贡献。

P106 最终裁决为 STOP，P107 只针对活跃行调度开展新的、范围严格限定的验证。

### 本轮需要回答

1. 49.7%的无效行步能否从原始执行日志中准确复现？
2. 实际 GPU 时间中有多少可以通过动态移除结束请求而节约？
3. Active Row Compaction 能否改善吞吐？
4. Continuous Batching 和 Iteration-Level Scheduling 能否取得相同或更好的收益？
5. C2 的动态状态是否能够帮助设计更好的调度策略？
6. C2-Aware Scheduler 能否超过成熟调度方法？
7. 调度优化是否改变每个请求的生成结果？
8. 是否改善每 GPU 小时的合理唯一 CIF 产出？
9. 是否能够形成独立于 C2 的算法贡献，还是只能作为工程优化？

本轮只研究调度，不研究 P96 Certificate Routing 和 Grouped Prefix Drift Constraint。

---

# 二、历史数据与代码恢复

首先恢复 P106 和历史 C2 运行环境。

## 2.1 P106

目录：

`experiments/P106_second_innovation_large_scale_search/`

重点读取：

- `reports/P106_final_decision.md`
- `reports/P106_generation_funnel_analysis.csv`
- `reports/P106_candidate_ranking.md`
- `reports/P106_top3_experiment_designs.md`
- `reports/P106_compute_budget.md`
- `reports/P106_mattergpt_bottleneck_analysis.md`

特别恢复：

- 历史90个批次。
- 49.7%行步统计的原始分母。
- 每个请求的开始和结束时间。
- 每个 Decode Iteration 的 Batch Size。
- 每个请求的 EOS 时间。
- 请求退出原因。
- GPU 实际计算时间。
- KV Cache 分配和释放记录。

不能直接把 P106 汇总的49.7%作为已确认的可节约 GPU 时间。

必须从原始日志重新计算。

## 2.2 C2 源码

恢复：

- C2 动态合法 Token Mask。
- Endpoint Reference。
- Closure Budget。
- EOS Reservation。
- 当前 Prefix 状态。
- 节点声明状态。
- 已完成请求的终止判定。
- 异常请求处理。
- KV Cache 管理。
- Batch Generation Loop。

输出完整的 C2 状态生命周期图。

## 2.3 当前推理引擎

恢复实际使用的：

- Transformer Backbone。
- K2 推理配置。
- Vocabulary Head。
- KV Cache。
- Attention Mask。
- Position IDs。
- Batch Manager。
- Request Queue。
- Token Sampler。
- EOS Handler。
- C2 State Manager。

必须从实际源码确认当前使用的是：

- 静态批处理。
- 动态批处理。
- Continuous Batching。
- Iteration-Level Scheduling。
- 或者混合实现。

不能仅凭项目名称推断调度方式。

## 2.4 P96

目录：

`experiments/P96_component_aware_backend_repair/`

只恢复冻结的重构后端和结构评价合同。

本轮不修改后端。

## 2.5 历史基线

优先恢复 P16、P81、P82、P83 中与 C2 吞吐和 K2 推理相关的记录。

必须区分：

- 模型计算时间。
- CPU 调度时间。
- C2 约束计算时间。
- KV Cache 管理时间。
- CIF 重构时间。
- 属性代理评价时间。

不能把端到端总时间全部归因于 Transformer 推理。

---

# 三、P107-A：49.7% 无效行步重新核查

这是第一道准入门。

必须重新计算 P106 的统计结果。

## A1. 定义

设：

- B：Batch 中的请求集合。
- \(T_i\)：请求 i 的终止时刻。
- \(T_B\)：当前静态 Batch 最后一个请求的终止时刻。

如果请求 i 在 \(T_i\) 已经 EOS 或进入终止状态，但之后仍然被放入模型计算 Batch，则对应的行步属于潜在无效计算。

定义：

\[
W_{\mathrm{row}}
=
\sum_i
\sum_{t>T_i}
\mathbf 1[\text{request }i\text{ 仍被执行}]
\]

实际执行行步：

\[
R_{\mathrm{total}}
=
\sum_t B_t
\]

无效行步比例：

\[
\rho_{\mathrm{waste}}
=
\frac{W_{\mathrm{row}}}{R_{\mathrm{total}}}
\]

同时报告：

\[
\rho_{\mathrm{active}}
=
1-\rho_{\mathrm{waste}}
\]

必须注意：

以上只是行步计算量统计。

它不等于 GPU 时间可以同比例下降。

## A2. 终止状态

分别统计：

- EOS_FINISHED。
- C2_TERMINATED。
- PARSE_FAILED。
- NUMERIC_FAILED。
- TIMEOUT。
- RUNTIME_ERROR。

只有真正终止的请求才能退出活动 Batch。

不能将临时无法生成某类 Token 的状态误判为终止。

## A3. 分阶段统计

分别统计：

- Prefill。
- Decode。
- C2 Mask。
- Sampling。
- KV Cache 更新。

重点关注 Decode。

如果 Prefill 已经完成，不应将其与后续无效 Decode 行步混为一谈。

## A4. 时间估计

建立：

1. 理论无效行步。
2. 实际 GPU 计算量。
3. 实际 Kernel 时间。
4. 调度开销。
5. Cache 管理开销。
6. 可节省 GPU 时间的估计区间。

如果无法从日志准确恢复 GPU 时间：

明确标记 NOT AVAILABLE。

不能用49.7%直接宣称可以提高49.7%的吞吐。

输出：

`reports/P107_row_waste_reaudit.md`

`reports/P107_historical_batch_timeline.csv`

---

# 四、P107-B：调度算法候选

本轮必须比较四种方法。

## B0：Original Static Batch

当前生产基线。

每个 Batch 中的请求按照原有逻辑执行。

已结束的请求如果仍然占用计算行，则保留原有行为。

不能为了让基线变差而人为增加无效计算。

## B1：Active Row Compaction

最简单的动态行压缩。

每次 Decode Iteration：

1. 检查所有请求状态。
2. 删除已经终止的请求行。
3. 对剩余活动请求进行连续索引压缩。
4. 同步重排 KV Cache。
5. 同步重排 Attention Mask。
6. 同步重排 Position IDs。
7. 同步重排 C2 状态。
8. 继续下一轮 Decode。

核心：

\[
B_t=\{i\mid request_i\text{ is active at }t\}
\]

只对活动请求执行模型计算。

这是基础工程对照，不得将其本身直接包装成新的算法创新。

## B2：Continuous Batching / Iteration-Level Scheduling

恢复并比较成熟调度方案。

重点研究：

- Continuous Batching。
- Iteration-Level Scheduling。
- Dynamic Request Admission。
- Active Sequence Compaction。
- KV Cache Reallocation。
- Request Queue Scheduling。

优先使用当前推理框架已有的成熟实现。

如果需要自行实现，必须与原始公开算法保持一致，并记录源码差异。

不能为了突出本项目方法而故意实现一个低效的成熟基线。

## B3：C2-Aware Active Row Scheduling

这是本轮真正的算法候选。

必须先恢复 P106 的具体设计。

如果 P106 已经给出完整调度算法，严格沿用其冻结设计。

如果 P106 只有概念，允许先进行数学设计，但必须与 B1、B2 明确区分。

研究如何利用每个请求的 C2 状态管理调度。

每个请求维护独立状态：

\[
S_i(t)=
\{
L_i(t),
C_i(t),
E_i(t),
N_i(t),
R_i(t)
\}
\]

其中：

- \(L_i(t)\)：当前已生成长度。
- \(C_i(t)\)：剩余闭合预算。
- \(E_i(t)\)：EOS Reservation 状态。
- \(N_i(t)\)：当前合法节点候选状态。
- \(R_i(t)\)：请求生命周期状态。

可以研究：

1. 根据当前闭合预算估计剩余计算需求。
2. 根据当前生成阶段选择合适的 Batch Admission 时机。
3. 根据历史实际长度统计估计剩余工作量。
4. 根据请求状态管理活动行。
5. 根据 Cache 占用动态分配 Batch Slot。
6. 根据请求等待时间提供公平性保障。

但必须遵守：

**C2 状态只能用于调度，不允许借调度之名改变模型预测概率或修改 C2 合法集合。**

不能使用未来 Token。

不能访问尚未生成的边事件。

不能通过预测 EOS 强制终止请求。

不能根据结构目标提前丢弃请求。

不能为了提高吞吐牺牲合理结构生成。

## B4：调度策略的独立性

必须明确：

- B1 是基础活动行压缩。
- B2 是成熟动态批调度。
- B3 是 C2 状态感知调度。

如果 B3 最终只是 B1 的简单实现，应如实定位为工程优化。

如果 B3 没有超过 B2，不得宣称形成独立调度算法。

输出：

`reports/P107_scheduler_algorithm_design.md`

---

# 五、P107-C：严格的请求状态和 KV Cache 正确性

这是工程准入的核心。

动态压缩最容易出现的问题是请求状态错位。

必须逐项验证。

## C1. Request ID 映射

每个请求拥有不可变的 Request ID。

Batch Row Index 只是动态位置。

不能把两者混为一谈。

每次压缩和重排后：

必须保持：

\[
RequestID_i
\leftrightarrow
KVCache_i
\leftrightarrow
C2State_i
\leftrightarrow
RNGState_i
\]

一致。

## C2. KV Cache

检查所有 Transformer Layer：

- Key Cache。
- Value Cache。
- Cache Position。
- Attention Mask。
- Position IDs。
- Padding 状态。
- Cache Length。

压缩行时，必须同步重排所有 Layer 的 Cache。

禁止只重排部分 Layer。

如果使用 Paged KV Cache：

必须正确更新 Block Table 和请求到 Cache Block 的映射。

## C3. C2 State

每个请求必须独立维护：

- 已声明节点。
- 当前端点角色。
- 合法候选集合。
- Closure Budget。
- EOS Reservation。
- 当前周期图状态。
- 已生成 Token 数。
- 终止状态。

不能让一个请求的节点引用状态进入另一个请求。

## C4. RNG

必须为每个 Request ID 建立独立随机数流。

推荐使用：

\[
RNG_i(t)=PRNG(seed_i,t)
\]

其中：

- \(seed_i\)：请求级采样 Seed。
- \(t\)：该请求自己的 Token 位置。

不能依赖 Batch Row Index 作为随机数流身份。

否则动态压缩和请求补入会改变其他请求的随机采样结果。

## C5. K2 推理一致性

如果当前生产推理使用 K2：

必须严格沿用原有推理 Head。

不能因为调度改变而使用辅助 MTP Head 读取未来 Token。

不能修改 K2 推理方式。

## C6. 终止处理

以下状态必须正确退出活动 Batch：

- EOS。
- C2 正常终止。
- 超时。
- 明确运行错误。
- 用户取消。

必须区分：

正常完成、约束终止和异常失败。

所有失败仍然进入正式请求统计分母。

---

# 六、P107-D：调度正确性测试

在 GPU 正式基准前，必须先完成 CPU 和 Mock 测试。

至少覆盖以下场景：

1. 所有请求同时 EOS。
2. 第一个请求提前 EOS。
3. 最后一个请求提前 EOS。
4. 多个请求在不同步数 EOS。
5. 请求在同一 Decode Iteration 同时终止。
6. 某个请求 C2 正常终止。
7. 某个请求运行超时。
8. 某个请求发生异常。
9. Batch 中只剩一个请求。
10. Batch 为空。
11. 动态补入新请求。
12. 多次连续压缩。
13. KV Cache 重排。
14. Position ID 连续性。
15. C2 状态重排。
16. RNG 独立性。
17. 请求取消。
18. 长短序列混合。
19. Closure Budget 接近耗尽。
20. EOS Reservation 临界状态。

## D1. 关键不变量

任何调度策略都必须满足：

- 每个请求只生成自己的 Token。
- 不同请求的 KV Cache 不串行。
- C2 状态不串行。
- 请求级 RNG 不串行。
- Position IDs 正确。
- EOS 不被重复执行。
- 已终止请求不会重新进入活动 Batch。
- 新请求不会继承旧请求状态。

## D2. 输出一致性

在固定 Request ID 和请求级 RNG 的条件下：

优先要求不同调度方法产生完全一致的 Token 序列。

同时比较：

- C2 Legal Mask。
- 每步有效候选集合。
- Token Logits。
- 最终采样 Token。
- EOS 位置。
- 序列长度。
- 最终周期图。

如果因 Batch Shape 改变导致数值差异：

必须单独定位。

不能直接将输出不一致解释为调度优化的正常结果。

需要分别报告：

1. 完全一致。
2. 数值微小差异但 Token 一致。
3. Token 不一致。
4. C2 状态不一致。
5. 结构结果不一致。

如果不能保持相同的生成语义：

不能将其描述为纯调度加速。

输出：

`reports/P107_scheduler_correctness.md`

---

# 七、P107-E：性能基准设计

这是本轮核心实验。

所有方法使用相同模型、相同请求、相同采样配置。

## E1. 实验臂

| 实验臂 | 方法 | 类型 |
|---|---|---|
| B0 | Original Static Batch | 生产基线 |
| B1 | Active Row Compaction | 工程优化 |
| B2 | Continuous Batching / Iteration-Level | 成熟方法 |
| B3 | C2-Aware Active Row Scheduling | 新算法候选 |

如果当前框架已经具备 B2：

优先复用真实实现。

不能重新发明一个性能更差的 B2。

## E2. 请求 Manifest

建立全新的 P107 请求清单。

建议先进行300条配对请求。

根据 P106 历史请求分布进行分层：

- 短序列。
- 中等长度。
- 长序列。
- 不同形成能条件。
- 不同结构复杂度。

每个请求记录：

- Request ID。
- 属性条件。
- Sampling Seed。
- 模型 Checkpoint SHA256。
- Temperature。
- Top-k。
- Top-p。
- 最大 Token。
- C2 配置。
- 预期工作负载类别。

所有方法必须使用完全相同的 Request Manifest。

不能根据正式测试结果重新选择请求。

## E3. 开发和测试隔离

建议：

- 60条开发请求。
- 240条独立正式请求。

开发集只用于调度策略的有限配置选择。

正式测试集在调度参数冻结后运行。

如果预算不足：

在正式测试前统一缩减所有方法的请求数。

不能只缩减某个实验臂。

## E4. 重复运行

每种方法：

- 预热运行。
- 至少3次正式计时重复。

运行顺序随机化。

尽量在同一 GPU 上依次比较，降低硬件差异和并行负载干扰。

如果服务器负载变化明显：

记录 GPU 利用率、显存占用和其他任务负载。

不能将共享 GPU 的外部负载差异解释成算法收益。

---

# 八、P107-F：核心评价指标

本轮不能只看生成速度。

必须同时衡量吞吐、延迟和最终结构产出。

## F1. 计算效率

记录：

1. Requests/s。
2. Generated Tokens/s。
3. Active Tokens/s。
4. Active Row Utilization。
5. Wasted Row Steps。
6. Padding Ratio。
7. Scheduler CPU Time。
8. GPU Kernel Time。
9. KV Cache Memory。
10. Peak GPU Memory。

## F2. 请求延迟

记录：

- Queue Waiting Time。
- Time To First Token。
- Prefill Latency。
- Decode Latency。
- End-to-End Latency。
- P50。
- P90。
- P95。
- P99。

不能只报告整体吞吐而忽略长请求的尾延迟。

## F3. 端到端生成效率

使用 P96 冻结后端。

统计：

\[
R_{\mathrm{valid}}
=
\frac{N_{\mathrm{reasonable,unique}}}
{T_{\mathrm{wall}}}
\]

\[
R_{\mathrm{novel}}
=
\frac{N_{\mathrm{reasonable,unique,novel}}}
{T_{\mathrm{wall}}}
\]

分别报告：

- 每分钟合理唯一 CIF。
- 每分钟库外合理唯一 CIF。
- 每 GPU 小时合理唯一 CIF。
- 每 GPU 小时库外合理唯一 CIF。

参数化结构族不计入唯一 CIF。

欠定结构不能通过任意指定相对平移变成唯一 CIF。

## F4. 生成质量一致性

如果不同调度方法输出完全相同：

只需对一份相同输出执行一次 P96 完整评价。

如果输出存在差异：

必须分别执行 P96 评价。

所有失败请求保留在分母。

## F5. 代理评价

本轮不要求重新训练或评价 ALIGNN/P0。

如果输出完全一致，直接沿用已有对应模型结果，但必须核对请求和结构身份。

如果输出不同且无法恢复对应代理结果：

标记 NOT AVAILABLE。

不能将推理加速实验扩展成未经预算规划的属性评价实验。

---

# 九、P107-G：算法创新性判定

这是本轮最重要的学术问题。

Active Row Compaction 和 Continuous Batching 都是成熟技术。

因此：

**实现动态删除已经结束的请求，不足以构成新的 Transformer 算法创新。**

必须证明 B3 的 C2-aware 调度具有超出成熟方法的独立机制。

## G1. 必须比较的内容

分析 B3 是否利用了：

- 每个请求的 Closure Budget。
- 当前端点角色。
- 动态合法候选数量。
- 请求生命周期。
- 剩余计算量估计。
- 请求级 Cache 占用。
- 当前 C2 状态。

必须明确哪些信息真正进入调度决策。

如果只使用 EOS 状态移除已结束行：

归类为 Active Row Compaction。

如果只使用标准请求队列补入新请求：

归类为 Continuous Batching。

如果使用 C2 状态形成了不同于成熟方法的调度优先级或资源分配策略：

才允许进一步讨论算法独立性。

## G2. 主要比较

重点比较：

- B3 vs B1。
- B3 vs B2。

如果 B3 只优于 B0，但不能优于 B2：

不能宣称新的调度算法具有优势。

## G3. 论文贡献定位

最终必须明确区分：

| 结果 | 学术定位 |
|---|---|
| 减少 Padding | 工程优化 |
| 动态移除 EOS 行 | 成熟调度技术应用 |
| Continuous Batching | 已有调度方法迁移 |
| C2 状态感知的独立调度策略 | 潜在算法贡献 |
| 等预算下优于成熟方法 | 进一步创新证据 |

不能因为吞吐提高就自动称为 Transformer 架构创新。

输出：

`reports/P107_algorithmic_novelty_assessment.md`

---

# 十、P107-H：预先冻结的决策标准

## GO：工程优化通过

满足：

1. 正确性测试全部通过。
2. 请求输出合同保持。
3. 无跨请求状态污染。
4. 无 C2 不一致。
5. 实际 GPU 时间减少。
6. 吞吐提升能够跨重复运行复现。
7. 长请求 P95 延迟没有不可接受的恶化。

允许将其集成到 MatterGPT 推理系统。

但不自动升级为论文第二创新点。

## CONDITIONAL GO：算法候选通过

除了上述条件，还必须：

1. B3 超过 B1。
2. B3 超过成熟 B2。
3. 三次正式运行方向一致。
4. 改善不是共享 GPU 负载差异造成。
5. 改善来自明确的 C2-aware 调度机制。
6. 单位计算的合理唯一结构产出提高。

允许开展一次更大规模独立复验。

## STOP

出现：

- 只有行步数下降，没有实际 GPU 时间收益。
- B1 与 B2 已经获得相同收益。
- B3 无法超过成熟调度基线。
- 调度开销抵消了计算节省。
- 生成语义不一致。
- 长请求尾延迟明显恶化。

停止新算法路线。

如果 B1/B2 有效，可以保留为工程优化。

## BLOCKED

出现：

- 原始日志不足以恢复。
- 当前推理框架无法安全压缩 KV Cache。
- 请求级 RNG 无法隔离。
- GPU 预算不足。
- 无法建立公平对照。

标记 BLOCKED。

不得将部分测试包装为完整成功。

---

# 十一、P107-I：资源预算

服务器：

`compute-2`

优先 GPU：

0、6。

采用共享模式。

不独占 GPU。

不终止其他任务。

不修改其他任务配置。

总 GPU 预算上限：

**1.5 GPU·h。**

建议预算：

| 阶段 | GPU预算 |
|---|---:|
| CPU 日志恢复和算法审计 | 0 |
| CPU/Mock 正确性测试 | 0 |
| GPU 工程冒烟 | 0.1 |
| 四种调度方法配对测试 | 0.9 |
| 重复计时和异常复核 | 0.3 |
| 预留 | 0.2 |
| 合计 | 1.5 |

正式 GPU 基准前必须估算耗时。

如果300条请求的预计运行成本超过预算：

在正式 Request Manifest 冻结之前，统一缩减全部实验臂的请求数。

不能只缩减某个方法。

优先在同一块 GPU 上顺序运行所有调度方法。

不要同时使用两张卡分别运行不同算法，然后直接比较时间。

启动前检查：

```bash
hostname
nvidia-smi
nvidia-smi -L
nvidia-smi pmon -c 1
lscpu
free -h
df -h
```

每次实验记录：

- GPU UUID。
- GPU 温度。
- GPU 利用率。
- 显存占用。
- 外部进程负载。
- GPU 时间。
- CPU 时间。

---

# 十二、P107-J：交付目录

新建：

`experiments/P107_c2_aware_active_row_scheduling/`

历史 P14—P106 全部只读。

建议目录：

```text
P107_c2_aware_active_row_scheduling/
├── manifests/
│   ├── P107_checkpoint_manifest.csv
│   ├── P107_request_manifest.csv
│   └── P107_scheduler_manifest.csv
├── src/
│   ├── request_state_manager.py
│   ├── active_row_compaction.py
│   ├── continuous_batching.py
│   ├── c2_aware_scheduler.py
│   ├── kv_cache_compaction.py
│   └── benchmark.py
├── reports/
│   ├── P107_row_waste_reaudit.md
│   ├── P107_scheduler_algorithm_design.md
│   ├── P107_scheduler_correctness.md
│   ├── P107_protocol.md
│   ├── P107_generation_results.md
│   ├── P107_throughput_analysis.md
│   ├── P107_latency_analysis.md
│   ├── P107_c2_semantic_equivalence.md
│   ├── P107_compute_efficiency.md
│   ├── P107_algorithmic_novelty_assessment.md
│   ├── P107_final_decision.md
│   └── P107_next_stage_recommendation.md
├── logs/
├── generated/
├── cif/
├── figures/
└── SHA256SUMS
```

核心 CSV：

- `P107_historical_batch_timeline.csv`
- `P107_scheduler_comparison.csv`
- `P107_per_request_latency.csv`
- `P107_per_iteration_metrics.csv`
- `P107_gpu_resource_ledger.csv`
- `P107_output_equivalence.csv`
- `P107_structural_output_summary.csv`

保存：

- 原始 Checkpoint SHA256。
- Tokenizer SHA256。
- C2 配置。
- KV Cache 配置。
- RNG 配置。
- Request Manifest。
- Scheduler 配置。
- 原始日志。
- GPU 账本。
- CPU 账本。
- SHA256SUMS。

---

# 十三、最终必须提供的结果表

## 表一：49.7% 行步重新核查

| 指标 | P106 原值 | P107 复核 |
|---|---:|---:|
| 历史批次 | 90 | |
| 总执行行步 | | |
| 无效行步 | | |
| 无效行步比例 | 49.7% | |
| 可节省 GPU 时间 | 未知 | |
| 实际节省 GPU 时间 | 未知 | |

## 表二：调度方法对比

| 方法 | Wasted Row Steps | GPU Time | Requests/s | Tokens/s | GPU Utilization |
|---|---:|---:|---:|---:|---:|
| Static Batch | | | | | |
| Active Row Compaction | | | | | |
| Continuous Batching | | | | | |
| C2-Aware Scheduling | | | | | |

## 表三：延迟和内存

| 方法 | TTFT | P50 Latency | P95 Latency | Peak KV Memory | Scheduler Overhead |
|---|---:|---:|---:|---:|---:|
| Static Batch | | | | | |
| Active Row | | | | | |
| Continuous Batching | | | | | |
| C2-Aware | | | | | |

## 表四：端到端有效产出

| 方法 | 合理唯一 CIF | 库外合理唯一 CIF | CIF/min | 库外 CIF/min |
|---|---:|---:|---:|---:|
| Static Batch | | | | |
| Active Row | | | | |
| Continuous Batching | | | | |
| C2-Aware | | | | |

## 表五：输出合同

| 检查项 | Static | Active Row | Continuous | C2-Aware |
|---|---|---|---|---|
| Token 一致性 | | | | |
| C2 Mask 一致性 | | | | |
| EOS 一致性 | | | | |
| KV Cache 一致性 | | | | |
| Request ID 映射 | | | | |
| 结构结果一致性 | | | | |

---

# 十四、最终必须回答的20个问题

1. P106 的49.7%无效行步是否能够从原始日志复现？
2. 原统计的分母和计算口径是否正确？
3. 这些无效行步实际消耗多少 GPU 时间？
4. 当前静态 Batch 是否已经实现部分活动行跳过？
5. Active Row Compaction 能否真正减少模型计算？
6. KV Cache 压缩的额外开销是多少？
7. Continuous Batching 是否已经解决大部分问题？
8. Iteration-Level Scheduling 是否优于静态 Batch？
9. C2 状态是否能提供成熟调度方法没有使用的信息？
10. C2-Aware Scheduler 的具体调度公式是什么？
11. C2-Aware 是否优于 Active Row Compaction？
12. C2-Aware 是否优于成熟 Continuous Batching？
13. 是否保持每个请求的独立 RNG？
14. 是否保持完全一致的 C2 输出合同？
15. 是否存在 KV Cache 或 Request State 错位？
16. 吞吐提升是否转化为合理唯一 CIF/min 提升？
17. P95 请求延迟是否恶化？
18. 是否提高每 GPU 小时的有效结构产出？
19. 是否存在独立于已有调度算法的新机制？
20. 应该进入 P108 继续研究，还是将结果仅作为工程优化？

---

# 十五、研究纪律

- 不修改 P106 最终裁决。
- 不修改 C2。
- 不修改 K2。
- 不修改 PRA。
- 不修改 Transformer Backbone。
- 不修改 Tokenizer。
- 不修改 Checkpoint。
- 不修改 Temperature。
- 不修改 Top-k。
- 不修改 Top-p。
- 不修改最大 Token 数。
- 不修改 EOS 规则。
- 不修改 Closure Budget。
- 不修改合法 Token 集合。
- 不修改 P96 后端。
- 不使用未来 Token。
- 不使用未来 C2 状态。
- 不通过调度提前终止请求。
- 不将49.7%行步直接解释为49.7% GPU 提速。
- 不将 Active Row Compaction 重新命名为原创算法。
- 不将共享 GPU 负载变化解释为算法收益。
- 不将请求级统计冒充独立训练 Seed。
- 不删除失败请求。
- 不修改正式 Request Manifest。
- 不超过1.5 GPU·h。
- 不独占 GPU。
- 不终止其他任务。
- 保留全部阴性结果。

---

# 十六、开始执行

现在正式启动 P107。

服务器：

`compute-2`

GPU：

0、6。

共享模式。

GPU 总预算：

**1.5 GPU·h。**

### 第一阶段：CPU 历史审计

1. 恢复 P106 的90个批次。
2. 复算49.7%行步。
3. 还原请求生命周期。
4. 分析 GPU 实际计算时间。
5. 检查当前推理引擎。
6. 恢复 C2 状态管理。
7. 恢复 KV Cache 实现。
8. 核查成熟调度方法。

### 第二阶段：调度算法设计

1. 建立 Active Row Compaction。
2. 恢复成熟 Continuous Batching。
3. 研究 Iteration-Level Scheduling。
4. 恢复 P106 的 C2-Aware 候选。
5. 明确 C2-aware 的独立调度策略。
6. 建立复杂度和计算成本估算。

### 第三阶段：CPU/Mock 正确性测试

1. 请求状态测试。
2. KV Cache 重排测试。
3. RNG 隔离测试。
4. C2 状态隔离测试。
5. EOS 测试。
6. 异常退出测试。
7. 动态请求补入测试。
8. 输出一致性测试。

如果出现任何跨请求状态污染：

立即停止 GPU 测试。

### 第四阶段：GPU 小规模验证

只有前三阶段通过后：

1. 冻结 Checkpoint。
2. 冻结 C2。
3. 冻结请求 Manifest。
4. 运行 Static Batch。
5. 运行 Active Row。
6. 运行 Continuous Batching。
7. 运行 C2-Aware。
8. 每种方法至少三次正式计时。
9. 记录 GPU、CPU、KV Cache 和延迟指标。

### 第五阶段：端到端评价

1. 检查输出一致性。
2. 检查 C2 合法性。
3. 使用 P96 后端评价结构。
4. 计算合理唯一 CIF/min。
5. 计算库外合理唯一 CIF/min。
6. 分析实际吞吐收益。
7. 分析尾延迟。

### 第六阶段：最终裁决

必须明确区分：

- 行步减少。
- GPU 时间减少。
- Requests/s 提高。
- Tokens/s 提高。
- CIF/min 提高。
- 库外合理唯一 CIF/min 提高。

如果只有行步减少：

不能宣称吞吐优化成功。

如果 B1/B2 已经取得全部收益：

可以保留工程优化，但停止新算法开发。

如果 B3 无法超过成熟调度：

STOP 新算法路线。

如果 B3 在等预算、等输出合同下稳定超过 B1 和 B2：

CONDITIONAL GO，进入 P108 独立复验。

**本轮最终目标：不是证明动态批处理有用，而是证明针对 C2 的请求状态、约束状态和 KV Cache 生命周期，是否存在一种比成熟动态批调度更有效的调度机制。**