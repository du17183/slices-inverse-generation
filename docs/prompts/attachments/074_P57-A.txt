# P57-A：GA-SRM 生产级内核与增量缓存验证
# Grammar-Addressed SSM Residual Memory
# Production Kernel and Incremental Cache Validation

## 一、研究目标

项目：

`@PROJECT_ROOT@`

毕业论文：

《基于深度学习的材料逆向生成》

第二核心算法候选：

**GA-SRM：Grammar-Addressed SSM Residual Memory**

中文：语法寻址的 SSM 残差记忆。

本阶段只验证生产接入，不进行完整模型训练。

核心问题：

能否在现有 MatterGPT 自回归生成框架中，引入 SSM 状态与语法寻址的节点残差记忆，使模型在生成边端点时能够显式访问已经声明的历史节点？

本阶段必须验证：

1. SSM 核心计算能够在 H20 上正确执行。
2. 已声明节点可以正确写入 Node Memory。
3. 端点预测位置能够访问正确的历史节点。
4. 未声明节点无法被读取。
5. SSM 增量状态与完整 Prefix 计算一致。
6. Node Memory 增量更新与完整 Prefix 重建一致。
7. C2 分支采样时能够正确保存、复制和回滚缓存。
8. 不同请求之间不存在缓存污染。
9. 关闭 GA-SRM 时，原始 MatterGPT logits 保持逐位一致。
10. 新模块的显存、延迟和吞吐开销可以接受。

本阶段通过后，才允许申请 P57-B 单 Seed GPU Pilot。

**本阶段不训练 MatterGPT，不修改模型权重，不进行新结构生成。**

---

# 二、历史研究依据

首先读取 P56 完整交付：

`experiments/P56_innovation_discovery/`

重点文件：

- `README.md`
- `reports/P56_decision.md`
- `reports/P56_candidate_ranking.md`
- `reports/P56_P57_execution_plan.md`
- 语法寻址 SSM 残差记忆架构设计。
- Node Memory 数据结构。
- SSM 残差计算方案。
- 因果性测试。
- 历史前缀测试。
- 参数量与计算量估算。
- 文献和源码审计。

特别核查：

P56 首选方案的真实架构是什么。

不能仅根据历史对话中的示意图重新设计。

必须以 P56 实际冻结的数学定义、源码和架构文件为准。

如果 P56 的架构描述不完整，先补充接口设计，不允许擅自改变核心机制。

## 2.1 历史依据

P56 已确认：

- 留出集21.19%的端点引用跨度超过128 Token。
- GA-SRM 在预测边端点时能够直接读取已声明节点记忆。
- 三个历史前缀上，关闭模块后原模型 logits 逐位一致。
- 开启模块后通过初步因果检查。
- 长距离引用预测准确率尚未验证。
- C0/C2 生成收益尚未验证。

P56 判定：

CONDITIONAL GO。

本轮只验证生产接入。

## 2.2 历史机制去重

必须继续区分：

- P18 Graph Bias。
- P35 Pointer Head。
- P49 Sequential MTP。
- P53/P54 Periodic Graph Relation Prediction。
- P56 GA-SRM。

GA-SRM 不应该替换原始词表分类 Head。

它的核心应是：

**在 SSM 序列状态之外，保留可通过语法状态访问的历史节点表示，并将检索结果作为残差信息注入模型。**

如果实际 P56 实现不符合这个机制，先报告差异，不要自行修改历史结论。

---

# 三、P57-A1：实际模型与接口审计

首先审计 MatterGPT 和 GA-SRM 的代码。

重点确认：

1. MatterGPT Backbone。
2. 原始 Token Embedding。
3. 原始 LM Head。
4. 原始 Property Conditioning。
5. 原始 Causal Attention。
6. C2 Parser。
7. SLICES 节点声明事件。
8. SLICES 边端点事件。
9. SSM State 更新。
10. Node Memory 写入与读取。

必须读取：

- P30 C2 Parser 源码。
- P35 Pointer Head 源码。
- P56 GA-SRM 架构实现。
- P56 原始测试代码。
- MatterGPT 原始模型实现。
- 当前训练环境和依赖版本。

## A1. 明确节点记忆写入时机

必须根据官方 SLICES Parser 确定：

一个节点在什么 Token 或事件完成后，才算正式声明。

不能在节点声明尚未完成时提前写入。

建议逻辑：

```text
Token Stream
     |
     v
Incremental Parser
     |
     v
Node Declaration Completed?
     |
     +---- No ----> Do Not Write
     |
     +---- Yes ---> Write Node Memory
```

节点记忆至少包含：

- Node ID。
- Node Hidden Representation。
- Declaration Position。
- Node Element Information（仅使用已生成信息）。
- Validity Flag。
- Memory Version。

具体字段以 P56 实际方案为基础。

不得使用未来 Token 或最终 CIF 生成当前节点记忆。

## A2. 明确读取时机

重点验证：

当 Parser 当前预测角色为 U 或 V 时，GA-SRM 能够读取已经声明的合法节点记忆。

例如：

```text
Node 0
Node 1
Node 2
...
Node 20
...
Edge 0-20
```

模型需要访问 Node 0 和 Node 20 的历史表示。

读取规则必须遵守：

- 只能访问已声明节点。
- 只能访问当前 Parser 允许引用的节点。
- 不能访问未来节点。
- 不能使用真实目标端点 ID 作为查询输入。
- 不能通过训练标签直接选择正确记忆槽位。
- 不能让未声明节点进入 Retrieval Candidate。

注意：

C2 的合法集合和 GA-SRM 的历史记忆访问是两个不同机制。

C2 决定哪些 Token 合法。

GA-SRM 提供历史节点表示。

不能把 C2 Mask 本身当作 GA-SRM 的算法收益。

输出：

`reports/P57A_interface_audit.md`

`reports/P57A_node_memory_protocol.md`

---

# 四、P57-A2：GA-SRM 核心模块实现

优先复用 P56 已实现的代码。

不要重新设计一个不同的算法。

如果 P56 只有设计文档而没有可用代码，则依据冻结的架构设计实现最小版本。

## A2.1 SSM 模块

采用 P56 已经确定的 SSM 架构。

优先核查 Mamba-2 相关实现：

https://github.com/state-spaces/mamba

需要检查：

- 输入维度。
- Hidden Dimension。
- State Dimension。
- Head Dimension。
- Expansion。
- Normalization。
- Residual Connection。
- Causal Conv。
- SSM State。
- Inference Cache。
- Incremental Step API。

不能只验证训练模式下的整段 Forward。

本轮重点是推理阶段的单 Token 增量更新。

## A2.2 Node Memory

Node Memory 应提供：

```python
class NodeMemory:
    def write(self, node_id, hidden_state, metadata):
        ...

    def read(self, node_ids):
        ...

    def snapshot(self):
        ...

    def restore(self, snapshot):
        ...

    def clone(self):
        ...

    def reset(self):
        ...
```

以上是接口要求，不要求使用相同类名。

必须支持：

- 节点声明写入。
- 指定节点读取。
- 多节点批量读取。
- 快照。
- 回滚。
- 独立复制。
- 请求重置。
- 有效节点 Mask。

Memory Slot 必须能够明确映射到当前 Prefix 已声明的 Node ID。

不允许使用未来节点预分配有效记忆。

如果内部采用固定最大槽位，未声明槽位必须始终被 Mask。

## A2.3 Grammar-addressed Retrieval

检索必须根据当前 Parser State 决定。

候选逻辑：

```text
Current Hidden State
        |
        v
Current Parser Role
        |
        v
Declared Node IDs
        |
        v
Node Memory Retrieval
        |
        v
Retrieved Node Representation
        |
        v
Residual Fusion
```

必须确认：

- U/V 预测阶段才启用相应检索。
- 普通 Token 位置是否关闭检索，按 P56 原始设计执行。
- 查询不依赖真实目标节点。
- 检索范围不包含未来节点。
- 不同请求的 Memory 不共享状态。

## A2.4 Residual Fusion

按照 P56 冻结公式执行。

如果采用：

\[
h'_t=h_t+\alpha_t m_t
\]

其中：

- \(h_t\)：原始 SSM 表示。
- \(m_t\)：检索得到的节点记忆。
- \(\alpha_t\)：残差门控。

必须确认 P56 实际使用的门控方式。

不能在本阶段增加新的 Gate 网络或调整门控机制。

关闭 GA-SRM 时：

\[
\alpha_t=0
\]

原始输出必须与基线一致。

输出：

`reports/P57A_architecture_implementation.md`

`reports/P57A_module_unit_tests.md`

---

# 五、P57-A3：关闭模块时原模型完全兼容

这是第一道硬门槛。

使用同一个 MatterGPT Checkpoint。

比较：

- Original MatterGPT。
- MatterGPT + GA-SRM，模块关闭。

测试多个真实 Prefix。

至少包括：

- 普通节点声明。
- 第一端点 U。
- 第二端点 V。
- 周期标签。
- EOS。
- 长距离节点引用。
- 不完整边记录。
- 合法闭合前缀。

检查：

1. Hidden State。
2. LM Head Logits。
3. Next Token Probabilities。
4. Top-k 候选。
5. Top-p 候选。
6. 原始 C2 Legal Mask。

如果架构设计允许逐位一致，必须做到：

```python
torch.equal(
    original_logits,
    disabled_module_logits
)
```

如果因不同 Kernel 或数据类型导致有限精度差异：

必须区分：

- 同 Kernel 下的逐位一致性。
- 跨 Kernel 的数值一致性。

报告最大绝对误差、相对误差和概率分布差异。

不能把跨 Kernel 的浮点舍入差异误判为模型机制变化。

如果关闭模块仍然改变原模型 logits，停止后续测试，先修复。

输出：

`reports/P57A_baseline_identity.md`

---

# 六、P57-A4：Node Memory 写入与读取正确性

使用 P46 历史真实前缀。

优先覆盖：

- 不同晶体。
- 不同节点数量。
- 不同边数量。
- 不同序列长度。
- 不同引用跨度。
- 不同晶系。
- 不同元素组成。

## A4.1 写入正确性

逐条验证：

- 节点未完整声明前不写入。
- 节点完整声明后只写入一次。
- Node ID 映射正确。
- Hidden State 来源正确。
- 不会误将 Token Position 当成 Node ID。
- 不会发生槽位覆盖。
- 不会发生重复节点写入。
- Parser 回滚后新增节点同步删除。

## A4.2 读取正确性

验证：

- 查询指定 Node ID 能返回对应表示。
- 多个 Node ID 批量读取顺序正确。
- 未声明节点无法读取。
- 无效槽位无法读取。
- 不同节点不会返回相同槽位。
- 节点重新编号时 Memory Mapping 正确。
- 长距离引用能够准确访问对应节点。

## A4.3 引用距离分层

根据 P56 真实分布建立：

- 0–32 Token。
- 33–64 Token。
- 65–128 Token。
- 129–256 Token。
- 256 Token 以上。

如果历史分布不支持某个区间，明确标记。

每个区间统计：

- 样本数量。
- 有效节点数量。
- Memory Read 成功率。
- Node ID 对齐准确率。
- 读取延迟。

这里测试的是记忆访问正确性，不是端点预测准确率。

本轮没有训练后的 GA-SRM 权重，因此不能声称已经提高长距离预测准确率。

输出：

`reports/P57A_memory_read_write_audit.md`

`reports/P57A_reference_distance_coverage.md`

---

# 七、P57-A5：增量 SSM Cache 与完整 Prefix 等价性

这是第二道硬门槛。

对同一条 Token 序列，比较两种计算方式。

## A5.1 Full Prefix

一次性输入完整 Prefix：

\[
h_t^{full}
=
F(S_{\leq t})
\]

## A5.2 Incremental Cache

逐 Token 输入：

\[
h_t^{inc}
=
F(s_t,Cache_{t-1})
\]

检查：

\[
h_t^{full}
\approx
h_t^{inc}
\]

分别验证：

- SSM State。
- Causal Conv State。
- Node Memory。
- Retrieved Node Features。
- Residual Output。
- LM Head Logits。

必须覆盖不同序列长度。

重点：

- 32 Token。
- 64 Token。
- 128 Token。
- 256 Token。
- 512 Token。
- 历史最长真实 Prefix。

不能只使用随机生成的短序列。

## A5.3 不同计算模式

分别测试：

- FP32 Reference。
- BF16 Kernel。
- FP16 Kernel（如果实际部署使用）。
- CUDA Kernel。

冻结模型处于 eval 模式。

关闭 Dropout。

数值容差必须根据实际数据类型和 Kernel 确定。

不能通过无限放宽误差门槛让测试通过。

## A5.4 增量更新一致性

在每一个节点声明和边事件后，比较：

- Full Prefix 重建的 Node Memory。
- Incremental Node Memory。

检查节点数量、Node ID、Hidden Representation 和 Memory Version。

输出：

`reports/P57A_ssm_cache_equivalence.md`

`reports/P57A_memory_incremental_equivalence.md`

---

# 八、P57-A6：C2 分支复制与回滚

这是本阶段最重要的生产接入测试。

C2 会在生成过程中执行采样、分支和状态恢复。

GA-SRM 必须保证所有缓存与 Parser 状态同步。

## A6.1 完整缓存快照

一次完整快照至少包含：

- SSM State。
- Causal Conv State。
- Node Memory。
- Node ID Mapping。
- Node Validity Mask。
- Memory Version。
- Parser State。
- Token Position。
- EOS State。
- 当前请求 ID。

不能只保存 SSM State，而遗漏 Node Memory。

## A6.2 分支测试

从同一 Prefix 创建两个分支：

```text
                 Shared Prefix
                       |
                Snapshot Cache
                       |
              +--------+--------+
              |                 |
              v                 v
          Branch A          Branch B
              |                 |
          Declare X         Declare Y
              |                 |
          Write Memory      Write Memory
              |                 |
          Continue          Continue
              |                 |
          Rollback          Rollback
              +--------+--------+
                       |
                 Restore Prefix
```

验证：

- Branch A 不影响 Branch B。
- Branch B 不影响 Branch A。
- 两个分支不会共享可变 Memory Buffer。
- 回滚后新增节点全部撤销。
- SSM State 与 Node Memory 同时恢复。
- Parser State 与 Memory Version 同步。
- 恢复后的 logits 与原 Prefix 计算一致。

## A6.3 嵌套回滚

测试：

- 一层分支。
- 两层分支。
- 多次连续回滚。
- 回滚后重新生成。
- 分支中出现 EOS。
- 分支中出现不完整边。
- 分支中出现非法 Token。

## A6.4 EOS 与请求重置

测试：

- 合法 EOS。
- 非法 EOS。
- EOS 后 Token。
- 请求完成后 Memory 清空。
- 新请求开始时没有上一请求残留。

## A6.5 批量请求隔离

同一 Batch 内不同请求：

- 节点数量不同。
- 序列长度不同。
- 晶系不同。
- Prefix 不同。
- 生成进度不同。

验证：

任何请求都不能读取其他请求的 Node Memory。

输出：

`reports/P57A_c2_branch_rollback.md`

`reports/P57A_batch_isolation.md`

`reports/P57A_eos_reset_audit.md`

---

# 九、P57-A7：H20 真实 Kernel Benchmark

只有 CPU 正确性测试通过后，才启动 GPU Kernel 测试。

本阶段不进行模型训练。

不生成新结构。

只运行 GA-SRM 的真实前向、增量缓存、Node Memory Retrieval 和融合计算。

## A7.1 GPU 资源

服务器：

`compute-2`

指定物理 GPU：

**GPU 0、GPU 5。**

允许与其他任务共享。

不要求独占。

不得终止其他任务。

不得修改其他任务配置。

启动前：

```bash
nvidia-smi
nvidia-smi -L
nvidia-smi pmon -c 1
lscpu
free -h
df -h
```

确认物理 GPU 0 和5的实时使用情况。

如果资源紧张：

优先使用其中一张空闲程度更高的指定 GPU。

不需要为了同时使用两张卡而制造额外资源竞争。

物理 GPU 映射：

```bash
CUDA_VISIBLE_DEVICES=0,5
```

进程内通常：

- cuda:0 对应物理 GPU 0。
- cuda:1 对应物理 GPU 5。

必须记录真实映射。

## A7.2 Kernel 测试矩阵

比较：

1. 原始 MatterGPT。
2. 原始 SSM。
3. SSM + Node Memory。
4. SSM + Grammar-addressed Retrieval。
5. 完整 GA-SRM。

分别测量：

- Prefill。
- Single Token Decode。
- Incremental Memory Write。
- Memory Retrieval。
- Residual Fusion。
- Cache Snapshot。
- Cache Restore。
- C2 Branch Rollback。

## A7.3 序列长度

测试：

- 32 Token。
- 64 Token。
- 128 Token。
- 256 Token。
- 512 Token。
- 历史最长真实 Prefix。

同时测试：

- 0 个节点记忆。
- 8 个节点记忆。
- 16 个节点记忆。
- 32 个节点记忆。
- 实际最大节点数量。

具体规模依据历史数据分布确定。

## A7.4 Benchmark 指标

必须报告：

- Latency。
- P50/P95/P99。
- Tokens/s。
- Memory Read Latency。
- Memory Write Latency。
- Cache Snapshot Latency。
- Cache Restore Latency。
- Peak GPU Memory。
- Temporary Memory。
- Cache Memory。
- CUDA Kernel Launch 数量。
- Kernel Compilation 时间。
- Warm-up 时间。
- 实际计算精度。

所有结果至少重复30轮。

预热轮次单独报告。

不能将 Kernel 编译时间混入稳态延迟，也不能完全忽略冷启动成本。

## A7.5 与原始 Transformer 对照

重点比较：

GA-SRM 是否增加了：

- 单 Token 推理延迟。
- 每个请求的显存。
- 分支回滚开销。
- 长距离引用位置的额外读取开销。

本阶段不要求 GA-SRM 比原始 Transformer 更快。

但必须证明增加的计算开销合理。

输出：

`reports/P57A_h20_kernel_benchmark.md`

`reports/P57A_latency_analysis.md`

`reports/P57A_memory_cost.md`

---

# 十、P57-A8：因果性和未来信息泄漏

必须重新进行完整因果性审计。

## A8.1 后缀扰动

固定：

\[
S_{\leq t}
\]

改变：

\[
S_{>t}
\]

比较：

- Parser State。
- Node Memory。
- SSM State。
- Retrieval Candidate。
- Retrieval Output。
- Residual Output。
- LM Head Logits。

所有当前输入相关状态必须保持一致。

## A8.2 节点未来扰动

构造两个具有相同当前 Prefix 的不同后缀：

- 后缀 A 将来引用节点0。
- 后缀 B 将来引用节点1。

在当前端点预测之前：

Node Memory 和 Retrieval 输入必须一致。

不能因为知道后缀将来引用哪个节点，就提前读取那个节点。

## A8.3 节点未声明测试

对于尚未声明的节点：

- Memory Slot 必须无效。
- Retrieval 不得访问。
- 即使内部存在预分配空间，也不能返回有效表示。

## A8.4 真实目标泄漏

确认：

- 目标 U 没有进入 Retrieval Query。
- 目标 V 没有进入 Retrieval Query。
- 未来周期标签没有进入 Memory。
- 完整 CIF 没有进入当前模型输入。
- 未来节点数量没有进入当前 Parser State。

所有测试必须保存原始输入和输出。

输出：

`reports/P57A_causal_information_audit.md`

---

# 十一、P57-A9：参数量与资源开销

本阶段不训练。

但必须准确统计：

- SSM 参数量。
- Node Memory 参数量。
- Retrieval Projection 参数量。
- Residual Fusion 参数量。
- 新增可训练参数总量。
- 原始 MatterGPT 参数量。
- 总参数量。

分别报告：

- Trainable Parameters。
- Non-trainable Parameters。
- Cache Memory。
- Persistent Memory。
- Temporary Memory。

估算不同节点数量下的 Memory 成本。

不能只报告新增模型参数，而忽略每个请求持续保存的 Node Memory。

还必须估算：

- Batch Size 1。
- Batch Size 8。
- Batch Size 16。
- Batch Size 32。

实际 GPU 运行时不强制使用全部 Batch Size。

只测试资源允许的配置。

输出：

`reports/P57A_parameter_accounting.md`

`reports/P57A_memory_scaling.md`

---

# 十二、P57-A10：GO / STOP 判定

本阶段的 GO 只代表允许进入 P57-B 单 Seed Pilot。

不代表算法创新已经成立。

## GO

必须同时满足：

1. CPU 正确性测试通过。
2. H20 Kernel 正确运行。
3. 关闭模块时原模型 logits 保持一致。
4. 节点写入正确。
5. 节点读取正确。
6. 未声明节点不可读取。
7. 增量 SSM Cache 与完整 Prefix 一致。
8. Node Memory 增量更新与完整重建一致。
9. C2 分支回滚正确。
10. 批量请求无状态串扰。
11. 因果性测试通过。
12. 显存开销合理。
13. 推理延迟开销可接受。
14. 不需要修改 C2 原始规则。

## CONDITIONAL GO

如果：

- 基础 SSM 和 Node Memory 正确。
- 因果性通过。
- 但某些分支回滚或 Kernel 优化尚未完成。

只允许修复工程问题并重新验证。

不允许启动完整训练。

## STOP

出现以下任一问题：

- 未来信息泄漏。
- Node ID 映射错误。
- 记忆读取错误。
- 增量缓存与完整 Prefix 不一致。
- C2 回滚后出现状态污染。
- 不同请求共享记忆。
- 关闭模块无法恢复原模型输出。
- GPU Kernel 无法稳定执行。
- 显存或推理开销不可接受。

必须停止当前实现。

不得通过放宽数值门槛强行 GO。

---

# 十三、P57-A11：下一阶段 P57-B 训练预案

只有 P57-A 通过后才准备单 Seed GPU Pilot。

候选对照：

| 编号 | 方法 | 目的 |
|---|---|---|
| A0 | Transformer + K2 | 原始强基线 |
| A1 | SSM + K2 | 纯 SSM 对照 |
| A2 | SSM + 普通残差记忆 + K2 | 排除单纯增加记忆的收益 |
| A3 | SSM + GA-SRM + K2 | 核心候选 |
| A4 | SSM + GA-SRM，关闭 Retrieval | 检验寻址贡献 |

另保留：

- P46 标准 K=2。
- P48 W3。

如果历史权重与本轮训练口径一致，可以复用。

否则重新训练匹配对照。

## B1. 主要指标

- 全部端点 Top-1。
- 长距离端点 Top-1。
- 超过128 Token 的端点准确率。
- 超过256 Token 的端点准确率。
- C0 合理唯一结构。
- C2 合理唯一结构。
- 训练集外合理唯一结构。
- 几何多样性。
- 形成能代理 MAE。
- 每分钟合理唯一结构。

## B2. 正式创新验证

必须证明：

GA-SRM 相对：

- 纯 SSM。
- 普通残差记忆。
- 去寻址消融。
- 标准 K=2。

具有独立增益。

只改善长距离端点准确率，不代表生成算法成功。

必须完成 C0/C2 端到端评价。

本阶段不启动 B1 的训练。

只生成完整预案。

输出：

`reports/P57B_training_preregister.md`

---

# 十四、P57-A 交付物

新建：

`experiments/P57_grammar_addressed_ssm_memory/`

建议目录：

```text
P57_grammar_addressed_ssm_memory/
├── README.md
├── src/
├── configs/
├── tests/
├── benchmarks/
├── manifests/
├── logs/
├── data/
├── reports/
└── SHA256SUMS
```

生成报告：

1. `reports/P57A_interface_audit.md`
2. `reports/P57A_node_memory_protocol.md`
3. `reports/P57A_architecture_implementation.md`
4. `reports/P57A_module_unit_tests.md`
5. `reports/P57A_baseline_identity.md`
6. `reports/P57A_memory_read_write_audit.md`
7. `reports/P57A_reference_distance_coverage.md`
8. `reports/P57A_ssm_cache_equivalence.md`
9. `reports/P57A_memory_incremental_equivalence.md`
10. `reports/P57A_c2_branch_rollback.md`
11. `reports/P57A_batch_isolation.md`
12. `reports/P57A_eos_reset_audit.md`
13. `reports/P57A_h20_kernel_benchmark.md`
14. `reports/P57A_latency_analysis.md`
15. `reports/P57A_memory_cost.md`
16. `reports/P57A_causal_information_audit.md`
17. `reports/P57A_parameter_accounting.md`
18. `reports/P57A_memory_scaling.md`
19. `reports/P57B_training_preregister.md`
20. `reports/P57A_decision.md`
21. `reports/P57A_experiment_summary.csv`

保存：

- P56 输入 SHA256。
- MatterGPT Checkpoint SHA256。
- Tokenizer SHA256。
- Parser 版本。
- SSM 源码 Commit。
- GA-SRM 代码版本。
- Node Memory 测试数据。
- Cache Snapshot。
- Cache Restore。
- C2 分支测试结果。
- H20 Kernel 日志。
- CUDA 环境。
- 显存曲线。
- 延迟统计。
- 统计脚本。
- SHA256 清单。

---

# 十五、资源与执行纪律

服务器：

`compute-2`

指定物理 GPU：

**GPU 0、GPU 5。**

允许与其他任务共享。

不得独占 GPU。

不得终止其他任务。

不得修改其他任务配置。

不得将其他物理 GPU 作为默认资源。

启动前：

```bash
nvidia-smi
nvidia-smi -L
nvidia-smi pmon -c 1
lscpu
free -h
df -h
```

执行纪律：

1. CPU 测试全部通过后才启动 GPU Kernel 测试。
2. GPU 测试只使用物理 GPU 0、5。
3. 根据实时空闲显存决定使用哪张卡。
4. 不需要同时占用两张 GPU。
5. 不申请独占模式。
6. 不默认占满显存。
7. 不影响其他任务。
8. 如果资源争用明显，暂停并记录。
9. 不启动完整模型训练。
10. 不生成新的 SLICES。
11. 不运行 DFT。
12. 不修改历史权重。

本阶段 GPU 预算上限：

**1.0 GPU·h。**

包括 Kernel 冒烟、缓存验证和 Benchmark。

如果实际预算不足，优先完成正确性测试，不得为了完成所有性能测试而超预算。

---

# 十六、最终必须回答的问题

1. P56 的 GA-SRM 架构是否被正确实现？
2. SSM State 如何更新？
3. Node Memory 在什么语法事件写入？
4. Node Memory 如何通过 Node ID 寻址？
5. U/V 预测位置是否能够正确检索？
6. 是否只读取已经声明的节点？
7. 长距离引用的记忆读取是否正确？
8. 关闭模块时原始 MatterGPT 是否逐位一致？
9. 增量 SSM Cache 是否等价于完整 Prefix？
10. 增量 Node Memory 是否等价于完整重建？
11. C2 分支复制是否正确？
12. C2 回滚是否完整恢复 SSM State 和 Node Memory？
13. 不同请求是否完全隔离？
14. EOS 和非法 Prefix 如何处理？
15. 后缀扰动是否影响当前记忆？
16. H20 Kernel 是否正确执行？
17. 相对原始 Transformer 增加多少延迟？
18. Memory 随节点数量如何增长？
19. 推理时关闭模块是否不增加额外计算？
20. 是否值得进入 P57-B 单 Seed Pilot？

---

# 十七、严格执行纪律

1. P14—P56 历史文件只读。
2. 不覆盖历史 Checkpoint。
3. 不修改 C0。
4. 不修改 C2。
5. 不修改 Tokenizer。
6. 不修改历史数据划分。
7. 不重新训练 MatterGPT。
8. 不进行完整模型反向传播。
9. 不生成新 SLICES。
10. 不进行 DFT。
11. 不使用未来 Token 构造当前 Node Memory。
12. 不使用目标 U/V 作为 Retrieval Query。
13. 不允许读取未声明节点。
14. 不允许不同请求共享 Memory。
15. 不允许 C2 回滚后保留未来节点。
16. 不将 Kernel 正确性等同于生成收益。
17. 不将长距离 Memory Read 成功等同于端点预测准确率。
18. 不将理论复杂度改善当作实测加速。
19. 不通过修改 C2 制造收益。
20. 不为了得到 GO 而放宽正确性门槛。
21. 不启动 P57-B。
22. 所有失败测试完整归档。
23. 所有历史和新增文件保留 SHA256。

---

# 十八、最终研究目标

第一核心算法候选：

**SLICES 动态端点引用与闭合预算约束解码。**

第二核心算法候选：

**GA-SRM：语法寻址的 SSM 残差记忆。**

本阶段的任务是证明 GA-SRM 能够作为一个可靠的生产级模块接入 MatterGPT。

不要求本轮证明它提高生成成功率。

但必须完成：

- 内核正确性。
- 增量缓存正确性。
- 语法寻址正确性。
- 因果性。
- C2 分支回滚。
- 显存与延迟评估。

只有所有关键工程门通过，才进入 P57-B 单 Seed GPU Pilot。

**现在开始执行 P57-A。首先读取 P56 的真实架构和源码，完成 CPU 正确性测试，然后在 compute-2 物理 GPU 0、5 上进行共享模式下的真实 H20 Kernel 验证。不要启动完整训练。**