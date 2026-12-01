# P107 调度设计

## 使用的引擎与状态

【已直接核查】P104 以主词表头调用 frozen C2。generate104.py → generate86.batch → P30 sample30.decode → P17 KVDecoder。P104 每 batch 固定 20 个请求、415 步，期间没有 admission、混龄 cache position 或物理行删减。结束后会跳过部分 CPU 统计，但每个位置仍对全批执行模型并采样 EOS。K2 训练辅助头不用于历史自回归主词表推理，本轮用已冻结的 MLE 主头。P96/GFN-FF/放松接口没有进入调度器。P16 的端到端防线与 P83 训练等预算分析不用于推断本次调度实测。

```mermaid
flowchart TD
  A[不可变 Request ID 与条件] --> Q[等待队列]
  Q --> P[分配物理槽并写分支条件 KV]
  P --> H[读取请求自身的 Prefix 和 position]
  H --> M[模型主头]
  M --> C[原 C2 合法 Mask 及闭合余量]
  C --> S[原温度与 top-k/top-p 加请求私有随机取样]
  S --> D{真正 EOS 或失败}
  D -- 继续 --> U[提交 token 更新节点、端点角色和图]
  U --> H
  D -- 结束 --> T[保存原终止理由和输出]
  T --> R[释放槽且不恢复已终止行]
  R --> V[单独用冻结 P96 评价]
```

C2 Prefix/Masks 分 header、atoms、edge、second、image、ended。声明的节点由实际原子符号对应，最多 20 个可寻址位置。连续三个 token 分别为首端点、第二端点及周期像。image 确认后更新 coverage_bits。闭合所需下界为 3⌈u/2⌉，其中 u 是未覆盖节点数，待完成的当前边按原实现扣减必要端点；EOS 只有原 C2 许可时才可能被抽到。空支持触发旧 EOS sentinel 与独立失败状态，不能按普通 EOS 判为成功。

## B0、B1、B2、B3

| 臂 | 算法 | 保真点 |
|---|---|---|
| B0-native 附加诊断 | 原 sample30，shared torch.multinomial，固定 415×20 | 保留旧生产行为及真实成本 |
| B0 正式配对 | 原 dense KV，固定 415×20 | 保持 C2 与滤波，只换共同的请求私有取样随机流 |
| B1 | 每个固定批，结束立即紧凑保留行；同一代的 batch 长度仍相同 | 所有 K/V 层缓存的已写前缀、条件、输入一同按 survivor 索引重排 |
| B2 | 标准迭代级 FIFO 补入 20 槽，任一已有槽空即补新请求；使用原条件 prefill | 各行独立位置，逐行有效前缀 attention。共用等效 dense 索引张量，不强制一请求一循环 |
| B3 | 标准不断补入，32 resident / 20 发射；在来自当前可观测 Prefix 的状态下最小化分组 padding 并加闭合紧迫度 | 同 B2 张量路径及 RNG。实际调度区别只在服务次序 |
| B2-resident / B3-noC2 | 同 32/20 resident 下按 FIFO 或只按已知长度与年龄 | 分离 buffer 配置、长度分组以及 C2 状态 |

B2 是基于原论文机制的本地迭代级 admission 与 selective batching 调度，对不同位置仅保证有效 attention mask。冻结环境没有 vLLM、SGLang 或 flash-attn；现有模型是双条件分支和绝对位置的项目结构。该对照不会被解读为 vLLM CUDA 分页内核实测，也不能用它单独支持胜过任意成熟生产引擎。比较 B3 与本地 B2 以及两个附加控制。 [Orca](https://www.usenix.org/conference/osdi22/presentation/yu) · [PagedAttention](https://arxiv.org/abs/2309.06180) · [vLLM 处理器接口](https://docs.vllm.ai/en/latest/features/custom_logitsprocs/)

## B3 的实际选择公式

对请求 i 的已经生成长度 ℓ_i、尚未覆盖 m_i、当前首/末端点所能补齐的新节点数 b_i，用
d_i = 1 + r_i + 3⌈max(0,m_i−b_i)/2⌉
估计最小闭合距离，r_i 为原生阶段仍须消费的端点/周期标志数。header 用冻结 header 距离和至少 1 原子。令 slack_i=max(0,415−ℓ_i−d_i)，u_i=16/(16+slack_i)+0.25·I[EOS 可发]。先选 3 轮未得到服务的行作强制保留；对每个 16-token 长度桶，按离中心距离减 0.5u_i 填剩余名额。最终从候选子批中最小化 Σ(max ℓ−ℓ_i)/(16B)−0.5Σu_i/B。B3-noC2 固定 u_i=0。仅使用现在的闭合阶段、覆盖和已写位置，无预测提前终止。每轮排序复杂度至多 O(KN log N)，其中 N≤32、K≤N；slab 固定大小。一次 gather 的复制量取决于 B×层数×有效最大前缀，必须实测。

[原 KV 实现](../../P17_cross_attention/src/kv.py) · [原 C2 循环](../../P30_constrained_curriculum/src/sample30.py) · [原 mask](../../P30_constrained_curriculum/src/mask30.py) · [本轮实现](../src/c2_aware_scheduler.py)
