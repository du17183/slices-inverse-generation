# P98-C 机制逐项比较

| 方法 | 候选 | 身份 | 历史记忆 | 词表融合 | 动态约束 | 与 PRA 的主要差别 |
|---|---|---|---|---|---|---|
| Pointer Networks | 输入位置 1…n | 输入元素位置 | encoder states | 无同类混合 | 可有业务约束 | 加性地址分数，位置本身为输出；PRA 输出固定词表编号 |
| Pointer-Generator | 源 token 位置 | 源 token 词项；重复源词聚合 | encoder states、可带 coverage | scalar mixture | 源列表外另有 OOV 字段 | PRA 读同一生成序列的既有声明，把元素位置变成数字，固定词表单射 |
| CopyNet | 输入位置及词表 | 字面式复制，重复词归并 | encoder states、位置选择性读取 | 两模式共享 normalizer | 源端可变 | PRA 用显式凸组合，不把此前复制分数送作额外读取量 |
| Pointer Sentinel | 最近历史序列位置 | 历史词输出到词表 | autoregressive hidden states | sentinel 质量融合 | 历史滑窗 | 最接近的自回归融合先例；PRA 使用声明槽、U/V 和固定数字空间 |
| Joint localize/repair | 输入代码位置/可用变量 | 局部绑定变量的出现位置 | 编码后的程序位置 | 两个指针任务 | 任务可排位置 | 已有明确程序身份检索，PRA 仅从因果声明前缀写一次 |
| Graph Pointer Networks | 图节点 | 显式节点 | 节点表示与迭代图状态 | 无 | 逐步骤重建指针图 | 结果用于下一轮消息传递，PRA 只改 token 概率，无消息传递 |
| PRA | 已消费的 20 槽内节点声明 | 声明顺序与词表编号单射 | 不可变的投影 key | 按位置 sigmoid 凸混合 | 只在合适的 U/V 活动 | 独特域约束是映射和路由语义已有证据 |

【已直接核查】节点身份表与缓存存在，但身份来自声明槽和共同主干的上下文；同元素有独立槽，有不同上下文位置。无独立节点状态、消息传递、图关系更新、可学习 ID 表、置换等变性保证或重复引用一致性损失。已有自回归指针、变量修复、实体记忆和语法动作工作覆盖主要建模思想。PRA 的贡献边界是把这些思想落实为 SLICES 编号词项的动态概率读出。

【已直接核查】PRA 将候选之外的普通词表概率等比缩小，软读出与 C2 的硬闭合预算不同。两者共享“端点必须可寻址”这一语法事实，但 C2 还考虑生成到 EOS 的预算，且限制全部词表。PRA 的两个损失对照与 K2 的关系见源码及统计报告。K2 主头不消费一种新的结构化多步状态。

【由数据推断】额外训练序列计算近似 O(T·H·D + N·H·D + T·N·D + T·V)，增量每步 O(H·D+N·D+V)，O(N·D) 额外键缓存，另有投影门和语法状态。它叠加到已有 O(T²H) 注意力（训练口径）上，不替换它。

[PRA 源码](../../P92_structured_transformer_architecture/src/models92.py:159) · [原文与实证索引](P98_reference_method_comparison.csv) · [实测成本](P98_compute_value_analysis.md)
