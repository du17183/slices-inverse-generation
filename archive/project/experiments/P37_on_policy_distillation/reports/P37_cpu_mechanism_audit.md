# P37 CPU 机制门

**PASS。** 以原生 State.allowed 和 P33/P30 增量掩码独立核对 1,025 个真实前缀，来自 145 条组内隔离真实序列。严格复核 phase、header、节点数、覆盖位图、边提交数及已选端点。原生 SLICES 仅对完整正文解析，不提供部分前缀合法掩码。核对同一 145 条完整序列的有向原子和周期边记录。覆盖节点数已到 20 的 150 个前缀、接近覆盖的 297 个、允许 EOS 的 199 个。[严格前缀门](../data/exact_prefix_state_check.json)

| 相位 | 核查数 |
| --- | --- |
| header | 145 |
| atoms | 167 |
| edge | 286 |
| second | 145 |
| image | 282 |

两个真实序列构成 CPU 梯度 Batch，共 29 个有效监督位置。一条末尾是故意注入的非法 BOS，作为最后目标存在，Teacher 输入不含该非法 Token。原生 Teacher 与 Student 初始 tensor 相同、地址分离。Teacher 冻结且逐 tensor hash 相同，Student 的梯度范数 0.005460，CPU SGD 更新后状态变化。学生全词表保留正概率，Teacher 和 masked Student 归一化并在非法支持外为零。JSD 有限，非法 logit 梯度为正，Padding 梯度严格为零，未来扰动对过去 logits 的最大差 0。五类坏端点/周期/EOS 终止桩与空掩码拒绝均通过。

| P36 真实序列 | 位置数 | 概率复算最大差 | 与 P36 同输入前向 KL reduction 差 |
| --- | --- | --- | --- |
| teacher:C2:000 | 104 | 0.00000012 | 0.00000000 |
| teacher:C2:001 | 61 | 0.00000006 | 0.00000000 |

P36 用 T=1、有效 Token 均值，本轮 β=0 的同输入对照逐项等价。P37 K4 的 β=0.5 在主比较中额外改变了散度，因果归因需按这一差异解释。[CPU 回执含每个负例](../data/cpu_gate.json) · [实现](../src/preflight37.py)
