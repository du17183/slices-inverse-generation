# P47 因果前缀、合法集合与压力

【已直接核查】P30 的 `mask30.Prefix` 和 `Masks.allowed_ids` 按冻结的 `sample30.decode` 计时复用。BOS 本身不加入 Prefix 状态，当前位置剩余预算为 415−t。当前语法、已声明/覆盖节点计数、未完成 U/V、EOS、合法集合基数直接来自本地状态。最小候选 cutoff 用于诊断。它既非完全合法终点的精确最短长度，也不进入权重函数。

| 数据 | 结构组 | 真实 H1 | 有效 H2 | 冲突 | 有冲突组 | 空集合 |
| --- | --- | --- | --- | --- | --- | --- |
| A_train | 1847 | 267455 | 265608 | 0 | 0 | 0 |
| A_val | 238 | 34152 | 33914 | 0 | 0 | 0 |

合法 ID 布尔位按 little endian 打包为 183-bit 集合。原始模型 FP32 全词表概率对非法项求和。参考模型只读且与所有训练臂共同起点一致。训练拟合验证复用。实际 C0/C2 的温度及截断继续沿用冻结设置。空集合和冲突计数按预注册规则处理。

v2 使用全曝光固定归一分母。12 个验证后缀替换，最大 logits / r / 最终 w 差分别 0 / 0 / 0。状态和合法 ID 相同。

[带列名与语义的 receipt](../data/prefix_receipt.json) · [训练位置合法表](../data/A_train_prefix_state_and_legal.npz) · [训练压力](../data/A_train_observations.npz) · [验证压力](../data/A_val_observations.npz) · [有效权重因果复核](../data/normalization_receipt.json)。
