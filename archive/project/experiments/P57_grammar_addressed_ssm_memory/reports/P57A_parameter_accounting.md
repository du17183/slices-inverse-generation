# 参数及持久状态

| 组 | 元素数 |
| --- | --- |
| alpha | 1 |
| dn | 65536 |
| ssm | 33544 |
| fusion | 36768 |
| retrieval | 16384 |
| up | 15872 |
| 原 MatterGPT | 51370496 |
| 适配器总数 | 168105 |
| 适配器可训练 | 168104 |
| 合计 | 51538601 |

节点表是缓存，无可训练参数。core.gate 固定为 1 共一个不可训练参数。本轮冻结骨干，参数统计按未来是否可以训练给出。FP32 原权重 195.963 MiB，适配器 0.641 MiB，未计因果 mask 等非参数 buffer、两流 KV 和 Torch allocator。未运行 backward。

[CPU 参数实数](../data/cpu_tests.json)
