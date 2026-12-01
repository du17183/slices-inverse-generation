# P115 执行、统计和样本量

沿用封存的 [科学协议](../manifests/protocol.md) 及 [SHA](../manifests/prereg.sha256)。四单元 A=原 C0+D2，B=C0+D4，C=C2+D2，D=C2+D4。每池 K8，固定选出 R3 槽。四组有同一 MLE 权重、条件前缀、验证和抽样流。D2/D4 不重新调用模型。B0 保留为固定槽参考，抽样首步与 C0 B2 严格对齐；正式仅 B2。

32 个 Pilot 条件的四组工程门 **PASS**，新增 C0 候选 256 个、合理结构 175、代理覆盖率 100.00%。以实测外推含 35% 余量的累计新 GPU 秒 615.36。C0/C2 首步 CPU logits 逐位一致，仅支持集合改变；Pilot 和正式抽检 C0 缓存最大差为 2.86e-06、5.72e-06，允许阈值 1e-4 且首选一致。正式记录中可比的 60,967 个相同前缀在新旧宿主的主头偏差最大为 5.72e-06，624 个初始前缀的未屏蔽 Top-1 全同。

| 证据 | Pilot 目标差 SD | 规划效应量 | 80% 所需目标 | 104 目标估计功效 | 104 目标 MDE |
| --- | --- | --- | --- | --- | --- |
| raw_C2_valid | 0.2894 | 0.0500 | 264 | 0.421 | 0.0795 |
| C2_D4_geometry | 0.0465 | 0.0052 | 627 | 0.207 | 0.0128 |
| C0_D4_geometry | 0.0622 | 0.0052 | 1124 | 0.137 | 0.0171 |

Pilot 方差用于设计，效应方向与 P 值不决定规模。正式用足 104 条匹配历史 C2 条件；若最小几何差功效不足，照常保留区间，不增采。每个训练权重区组有一个匹配推理流表，所以可报告训练 seed 稳定性，无法独立拆分训练波动和同一权重下抽样波动。目标为配对 bootstrap 簇，重抽 20,000 次。主距离与交互各自 Holm；质量 8 项单侧同时下界为 .05/8 分位。

[compute-1 GPU 补记](../manifests/resource_addendum.md) · [compute-2 CPU 接续](../manifests/cpu_backend_addendum.md) · [并发补记](../manifests/cpu_parallelism_addendum.md) · [工程门](../manifests/pilot_gate.json) · [Pilot 跨宿主同前缀](../manifests/pilot_cross_host_parity.json) · [正式跨宿主同前缀](../manifests/test_cross_host_parity.json)。
