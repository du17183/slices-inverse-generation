# CPU服务、重叠与端到端证据边界

| 方法 | worker CPU秒小计 | worker壁秒累计 | 解析累计秒 | 图验证累计秒 | 重构累计秒 | 未测CPU计时 |
| --- | --- | --- | --- | --- | --- | --- |
| C0 | 1908.0044 | 2150.9231 | 5.3671 | 18.0420 | 1877.1900 | 1 |
| C2 | 7802.3173 | 8013.1869 | 9.3377 | 75.7124 | 7697.3472 | 1 |

P71 混合任务总持卡 0.3992 GPU·h，GPU 调度墙时 767.49 秒，共享的 30 worker CPU服务墙时 797.94 秒。合并 E2/E3 鉴定用 204.46 秒。均覆盖阶段或方法不同的联合日志。CPU 与 GPU 并行，累计的 worker 秒数无需相加。

【已直接核查】几何优化内嵌于 to_structures，单独长度缺失。逐臂去重、图规范化和 StructureMatcher 没独立计时。CPU-GPU 逐臂重叠、独立服务临界路径和单位端到端小时产出均 NOT AVAILABLE。

【由数据推断】重构占已见请求级 CPU 计时主要份额，且 C2 的 CPU 工作量增加。仅凭共享流程收据无法断言 CPU 为端到端关键路径瓶颈，也不能推定端到端加速。

[逐臂历史资源](../compute_budget/historical_compute_by_arm.csv) · [混跑 lease 来源](../../P71_composition_topology_geometry_diagnosis/logs/leases.json)
