# 分母、未决结构与重构失败

| 队列 | 臂 | 总请求 | 解析 | 完整CIF | 合理 | 可读几何 | 优化未收敛（明示False） |
| --- | --- | --- | --- | --- | --- | --- | --- |
| development | C0 | 300 | 231 | 95 | 94 | 94 | 11 |
| development | C2 | 300 | 292 | 249 | 249 | 249 | 27 |
| development | T108 | 300 | 296 | 257 | 256 | 256 | 40 |
| natural | C0 | 1500 | 1185 | 502 | 500 | 500 | 67 |
| natural | C2 | 1500 | 1465 | 1250 | 1247 | 1247 | 175 |
| anchored | C0 | 600 | 291 | 182 | 179 | 179 | 18 |
| anchored | C2 | 600 | 373 | 338 | 335 | 335 | 57 |

| 队列 | 臂 | 终端记录类别 | 数量 |
| --- | --- | --- | --- |
| development | C0 | FULL_ENDPOINT | 95 |
| development | C0 | NATIVE_GRAPH_REJECTED | 135 |
| development | C0 | PARSER_FAIL | 42 |
| development | C0 | RECONSTRUCTION_FAIL | 1 |
| development | C0 | SYNTAX_FAIL | 27 |
| development | C2 | FULL_ENDPOINT | 249 |
| development | C2 | NATIVE_GRAPH_REJECTED | 7 |
| development | C2 | NO_REFINED_ENDPOINT | 4 |
| development | C2 | RECONSTRUCTION_FAIL | 32 |
| development | C2 | SYNTAX_FAIL | 8 |
| development | T108 | FULL_ENDPOINT | 257 |
| development | T108 | NATIVE_GRAPH_REJECTED | 6 |
| development | T108 | NO_REFINED_ENDPOINT | 6 |
| development | T108 | RECONSTRUCTION_FAIL | 27 |
| development | T108 | SYNTAX_FAIL | 4 |
| natural | C0 | FULL_ENDPOINT | 502 |
| natural | C0 | NATIVE_GRAPH_REJECTED | 680 |
| natural | C0 | PARSER_FAIL | 215 |
| natural | C0 | RECONSTRUCTION_FAIL | 3 |
| natural | C0 | SYNTAX_FAIL | 99 |
| natural | C0 | WATCHDOG_TIMEOUT | 1 |
| natural | C2 | FULL_ENDPOINT | 1250 |
| natural | C2 | NATIVE_GRAPH_REJECTED | 44 |
| natural | C2 | NO_REFINED_ENDPOINT | 11 |
| natural | C2 | RECONSTRUCTION_FAIL | 160 |
| natural | C2 | SYNTAX_FAIL | 34 |
| natural | C2 | WATCHDOG_TIMEOUT | 1 |
| anchored | C0 | EXTRA_DECLARED_NODE | 252 |
| anchored | C0 | FULL_ENDPOINT | 182 |
| anchored | C0 | INVALID_ANCHORED_EDGE_TAPE | 54 |
| anchored | C0 | NATIVE_GRAPH_REJECTED | 108 |
| anchored | C0 | NODE_PREFIX_READOUT_MISMATCH | 3 |
| anchored | C0 | RECONSTRUCTION_FAIL | 1 |
| anchored | C2 | EXTRA_DECLARED_NODE | 225 |
| anchored | C2 | FULL_ENDPOINT | 338 |
| anchored | C2 | NATIVE_GRAPH_REJECTED | 3 |
| anchored | C2 | NODE_PREFIX_READOUT_MISMATCH | 1 |
| anchored | C2 | RECONSTRUCTION_FAIL | 32 |
| anchored | C2 | WATCHDOG_TIMEOUT | 1 |

CPU 收据 5126 条，单候选外守卫 90 秒。E3 方向分歧 4 对，E3 比较异常/超时 0，E2 未决 0 个。节点漂移的组成前缀请求保留原 Token，未进入原生重构。解析和 CIF 的失败分母与物理唯一目录分别列示。预检 SHA 接口、图指标索引序列化和重构重复的入口错误已隔离保留。纠正入口后沿用相同数据与种子。全部 GPU 对照只执行一次。首次重复评估曾误传复合记录，导致 24 条在重构前报错；纠正后从原始 Token 记录按同计划完成。

[重复入口失败原证据](../reconstruction/randomness_engineering_failure.json) · [入口报错](../logs/reconstruction_repeats_duplicate_keys_failure.log)

[全状态/算力收据](../reconstruction/receipt.json) · [匹配异常清单](../geometry/preparation_receipt.json) · [分任务和训练 Seed 的 CPU 账本](../reconstruction/task_seed_accounting.csv)
