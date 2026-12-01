# 原始请求、CIF 与失败账本

【已直接核查】1,500 对请求来自 135 个固定自然请求组。每对共享同一 P71 任务、条件、权重、种子、设备和 415 Token 位置。135 个批种子分别对应 135 个请求组。程序逐条核对原采样与重构记录共有字段。C2 replay 在同一冻结许可集合上从 BOS 重放原 Token，完整通过指合法遇到首个 EOS。

| 臂 | 合法 EOS replay | 去重别名 | 跨请求组别名 | 重构 watchguard 超时 |
| --- | --- | --- | --- | --- |
| C0 | 521 | 8 | 8 | 1 |
| C2 | 1466 | 10 | 10 | 1 |

| 终止状态 | 条数 |
| --- | --- |
| C0:NATIVE_GRAPH_REJECTED | 680 |
| C0:FULL_ENDPOINT | 502 |
| C0:PARSER_FAIL | 215 |
| C0:SYNTAX_FAIL | 99 |
| C2:FULL_ENDPOINT | 1250 |
| C2:NATIVE_GRAPH_REJECTED | 44 |
| C2:RECONSTRUCTION_FAIL | 160 |
| C2:NO_REFINED_ENDPOINT | 11 |
| C2:SYNTAX_FAIL | 34 |
| C0:WATCHDOG_TIMEOUT | 1 |
| C2:WATCHDOG_TIMEOUT | 1 |
| C0:RECONSTRUCTION_FAIL | 3 |

[请求链](../structure_identity/request_lineage.csv) · [CIF 路径和 SHA](../structure_identity/CIF_index.csv) · [E3 结构别名](../structure_identity/E3_request_aliases.csv)
