# 逐位置合法集合与触发位置

【已直接核查】以历史序列前缀重建 C2 的合法集合。P69 存档合法掩码与再计算逐位置一致，核对 496 条 draw 0 序列。C0 重放在首个不允许 token 处截断。C2 有 6 个合法前缀跑到末尾但缺 EOS。重放只读取 token 和已有日志。

| 臂 | 重放首次违规 | 请求数 |
| --- | --- | --- |
| C0 | EOS_NODE_COVERAGE | 111 |
| C0 | NONE | 94 |
| C0 | V_ENDPOINT | 45 |
| C0 | NODE_CAP | 44 |
| C0 | HEADER_OR_REMAINING_BUDGET | 3 |
| C0 | PERIODIC_LABEL | 2 |
| C0 | OTHER_NATIVE_MASK_DENIAL | 1 |
| C2 | NONE | 300 |

| 臂 | 任务 | 位置 | 前缀数 | 合法数中位 | 合法占比均值 | 剩余减闭合代理中位 |
| --- | --- | --- | --- | --- | --- | --- |
| C0 | bandgap | atoms | 1528 | 93 | 0.4822 | 384 |
| C0 | bandgap | edge | 3534 | 17 | 0.0876 | 315 |
| C0 | bandgap | header | 950 | 2 | 0.1201 | 411 |
| C0 | bandgap | image | 3535 | 27 | 0.1475 | 316 |
| C0 | bandgap | second | 3553 | 16 | 0.0872 | 317 |
| C0 | eform | atoms | 1318 | 93 | 0.4854 | 387 |
| C0 | eform | edge | 4331 | 16 | 0.0806 | 306 |
| C0 | eform | header | 938 | 2 | 0.1213 | 411 |
| C0 | eform | image | 4332 | 27 | 0.1474 | 307 |
| C0 | eform | second | 4349 | 16 | 0.0797 | 309 |
| C0 | joint | atoms | 1482 | 93 | 0.4833 | 385 |
| C0 | joint | edge | 3632 | 18 | 0.0885 | 312 |
| C0 | joint | header | 944 | 2 | 0.1211 | 411 |
| C0 | joint | image | 3632 | 27 | 0.1475 | 313 |
| C0 | joint | second | 3646 | 18 | 0.0876 | 314 |
| C2 | bandgap | atoms | 1446 | 94 | 0.5084 | 386 |
| C2 | bandgap | edge | 6201 | 18 | 0.0895 | 286 |
| C2 | bandgap | header | 953 | 2 | 0.1203 | 411 |
| C2 | bandgap | image | 6204 | 27 | 0.1475 | 287 |
| C2 | bandgap | second | 6204 | 18 | 0.0891 | 288 |
| C2 | eform | atoms | 1251 | 93 | 0.5074 | 388 |
| C2 | eform | edge | 6163 | 16 | 0.0823 | 288 |
| C2 | eform | header | 942 | 2 | 0.1213 | 411 |
| C2 | eform | image | 6165 | 27 | 0.1475 | 289 |
| C2 | eform | second | 6165 | 16 | 0.0813 | 290 |
| C2 | joint | atoms | 1404 | 94 | 0.5071 | 386 |
| C2 | joint | edge | 6161 | 18 | 0.0906 | 284 |
| C2 | joint | header | 946 | 2 | 0.1214 | 411 |
| C2 | joint | image | 6162 | 27 | 0.1475 | 285 |
| C2 | joint | second | 6162 | 18 | 0.0900 | 286 |

完整原始 logit 向量、blocked token 概率质量、反事实备选熵均为未核查。top-1 是否被屏蔽采用历史计数，不能替代概率和。

[逐位置重放](../source_audit/P30_prefix_mask_replay.jsonl.gz) · [首个违规和 EOS](../source_audit/first_violation_per_request.csv)
