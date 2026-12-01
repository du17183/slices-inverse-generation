# P96 补充覆盖和独立时限测试

【已直接核查】13 个额外历史正常对照均保持 CIF 字节和冻结合理性。覆盖有效单连通、多节点、多边、零电压自环、多重边、不同晶胞大小、P92 和 P93 三个 Seed。历史合理 CIF 中未选到单节点或低于三个直接电压轴的对照，两类由 P75 的既有合成图补测。

【已直接核查】P73 的 253 条历史失败全部入账，其中 145 条与 P74/P75 同 ID 交接。冻结的 34 条 P73 无 EOS 请求保持原无 EOS 判定，P75 已补齐的独立输入只验证图和拓扑状态，未改正式 C2。P75 图测试状态 {'UNDERDETERMINED': 22, 'PARAMETERIZED_FAMILY': 12}。

| P73 回归终态 | 输入数 |
| --- | --- |
| INVALID_STRUCTURE | 78 |
| PARAMETERIZED_FAMILY | 145 |
| NUMERIC_FAILURE | 15 |
| CELL_COLLAPSE | 11 |
| TIMEOUT | 1 |
| GEOMETRY_REJECTED | 3 |

两个队列各有一条回放卡住。Python 进程内计时器无法及时回收这两处原生调用。保留挂起日志和外部中止记录，未再次尝试两条挂起输入。在独立进程中增加硬时限，挂起测试确认可回收进程，正常公开入口用一个真实历史输入复核了 CIF 字节。

[正常样本明细](P96_backend_regression.csv) · [P73 转移表](P96_p73_failure_regression.csv) · [外挂时限实测](../manifests/hard_deadline_real_regression.json) · [两处中止的计时证据](../manifests/panel_watchdog_interruption.json)
