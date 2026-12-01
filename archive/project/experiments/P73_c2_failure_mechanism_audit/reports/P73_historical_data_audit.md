# P71/P72 历史原件核对

【已直接核查】P71 原始 SHA 清单 16,572 项和 P72 清单 105 项通过。P71 自然 roster 135 批、两臂原始生成 JSON 270 份和终端 JSON 3,000 份逐请求比对 P72 gzip 副本。1,752 个原有 CIF 全数复算 SHA 并在 CPU 重新读入，0 读失败。没有重构或精修。

| 核查项 | C0 | C2 |
| --- | --- | --- |
| 请求 | 1500 | 1500 |
| 原档完整端点 | 502 | 1250 |
| 合理 | 500 | 1247 |
| 合理唯一 | 492 | 1237 |
| 合理重复 | 8 | 10 |
| 历史重构异常 | 3 | 160 |
| 精修未返回端点 | 0 | 11 |
| CPU看门狗 | 1 | 1 |
| 整条记录缺失 | 0 | 0 |

历史 SYNTAX_FAIL 为 C0 99、C2 34，其中 15／34 是无 EOS 引起的空读出。拆分后，主要 Token 语法错误为 84／0。S5 的 4／161 另含各 1 个 CPU 看门狗。旧历史计数与归因分母一致。

[P71 原收据](../../P71_composition_topology_geometry_diagnosis/reconstruction/receipt.json) · [P72 历史核查](../../P72_fixed_budget_topology_coverage/reports/P72_historical_data_audit.md) · [请求索引](../failure_funnel/request_records.json)
