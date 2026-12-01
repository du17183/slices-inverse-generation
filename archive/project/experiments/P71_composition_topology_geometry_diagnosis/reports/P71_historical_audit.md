# 历史数据身份和失败路径

【已直接核查】P70 文件和 SHA256 均核对。保存 330 个 CIF 及 C0/C2 原始清单副本，保留来源和逐文件 SHA。P16 的 101/244 与 P30-A 的 83/247 属独立队列。P70 严格共同组成是 83 个一对一层，0 层达到两臂各两结构。附件引用的 27 来自 P69 辅助门的历史严格配对核算。

| P30-A 分母/结果 | C0 | C2 |
| --- | --- | --- |
| 请求 | 300 | 300 |
| 合理 | 83 | 247 |
| 合理唯一 E3 | 83 | 246 |
| 认证 E2（P70 归一） | 83 | 246 |
| 严格库外 | 82 | 245 |
| 扩展库外 | 77 | 240 |

失败原始分类为 {'C0': {'PARSER_FAIL': 42, 'NATIVE_GRAPH_REJECTED': 160, 'FULL_ENDPOINT': 83, 'SYNTAX_FAIL': 13, 'EOS_MISSING': 1, 'RECONSTRUCTION_FAIL': 1}, 'C2': {'FULL_ENDPOINT': 247, 'NATIVE_GRAPH_REJECTED': 14, 'RECONSTRUCTION_FAIL': 31, 'EOS_MISSING': 6, 'NO_REFINED_ENDPOINT': 2}}。原请求和全目录代表分别存储。同一物理结构代表别名为 A:eform_44_0:C2:076 → A:eform_44_0:C2:069。

[逐请求追溯](../historical_audit/P70_endpoint_identity.csv) · [原始资产清单](../historical_audit/preserved_inputs.json)
