# 缺失与失败留痕

| 阶段 | C0 | C2 |
| --- | --- | --- |
| 全请求 | 300 | 300 |
| syntax_valid | 286 | 294 |
| parse_ok | 244 | 294 |
| native_graph_ok | 84 | 280 |
| full_reconstruction | 83 | 247 |
| reasonable | 83 | 247 |
| c2_replay | 94 | 294 |
| 可比几何（全部合理） | 83 | 247 |
| 可比几何（双向唯一） | 83 | 246 |

复核几何的覆盖以全部请求为分母：C0 83/300，C2 247/300。未纳入几何的原状态 C0 {'PARSER_FAIL': 42, 'NATIVE_GRAPH_REJECTED': 160, 'SYNTAX_FAIL': 13, 'EOS_MISSING': 1, 'RECONSTRUCTION_FAIL': 1}，C2 {'NATIVE_GRAPH_REJECTED': 14, 'RECONSTRUCTION_FAIL': 31, 'EOS_MISSING': 6, 'NO_REFINED_ENDPOINT': 2}。读取及指纹观察异常 {}。StructureMatcher 的未判定成对结果和参考匹配边界单列。P69 一个原重构超时沿用原分母，未经替代或重跑。

[P30 逐请求目录](../structures/P30_response_records.json) · [E3 逐对](../structures/structure_matcher.csv)
