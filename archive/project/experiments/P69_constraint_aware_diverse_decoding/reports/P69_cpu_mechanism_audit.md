# CPU 机制前置验证

| 检查 | 计数 |
| --- | --- |
| P43_P67_matched_rows | 238 |
| native_C2_tokens | 485598 |
| full_permutation_edge_reversal | 238 |
| prefix_suffix_and_node_permutation | 952 |
| P66_C2_replays | 2688 |

P66 实际历史单元可用数 {'P67_B0': 238, '201_F_C2': 452, '201_T12_C2': 450, '202_F_C2': 440, '202_T12_C2': 452, '203_F_C2': 442, '203_T12_C2': 452}。可用结构须原样保存、几何存在且组内 E3 去重。额外失败项 {}。用时 132.6 秒。P66 快照中的 source_sha 为原档记录的同名 CIF（数据指向结构 JSON）。P67 source_sha 则直接对应保存的 JSON。

共 6 项 CPU 单测通过，覆盖边多重性、方向翻转、节点重编号、后缀隔离、原 C2 mask、受限完整事件联合概率和候选选择。线上历史方案只建立 CPU 合同。
