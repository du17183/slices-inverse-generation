# 同拓扑的几何比较及后端重构边界

【已直接核查】自然原端点两臂共有 424 个 E2，不加任务条件时各有至少两个请求的 7 组；冻结 P71 的逐条件严格重复门覆盖 5 组。两臂均有多个不同 E3 的 0 组。

| E2类 | C0请求 | C2请求 | C0 E3 | C2 E3 | 可估双臂几何 |
| --- | --- | --- | --- | --- | --- |
| 2297 | 2 | 2 | 1 | 1 | False |
| 2679 | 2 | 2 | 1 | 1 | False |
| 1155 | 2 | 2 | 1 | 1 | False |
| 1457 | 2 | 2 | 1 | 1 | False |
| 1541 | 2 | 2 | 1 | 1 | False |
| 1771 | 2 | 2 | 1 | 1 | False |
| 1772 | 2 | 2 | 1 | 1 | False |

独立历史复证中 8 条固定 tape 各三个种子，24/24 完整重构，0 条 tape 得到多个 E3。该入口测试保持历史初始化。不同 tape 及不同请求先保留 E2 图实例。当前同 E2 不同 E3 比较不可估，不用不同 E2 的距离补充。

[P71历史几何/角指纹与原胞距离](../../P71_composition_topology_geometry_diagnosis/periodic_graph/same_E2_geometry.json) · [P71同 tape 重构](../../P71_composition_topology_geometry_diagnosis/reconstruction/randomness_summary.json)
