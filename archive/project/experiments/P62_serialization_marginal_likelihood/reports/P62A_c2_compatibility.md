# 冻结 C2 逐 Token 接受情况

| 划分 | 排序 | 拒绝组 | 相对原顺序接受变化 |
| --- | --- | --- | --- |
| train | A0 | 0 | 0 |
| train | A1 | 0 | 0 |
| train | BFS | 0 | 0 |
| train | DFS | 0 | 0 |
| train | BFS_TLS | 0 | 0 |
| train | DFS_TLS | 0 | 0 |
| val | A0 | 0 | 0 |
| val | A1 | 0 | 0 |
| val | BFS | 0 | 0 |
| val | DFS | 0 | 0 |
| val | BFS_TLS | 0 | 0 |
| val | DFS_TLS | 0 | 0 |
| test | A0 | 0 | 0 |
| test | A1 | 0 | 0 |
| test | BFS | 0 | 0 |
| test | DFS | 0 | 0 |
| test | BFS_TLS | 0 | 0 |
| test | DFS_TLS | 0 | 0 |

【已直接核查】所有 view 均以真实剩余 415−i 预算检查，从每个状态调用 P30 原 Masks.allowed_ids。EOS 位置严格保留。认证使用完整已知训练视图，生成时 C2 并不提前接收图。所有替代行保留，包括任何拒绝时的位置和阶段账。[回放代码](../src/serialize62.py)
