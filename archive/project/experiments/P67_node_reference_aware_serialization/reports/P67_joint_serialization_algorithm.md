# 锁定的一版 NRLS

归一化联合目标为 .5×J_ref/L＋.5×J_event/max(1,m−1)。L 为实际 Token 长度，m 为原始边事件数。节点侧使用确定性的参考频次最优解。边侧保留原边事件身份，先用原 P62 字典序 BFS，再执行原相邻交换至多八次交替扫描，只接受距离减少，整轮无接受就停。保存每次边交换的原代价、更新代价和归一化代价，逐图比对原优化器结果与提议数。无 λ 搜索。

由于目标可分离，一版 NRLS 恰好是 Degree 节点解加 TLS 边解。联合打分得到的改善可归因于两项已有操作各自的目标。每组采用固定 tie-break，随机诊断单独使用 Group ID 的 SHA 派生 RNG。

[原 P62 优化](../../P62_serialization_marginal_likelihood/src/serialize62.py) · [实现](../src/nrls67.py) · [交换记录](../graph_mapping/)
