# 已知几何的原后端小型 CPU 对照

【CPU合成实验验证】7 个明确晶格、分数坐标、边端点和复制晶胞的夹具。边是夹具预先定义的连接，标签由真实坐标复制差反解保存。用原 SLICES to_structures 小型调用，每例 25 秒上限，relax_model=none。仅小夹具允许原几何阶段，历史 145 图只分析矩阵。阶段 2 返回的几何、尺寸异常和原始日志都保留。

| 夹具 | 节点 | 商图 k | 提升 k | 原生通过 | 固定全局根的秩缺额 | 原后端返回阶段数 | 已知 RHS 的组件 RMSD Å | 原标准坐标在真实晶胞口径 RMSD Å |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| connected6 | 6 | 1 | 1 | True | 0 | 2 | 0.000 | 3.756 |
| double6 | 6 | 2 | 2 | True | 1 | 0 | 0.000 | NOT AVAILABLE |
| triple6 | 6 | 3 | 3 | True | 2 | 0 | 0.000 | NOT AVAILABLE |
| same_two_parity | 6 | 2 | 3 | True | 1 | 0 | 0.000 | NOT AVAILABLE |
| same_two_rank2 | 6 | 2 | COUNTABLY_INFINITE | True | 1 | 0 | 0.000 | NOT AVAILABLE |
| connected_index2 | 6 | 1 | 2 | False | 0 | 0 | 0.000 | NOT AVAILABLE |
| connected_one_node | 1 | 1 | 1 | True | 0 | 2 | 0.000 | 0.000 |

连通六节点及单节点夹具均返回标准与第二阶段结构。六节点真实几何并未被拓扑唯一恢复。三组断连对照及双分量有限指数、低秩情形均按预测报相应尺寸错误。商图连通但提升指数二的对照图被原生拒绝，进入强制诊断调用时另有晶格基失败。CPU 合成结果用于接口诊断。

[坐标真值、原后端数据、几何误差](../synthetic_tests/results.json)
