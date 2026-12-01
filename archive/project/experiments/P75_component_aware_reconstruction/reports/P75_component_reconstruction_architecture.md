# 实际旧路径和新接口

【已直接核查】旧 Parser 读有向周期边并按旧约定归一，`convert_graph` 保留整数像；`Net.simple_cycle_basis` 用生成森林找基环；`get_cocycle_basis` 请求 n−1 条星行并分配同样的目标行。GFN-FF 目标在弧求解之前。旧重构接着做 B⁻¹P、基于节点 1 的路径积分、度量缩放、Stage 2 和力场精修，最后确定现有 CIF 输出。

令 n 为节点数、m 为旧归一边数、k 为商图约束分量数。A 是 m×n 边－点关联矩阵，C 是 (m−n+k)×m 环基，F 是 (n−k)×m 星基。B=[C;F] 为 m×m，旧 P=[CT;0_(n−1)×3] 为 (m+k−1)×3。P75 与封存 P74 的边、A、C、F、B、RHS、节点核逐元素核对；142 项原发生的形状完全重现。

[接口模块](../src/component_reconstructor.py) · [Parser](../../../repositories/SLICES-v4.0.2/src/slices/core.py#L283) · [后端](../../../repositories/SLICES-v4.0.2/src/slices/core.py#L1801) · [Net](../../../repositories/SLICES-v4.0.2/src/slices/tobascco_net.py#L210) · [评估和 CIF](../../../repositories/SLICES-v4.0.2/src/slices/../../../../scripts/evaluate.py#L67)
