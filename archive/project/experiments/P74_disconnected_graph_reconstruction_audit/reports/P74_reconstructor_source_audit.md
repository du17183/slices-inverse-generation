# 冻结重构器的输入和隐含连通合同

【已直接核查】Parser 将规范方向的边、原元素节点和整数电压传到 `convert_graph`。原 `check_SLICES` 查环数、节点覆盖、轴支撑及基函数异常，无单分量 guard。基函数返回 −1 或打印缺基警告也不会自动成为拒绝。 [Parser](../../../repositories/SLICES-v4.0.2/src/slices/core.py#L283) · [checker](../../../repositories/SLICES-v4.0.2/src/slices/core.py#L471) · [Net 格式](../../../repositories/SLICES-v4.0.2/src/slices/core.py#L1228)

【已直接核查】`get_cocycle_basis` 要求 n−1 并创建同样行数的零坐标。随后 `to_structures` 形成 P 并执行 `B⁻¹P`，再以节点 1 的单一最短路径树恢复所有坐标。GFN-FF 位于弧矩阵乘法前。后续是缩放、可选 Stage 2 以及旧 MLIP 精修。 [cocycle](../../../repositories/SLICES-v4.0.2/src/slices/tobascco_net.py#L210) · [重构入口](../../../repositories/SLICES-v4.0.2/src/slices/core.py#L1801) · [坐标](../../../repositories/SLICES-v4.0.2/src/slices/core.py#L1359)

代码级故障是把通过检查的多分量输入交给单分量实现并产生晚期维度报错。数学级问题是即使修复尺寸与遍历，也缺少能确定分量位置的约束。
