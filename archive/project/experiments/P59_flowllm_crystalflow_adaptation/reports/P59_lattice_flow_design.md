# 晶格流设计

令 \(S=M_0^{-1/2}M_1M_0^{-1/2}\)，使用 \(M(s)=M_0^{1/2}\exp(s\log S)M_0^{1/2}\)。导数为 \(M_0^{1/2}\exp(s\log S)\log S\,M_0^{1/2}\)。正定性来自正定矩阵在合同变换和指数下封闭，\(|\det A|=\sqrt{\det M}\)。切空间范数可用 \(\|M^{-1/2}DM^{-1/2}\|_F\)。SPD 路径在同一晶格基变换的 congruence 下协变，Cholesky 恢复只选择全局旋转和正手性规约。与 CrystalFlow 的全局 log-polar 参数化相比，本路径锚定 \(M_0\)。数值测试核对导数、端点、协变、正体积。实现应同时监测谱条件数和最小原子间距，SPD 本身不能保证合理晶体。

[实现](../cpu_tests/geometry_flow.py) · [测试](../cpu_tests/test_math.py) · [CrystalFlow polar 实现](../official_repositories/CrystalFlow/diffcsp/common/data_utils.py#L348)
