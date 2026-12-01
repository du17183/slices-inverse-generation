# 周期坐标、规范和最短镜像

分数坐标在 \(\mathbb T^{3N}\)。严格配对先固定同一周期电压提升，令 \(\Delta_i = F_{1,i}-F_{0,i}\)，路径 \(F(s)=F_0+s\Delta\)；O(1) 的胞边跨越需同步记录整数分量，展示或输出时再取 \(\bmod 1\)。若 \(f_i'=f_i-n_i\)，则 \(t'_{ij}=t_{ij}+n_j-n_i\)，原边 Cartesian 位移保持。单独给每个原子 \(\Delta_i-\operatorname{round}\Delta_i\) 可能改变边规范。一般斜晶胞的 Cartesian 最短镜像应解 \(\arg\min_{n\in\mathbb Z^3}(d+n)M(d+n)^\top\)，不能用独立轴取整替代。FlowMM 的 FlatTorus01 对单位参数空间的 log/exp 测试仅验证该流形本身。

[周期实现](../cpu_tests/geometry_flow.py) · [FlowMM 原生环面代码](../official_repositories/flowmm/src/flowmm/rfm/manifolds/flat_torus.py)
