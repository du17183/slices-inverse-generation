# P102 P96 弧方程、节点位移与真实观测

## 冻结后端的三个系统

1. **弧方程。** 归一边槽共 m，关联矩阵 D 的行为 −eᵤ+eᵥ，自环全零。v 为 m×3 的周期像表。取商图生成森林，以非树边基本环组成 C，满足 CD=0。D₋ 去掉每个分量根对应列。P96 实际做 A_arc U=b_arc，其中 A_arc 由 C 和 −D₋ᵀ 纵向叠加，b_arc 由 Cv 和零块纵向叠加，U 为 m×3 的分数弧。树边 n−k，基本环 m−n+k。环基在非树边槽各有独立主元，余行张成与环空间正交的梯度空间，所以标量秩为 m，三个坐标副本合计秩 3m。旧后端把断连图的 RHS 多建 k−1 行，P96 修复的是这处维度合同。 [P96 forest_system 与 solve](../../P96_component_aware_backend_repair/src/matrix_solver.py)
2. **节点关联式。** 给定规范弧 U，求 Dq=U−v。rank D=n−k，核由各商分量指示向量张成。固定一个全局原点后，纯分量相对平移子空间为 3(k−1)。若实际各分量内部形状和共同非退化晶胞均已固定，且没有跨分量约束，这就是剩余自由度。裸图上还欠缺内部形状和晶胞，故它只是一部分。 [P96 分量参数族](../../P96_component_aware_backend_repair/src/component_reconstructor.py) · [P74 周期子群计算](../../P74_disconnected_graph_reconstruction_audit/src/matrix74.py)
3. **观测方程。** X 的 n+3 行保存节点笛卡尔坐标与共同晶格 L。给定边向量时加 X[v]−X[u]+tₑL=yₑ，给定锚点或晶胞时加对应行。独立跨分量偏置同理。无绝对锚时加全局原点规范。H X=Y 的解写作 X=X₀+NW，其中 W 是自由坐标，N 为右核。原 199 个输入只有全局原点这条规范，标量秩 1、笛卡尔秩 3、余 3(n+2) 个表征自由度。重心坐标和规范弧单独保存，不作测量。 [P96 观测求解](../../P96_component_aware_backend_repair/src/geometry_constraints.py)

## 非线性距离和局部证书

有真实边长时用 fₑ=‖xᵥ−xᵤ+tₑL‖²−dₑ²=0。固定周期像分支，令 wₑ=xᵥ−xᵤ+tₑL，则 δfₑ=2wₑ·(δxᵥ−δxᵤ+tₑδL)。在可行点按声明的单位、规范与晶胞合同分析 Jacobian 的秩、奇异谱与条件数。最近像切换时须分支检验。三个共面中心可得到镜像两解，两解同时可局部满秩。固定有标记的外部几何后，第四个独立非共面中心可区分两解。

连通分支另外使用 GFN-FF 目标、L-BFGS-B 和势模型精修的优化先验。其受限优化一般非线性，返回一个优化代表与输入观测的唯一性是两个不同核验。 [P96 四球求解](../../P96_component_aware_backend_repair/src/distance_geometry.py) · [冻结重构分流](../../P96_component_aware_backend_repair/src/reconstruction_backend.py) · [局部与全局的应力条件](https://arxiv.org/html/0710.0926)
