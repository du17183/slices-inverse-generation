# SLI2Cry P6 相关工作定位

核查日期 2026-11-21。采用论文与作者或软件维护方公开来源。

| 工作 | 已有机制及代码 | 当前可迁移部分、贡献边界 |
|---|---|---|
| Xiao 等，SLICES，2023 | 周期商图的对称不变字符串，三段式 SLI2Cry。论文实验基于早期 SLICES/M3GNet，公开代码。 | P6 匹配 v4.0.2 已发布目标。解析反向与常量复用可直接替换 Stage 2 热路径，不能把原有 GFN-FF 约束和重心嵌入写成增量。[论文](https://www.nature.com/articles/s41467-023-42870-7) · [v4.0.2](https://github.com/xiaohang007/SLICES/tree/v4.0.2) |
| Eon，Euclidian embeddings of periodic nets，2011 | 周期网 cycle/cocycle 的欧式嵌入和度量表示。未核查独立原作实现。 | P6 的仿射变换建立在线性嵌入上。机制贡献仅能归于对 v4 目标与链式求导的具体实现。[原文](https://doi.org/10.1107/S0108767310042832) |
| Spicher 与 Grimme，GFN-FF，2020 | 高效拓扑驱动的通用力场及原子结构优化，开源 xtb 路线。 | P6 只读取冻结 GFN-FF 几何目标，梯度作用于二次内积和排斥代理。没有对原子力场程序反向。[论文](https://doi.org/10.1002/anie.202004239) · [xtb](https://github.com/grimme-lab/xtb) |
| Spicher 等，Periodic GFN-FF，2021 | 周期力场对坐标与应变的解析二阶、物理项筛选。论文标明实现，原论文对应代码开放状态本轮未核查。 | 证明晶格/坐标导数已有先例。其目标是实际力场，P6 是固定拓扑目标的非重心嵌入。[论文](https://doi.org/10.1021/acs.jctc.1c00832) |
| Packwood 等，Universal preconditioner，2016 | 由局部邻域形成稀疏度量，预条件 L-BFGS；ASE 有开源实现。 | 有力的参照是从真实周期自由度建立预条件。P6 的 Jacobi 残差缩放及局部图本身均不足以主张新优化理论。[论文](https://arxiv.org/abs/1604.02570) · [ASE](https://ase.gitlab.io/ase/ase/optimize.html) |
| Schoenholz 与 Cubuk，JAX MD，2020 | 可微粒子动力学、周期域、自动微分和邻居支持，代码开源。 | 对 v4 目标的 AD 适合作同一数学下的工程对照。它不能解决原生硬截断的导数不存在问题。[原文](https://arxiv.org/abs/1912.04232) · [代码](https://github.com/jax-md/jax-md) |

【由数据推断】领域已有解析坐标/晶胞导数、图嵌入、稀疏预条件和 AD。P6 可独立复核的增量是同一 v4.0.2 几何目标的**分支等价解析梯度**、去全 Gram 的索引计算及由观测得出的运行/质量边界。普通缓存和更换优化器作为工程对照。若需主张独立算法贡献，仍需有新可证的分块求解或可控非光滑策略，并通过独立结构验证。公开检索没有提供全球首创证据。

