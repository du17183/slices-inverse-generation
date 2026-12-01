# P8 相关方法与论文定位

访问日期 2026-11-21。以原作者论文为主，未使用非官方结果给 P8 补充效应。

| 相关工作 | 与本实验的边界 |
| --- | --- |
| Pearlmutter，Fast Exact Multiplication by the Hessian（1994） | 矩阵自由 HVP 已有基础。P8 是对固定邻接、分段原生 SLI2Cry 目标进行同支路实现与交叉核验。[论文](https://doi.org/10.1162/neco.1994.6.1.147) |
| Jin 等，How to Escape Saddle Points Efficiently（2017） | 随机扰动可使连续方法离开鞍点。其收敛理论的光滑性和更新仍与周期盒限制、严格 LJ 跳变的 SLI2Cry 有差距，P8 直接用一次扰动续跑作可证伪对照。[论文与代码链接入口](https://proceedings.mlr.press/v70/jin17a.html) |
| Royer、O’Neill、Wright，Newton-CG（2018/2020） | 用显式负曲率方向推进不定目标的经典方案，原文以光滑无约束为主。P8 只测试在严格自由面的向量，双向周期几何保护并不转移其理论保证。[论文](https://arxiv.org/abs/1803.02924) |
| Royer 等，Detecting negative eigenvalues（2022） | 近似 Hessian 的负特征值检测有专门数值方法。P8 的有限差分噪声和短 Lanczos 判断只是实际实现与检验，非首创。[作者稿](https://arxiv.org/abs/2206.05318) |
| SLICES，Xiao 等（2023），及本地 P7 | 原生周期图嵌入及 GFN-FF 目标保持。P7 已有显式自由面负曲率与路径护栏，P8 的增量是矩阵自由 HVP/短谱找方向、对随机扰动的逐结构等续跑检验，以及放在终点的低频触发。[SLICES](https://www.nature.com/articles/s41467-023-42870-7) · [P7](../../20261121_compute-1_sli2cry_p7/reports/P7_GO_STOP_Decision.md) |

【由数据推断】可形成一项可复现的数值诊断与否证，包括证明真实周期图目标上的可行鞍点，以及不依赖难结构后验筛样的扰动对照。不能仅以库组合证明新优化理论、优于扰动的机制或改善材料物理质量。

