# NequIP 对照

历史生成件中的 BaS 和 Ag₂S₂ 已是 SLI2Cry 的 Stage 3 端点。旧 `nequip-s+l` 用 OAM-S 优化，再用 OAM-L 读取能量。归档没有四个与本轮都同起点的旧优化轨迹，旧配对只用于追溯。本轮重新用原编译权重，以同一 P12 起点做 OAM-S 单点与两种弛豫。OAM-L 另外提供 E/F/S 固定状态核查。第一试跑日志错误发生在实际迈步前，保留三个失败，只复跑了三条失败弛豫。

联合端点比较中，Si、NaCl 和 BaS 与两套 MatterSim 都匹配，NaCl / BaS 的体积差达到约 2.65%–3.56%，仍可见定量偏差。Ag₂S₂ 两套 MatterSim 与 OAM-S 均不匹配。1M、5M 相对 OAM-S 的体积差分别为 +7.20%、+4.14%，原子序号固定的 PBC RMSD 分别为 0.245、0.202 Å。两套 MatterSim 端点彼此通过匹配。保留 OAM-S 作为异常复核能发现高风险结构、压力差和构型分岔。Ag₂S₂ 的真实局部极小值仍待 DFT 校准。

两种 NequIP 编译件为 CPU FP32。实测时间可用于估算当前部署成本，硬件和实现差异使 CPU/GPU 时间无法归因于模型架构速度。

[历史收据](../audit/historical_nequip_and_proxy_receipts.csv) · [恢复前失败](../audit/attempt_001/nequip_failed/) · [同起点结果](../relaxation/summary.csv) · [等价矩阵](../dft_comparison/geometry_comparison.csv)

BaS 和 Ag₂S₂ 的历史 Stage 2 CIF 亦已归档。固定 SLICES 源码在 `to_structures` 将 Stage 2 的结构传给 `relax`，随后把 Stage 3 作为终态返回。Stage 3 与 P13 输入逐字节相同。Stage 2 是历史弛豫入口的可追溯几何，优化器内部可能的处理仅从源码恢复。 [Stage 2–3 文件哈希](../audit/historical_geometry_lineage.csv)
