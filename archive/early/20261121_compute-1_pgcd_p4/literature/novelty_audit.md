# 相关研究与创新范围核查

查阅日 2026-11-21。限定检索对象为作者论文、正式出版页、作者代码和补充资料。查询包括 periodic graph rank conditioned generation、periodic bonding dimensionality、molecular crystal graph generation、periodic graph latent variable generation、dimensionality-aware crystal generation、conditional quotient graph generation、topology-conditioned crystal generation、crystal graph component-aware generation、graph homology guided generation，以及各项目名。单独查找开放仓库。下表的“未核查”表示本轮无法确认作者代码或指定功能。

| 相关工作 | 机制及代码 | 与 P4 的重叠 |
| --- | --- | --- |
| Larsen 等，2019，Definition of a scoring parameter to identify low-dimensional materials components | 对成键阈值变化给 0–3D 与混合成键分量评分，既有开源实现可查 ASE dimensionality。 | 直接覆盖成键维度、按分量分析及连接规则敏感性相关思想。不能把“可计算秩”作为算法创新。 [论文](https://doi.org/10.1103/PhysRevMaterials.3.034003) · [ASE 实现文档](https://ase-lib.org/ase/geometry.html#dimensionality) |
| Gao 等，2020，Determining dimensionalities and multiplicities of crystal nets | 直接在商图上用闭环像移求维度/重数。出版页代码和数据按请求提供。 | 与本轮精确分量维数同类；独立实现用于核查，无生成贡献。 [论文](https://doi.org/10.1038/s41524-020-00409-0) |
| Wang 等，2023，MAGUS | 在图论与机器学习辅助结构搜索中做维度识别，用户手册有 2D/3D 与分子等候选结构生成选项。仓库提示源码访问注册。 | 直接相关的维度目标搜索与周期图分解。未在已核查说明中确认其为 MatterGPT 的整数秩潜变量或 logits 剪枝。 [论文](https://doi.org/10.1093/nsr/nwad128) · [手册](https://jjxyzzw.github.io/downloads/MAGUS_manual.pdf) · [代码入口](https://gitlab.com/bigd4/magus) |
| Lyngby 与 Thygesen，2022，Data-driven discovery of 2D materials by deep generative models | 在筛选的 2D 数据上训练 CDVAE，事后用维度分析剔除失去层状形态的结构。论文专用处理流水线仓库未确认。 | 直接覆盖针对特定成键维度的生成任务与标签检验。单 2D 训练域不提供统一的四类秩采样器。 [论文](https://doi.org/10.1038/s41524-022-00923-3) |
| Xiao 等，2023，SLICES，和 Chen 等，2025，MatterGPT | 以周期商图的文本表达和 SLI2Cry 为基础，MatterGPT 可作双目标自回归生成。 | 原生解析、重建和性质条件已有；仅换一个条件 token 或重用图表示不构成独立方法。 [SLICES](https://doi.org/10.1038/s41467-023-42870-7) · [官方代码](https://github.com/xiaohang007/SLICES) · [MatterGPT](https://arxiv.org/abs/2408.07608) |
| CrystalFormer 与 WyFormer，2025 | 通过空间群、Wyckoff 词元或输入模型条件控制算子和生成分布。 | 结构离散条件已有高相关先例。成键秩和空间群表达的是不同对象，需要直接证实该额外标签可用。 [CrystalFormer](https://doi.org/10.1016/j.scib.2025.09.035) · [代码](https://github.com/deepmodeling/CrystalFormer) · [WyFormer](https://arxiv.org/abs/2503.02407) · [代码](https://github.com/SymmetryAdvantage/WyckoffTransformer) |
| CGTransformer，2026 预印本 | ESG 将周期商图与重心嵌入转为拓扑导向序列用于自回归生成和性质逆向设计。 | 最接近“周期拓扑感知属性生成”的框架。实验重叠限制了宏观创新表述。本轮已审机制未确认在其采样器进行四类精确闭环秩条件化。 [论文与代码声明](https://arxiv.org/html/2611.18303v1#S7) · [代码](https://github.com/Ky0Price/CGTransformer) |
| Okabe 等，SCIGEN，2025 在线 / 2026 卷期 | 扩散中加入蜂窝、kagome 等几何约束。 | 结构约束和拓扑基元控制已有。其可控基元与对 SLICES 的闭环秩控制有不同实现。 [论文](https://doi.org/10.1038/s41563-025-02355-y) · [代码](https://github.com/RyotaroOKabe/SCIGEN) |
| MolCrystalFlow，2026 | 以给定分子构象为输入预测周期分子晶体排列。 | 属于低成键维/分子条件的一类专用生成，未确认统一覆盖无机网络和分子晶体。 [论文](https://arxiv.org/abs/2602.16020) · [代码](https://github.com/Liu-Group-UF/MolCrystalFlow) |
| 曲面或框架拓扑生成，MOFDiff 2023/2024 与 From polyhedra to crystals 2026 | 前者用框架构建块和粗粒度扩散，后者按多面体拓扑生成后用周期图嵌入。后者源码仓库未核查。 | 可迁移分量或基元建模；固定类型的框架/拓扑生成不证明秩潜变量在当前数据有收益。 [MOFDiff](https://arxiv.org/abs/2310.10732) · [代码](https://github.com/microsoft/mofdiff) · [周期图嵌入论文](https://doi.org/10.1039/D5CE01176K) |

【由数据推断】本轮未找到同时满足同一 MatterGPT 双性质接口、0–3 闭环精确秩作为监督、保留可变分量并有同预算效应验证的直接复现。也未核实统一分子/网络秩条件生成，以及以分量数为显式控制的直接 MatterGPT 工作。当前文献已覆盖周期秩计算、维度特定生成、拓扑引导与显式晶体条件。任何更窄的新颖性仍需进一步查重和同预算结果支撑。
