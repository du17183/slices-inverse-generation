# 成熟算法和对照边界

来源核对日 2026-11-27。以下为第一方实现、原论文或作者维护文档。

SLI2Cry 的原论文采用重心初值、GFN-FF 几何目标和势模型精修。它自身引入几何先验，可作为同输入比较的主要系统基线。论文采用的精修器与本地冻结版本不同。 [论文](https://www.nature.com/articles/s41467-023-42870-7) · [作者代码](https://github.com/xiaohang007/SLICES)

Systre 把周期网的重心放置用于拓扑归一及对称，适合核对环和拓扑，并可对照规范化组件嵌入。拓扑放置没有补上独立分量的实验几何。 [GAvrog 官方实现与发行](https://github.com/odf/gavrog/releases) · [原理和应用](https://journals.iucr.org/a/issues/2009/02/00/sh5079/)

PyXtal 使用空间群、Wyckoff 位点、化学计量与距离下界构造候选。分子包装需要已知分子对象、体积或晶胞以及允许的对称条件。它只适用于明确能获得这些输入的子集。 [算法文档](https://pyxtal.readthedocs.io/en/latest/Algorithm.html) · [实现](https://github.com/MaterSim/PyXtal)

GAtor 和 Genarris 代表刚性片段或分子晶体在外部目标下的全局搜索，前者的原论文包含 DFT 优化和重排名。若未来取得分量结构及可信能量，有针对性的等算力候选比较才公平，不能把真实测试几何给任一算法当作输入。 [GAtor 原文](https://arxiv.org/abs/1802.08602) · [作者实现入口](https://www.noamarom.com/software/gator/) · [Genarris 原文](https://arxiv.org/abs/1803.02145)

【由研究设计推断】最直接成熟对照是相同硬观测下的锚定最小二乘，耗时与几何误差都可比。P75 此解本身即该基线。成熟包装搜索的输入当前未齐全，本轮只核对合同和源码。
