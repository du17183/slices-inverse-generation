# 结构表示文献证据

访问 2026-11-25。成本为算法量级，不冒充 GPU·h，公开源码与权重分别核查。没有运行任何作者模型。

| 论文 | 数学机制、结构、任务和目标 | 代码、成本、权重及与历史的区别 |
|---|---|---|
| Deep Sets，NeurIPS 2017 | ρ(Σφ(x)) 集合不变，集合统计与点云 | 聚合线性于元素，公开作者实验代码，权重未核查。适合作组成或节点集合强控制。[论文](https://papers.neurips.cc/paper/6931-deep-sets.pdf) · [作者代码](https://github.com/manzilzaheer/DeepSets) |
| Janossy Pooling，ICLR 2019 | 平均顺序敏感网络的置换输出，k 阶或采样近似，整数序列与图节点分类 | 精确阶乘，抽样依视图数。作者代码基于 PyTorch 0.4/Python 2.7，权重未核查。普通序列平均已有先例。[论文](https://openreview.net/pdf?id=BJluy2RcFm) · [作者代码](https://github.com/PurdueMINDS/JanossyPooling) |
| Relational Pooling，ICML 2019 | 图与编号对置换求平均，图分类和同构表达力 | 完整置换成本高，作者训练仓库可访问，权重未核查。可启发局部轨道，输入限定为已观察图。[论文](https://proceedings.mlr.press/v97/murphy19a.html) · [作者代码](https://github.com/PurdueMINDS/RelationalPooling) |
| Gauge CNN，ICML 2019 | 各局部图表的纤维按群表示变换后卷积，球面任务 | 依局部帧数、核和通道。作者训练代码及权重未核查。电压图需要离散整数群与字母表交集。[论文](https://proceedings.mlr.press/v97/cohen19d.html) |
| Frame Averaging，ICLR 2022 | 对等变帧平均基础函数，图和 3D 任务 | O(帧数) 次骨干，作者仓库可访问，权重未核查。帧必须从已见节点构造。[论文](https://openreview.net/pdf?id=zIUyj55nXR) · [作者代码](https://github.com/omri1348/Frame-Averaging) |
| Equivariant Frames，ICML 2024 | 连续规范化的反例及概率加权帧，讨论 SO/O/Sn | 枚举或采样，作者提供 MNIST 点云演示，权重未核查。局部对称多解须保留轨道或拒绝对齐。[论文](https://proceedings.mlr.press/v235/dym24a.html) · [作者代码](https://github.com/jwsiegel2510/Sn-invariant-weighted-frames) |
| Graphormer，NeurIPS 2021 | 图最短路和边路径编码进 Attention bias，OGB/PCQM4M | O(n²) 交互，有作者模型及训练源；权重未下载。与 P18 机制重叠。[论文](https://arxiv.org/abs/2106.05234) · [源码](https://github.com/microsoft/Graphormer) |
| Matformer，NeurIPS 2022 | 周期像几何距离用于周期不变量，MP/JARVIS 属性 | 成本依已知结构的图边数。读了 pyg_att.py，权重未核查。完整几何不能作为前缀输入。[论文](https://arxiv.org/abs/2209.11807) · [源码](https://github.com/YKQ98/Matformer) |
| FAENet，ICML 2023 | 周期 3D 点云随机帧/平均，结构属性和能量力 | 多帧有额外成本，作者实现已取，权重未核查。与电压图的局部重编号不同。[论文](https://proceedings.mlr.press/v202/duval23a.html) · [源码](https://github.com/vict0rsch/faenet) |
| IRM，2019 预印本 | 不同环境共享最优分类器，合成与 Colored MNIST 检测伪相关 | 多环境梯度及惩罚，作者提供合成实验代码，权重未核查。可用于组成环境控制，不能代替变换合同。[论文](https://arxiv.org/abs/1907.02893) · [作者代码](https://github.com/facebookresearch/InvariantRiskMinimization) |
| CPC，2018 预印本 | 因果上下文预测未来表示，LibriSpeech、ImageNet、书籍语料和强化学习任务 | 负例数增成本，原文对应训练代码和权重未核查。未来表示目标易与 P20、P50 重叠，B 线只研究当前事件。[论文](https://arxiv.org/abs/1807.03748) |
| MaskGAE，KDD 2023 | 从部分图预测被隐藏边，节点和链路任务 | 共享 GAE 与采样边，作者代码已取，权重未核查。直接换成 SLICES 不足以区分 P53/P54。[论文](https://arxiv.org/abs/2205.10053) · [源码](https://github.com/EdisonLeeeee/MaskGAE) |

[已核查代码的 commit、文件和 SHA](../literature/source_manifest.json)
