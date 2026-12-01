# 相关工作与可主张的新增部分

| 已有机制 | 已核查的实质 | 与 P62 的新增边界 |
| --- | --- | --- |
| AutoGraph / G2PT | 随机轨迹嵌入、BFS 或度数图序列、AR 生成 | SLICES 已声明节点与周期事件约束下的局部目标和统一 C0/C2 的消融。 |
| GraphRNN / GraphGen | BFS 缩小有效节点上下文、最小 DFS 编码规范化 | 本次既不重新编号节点，也不改图表示格式；目标是共享节点的完整周期边事件平均位置差。 |
| Cuthill–McKee / RCM | 用排序降低矩阵带宽及相关 profile | 本次目标是线性排列平均绝对距离，优化器是有界的相邻交换，未把标准 RCM 改名。 |
| Latent Sort | 学习排序，按表示空间改善序列压缩与图生成 | P62 单纯优化输入图事件，零参数，严格不读取推理目标。 |
| CGTransformer | ESG 用周期商图的重心嵌入和拓扑信息改变原子排序与晶体序列。 | TLS 只对既有 SLICES 的周期边发生顺序优化，保留节点、格基和原模型。宽泛的「晶体拓扑排序」已有直接先例。 |
| Order Matters / Graph Generation MLE | 排列隐变量、变分排序和重要性似然估计。 | 显式固定有限同构证书集，比较逐视图平均 CE 与结构概率和，同曝光、同视图。未引入推断网络或全阶等价类计数。 |

【由数据推断】相邻交换、遍历、LogSumExp 及等价隐变量均已有先例。P62 的候选贡献集中在固定周期边语义的可比适配和真实结构级收益证据。没有实证生成增量时，数学和工程成立只能归档为受控研究。

[GraphRNN](https://arxiv.org/abs/1802.08773) · [GraphGen](https://arxiv.org/abs/2001.08184) · [Cuthill–McKee](https://doi.org/10.1145/800195.805928) · [Latent Sort](https://arxiv.org/abs/2305.15562) · [CGTransformer](https://arxiv.org/abs/2611.18303)
