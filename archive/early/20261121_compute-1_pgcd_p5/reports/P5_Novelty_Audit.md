# PGCD P5 相关工作与创新边界

检索范围为可增量约束的自回归解码、前缀可达性/安全剪枝、分子图约束生成及晶体周期图生成。使用作者论文和项目。访问日期 2026-11-21。

| 工作 | 已实现或论文描述的机制 | P5 能归属的增量 |
| --- | --- | --- |
| PICARD | 自回归 SQL 的增量解析与候选拒绝 | 前缀状态、拒绝非法 Token 与有限 lookahead 是常见机制。[论文与代码入口](https://aclanthology.org/2021.emnlp-main.779/) |
| Grammar-Constrained Decoding | 正式语法可随输入变化，以允许 Token 集限制解码 | 语法、端点索引的可行掩码是其类比。[作者稿](https://arxiv.org/abs/2305.13971) |
| DOMINO、XGrammar | 解决词法与子词错位、解析缓存及语法 mask 开销 | 增量状态、Token 路径和掩码预计算属于已有思想。[DOMINO 论文](https://proceedings.mlr.press/v235/beurer-kellner24a.html) · [XGrammar 作者稿](https://arxiv.org/abs/2411.15100) |
| SELFIES、GraphAF | 分子表示的语义约束，或生成过程中用化合价等规则选择可行边 | 图上的局部硬约束已有先例。RAPG 只使用共用晶体终止器的图与词表条件，并直接计算尚需的边数。[SELFIES 作者论文](https://pubs.rsc.org/en/content/articlelanding/2023/dd/d3dd00044c) · [GraphAF 作者稿](https://arxiv.org/abs/2001.09382) |
| SLICES、MatterGPT | 周期图的字符串编码、原生验证与用性质条件生成字符串 | RAPG 的证明是原生端点所需普通循环、节点覆盖和轴支持在给定预算下的联合必要条件。[SLICES 论文](https://doi.org/10.1038/s41467-023-42870-7) · [MatterGPT 作者稿](https://arxiv.org/abs/2408.07608) |
| CGTransformer | 以晶体图序列和结构/化学规则约束自回归生成 | 本轮核查限于公开机制与 RAPG 邻近之处，对其他周期图方法不主张首创。[作者稿](https://arxiv.org/abs/2611.18303) |
| M1-Reserve 与 P2 coverage 版 | 覆盖预算、原生 M1 的补连通边与局部边可用性约束 | 循环与覆盖共用边预算的约束、原生轴支持见证距离是可区分的两个增量。索引与边耗尽检查已有物理边规则先例。[源码与统一口径](../audit/M1_Reserve_And_Terminator_Audit.md) |

【由数据推断】可写出一条明确的充分拒绝定理和受限反例，说明 A1 无法排除的前缀在某些预算下确定无解。已核查的工作不足以主张全球首创。3,000 条历史轨迹未出现上述新证书的实用增量，本轮证据不足以写作独立的生成算法收益。[新旧比较](P5_Technical_Report.md)

