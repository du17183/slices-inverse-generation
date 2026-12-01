# C2 与相关工作及创新边界

文献核查日期 2026-11-22。GCD 已经用前缀合法性约束结构化生成。PICARD 已经在神经自回归生成中增量解析并拒绝不可接受的 token。Synchromesh 已经用语义层约束候选程式。Koo 等人已有自动机到动态词表掩码的构造和正确性分析。XGrammar 预编译和缓存 token mask，并处理约束引擎的效率。语法、解析与掩码的组合本身都有先例。[GCD](https://arxiv.org/abs/2305.13971) · [PICARD](https://aclanthology.org/2021.emnlp-main.779/) · [Synchromesh](https://arxiv.org/abs/2201.11227) · [Automata-based constraints](https://arxiv.org/abs/2407.08103) · [XGrammar](https://arxiv.org/abs/2411.15100)

NeuroLogic A*esque 使用基于未来约束满足性的估计和搜索。Grid Beam Search 已研究通过扩展搜索兑现词汇约束。C2 在固定单路径随机采样过程中，利用图端点计数直接判断覆盖的最低 token 用量，无需额外模型 rollout。C2 的编号空间、待补半边状态和周期边方向由 SLICES 表示决定。SLICES 公开原理与三段晶体重构应归给原作者。本项目旧 PGCD/M1-Reserve 也有覆盖下界，因此此处不能把边覆盖公式追溯为 P30 新发明。[NeuroLogic A*esque](https://aclanthology.org/2022.naacl-main.57/) · [Grid Beam Search](https://arxiv.org/abs/1704.07138) · [SLICES 原文](https://www.nature.com/articles/s41467-023-42870-7) · [P15 的历史归属](../../../p15_20261122/reports/P15_decision.md)

【数学推导】以状态签名 (phase,header 或 n/coverage bits/未完成端点) 为键，每个 token 的原 C2 允许条件是 r≥k，其中 r 为剩余预算，k 为与状态签名相关的整数门槛。分组排序 k 得到精确区间。若签名不变且 r 落在上一答案的同一闭开区间 [k_low,k_high)，所有真假判定不变，可复用掩码；若任何活动字段或区间变化，立即重算。对 C2，边全集与重复次数不进入 `allowed` 的选择函数，可以从掩码键排除。对 C3，EOS 依赖已形成边图，不能套用此键。该机制无未来 token 访问，无近似延迟。不同样本状态各自保存，跨样本仅共享只读结果。

【由数据推断】适合论文的是 **面向 SLICES 的动态端点与闭合预算约束控制器及其独立消融**。剩余预算区间复用给出具体正确性证明和工程收益，但仍与通用掩码缓存同属系统优化。端到端生产率中 CPU 并发、Transformer KV 与 C2 的贡献分别计量。若要声称超出领域适配的通用算法新颖性，需要与已有语义约束引擎或紧预算搜索做独立比较。

[区间实现](../src/mask30.py) · [消融与性能](P30_incremental_parser_performance.md)
