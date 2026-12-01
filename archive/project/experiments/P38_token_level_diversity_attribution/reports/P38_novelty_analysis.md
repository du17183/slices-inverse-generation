# P38 文献定位 2026-11-23

【已直接核查】固定 C2 采用逐前缀的语法/覆盖掩码与局部重归一化。Grammar-Aligned Decoding 已明确建模局部掩码导致的概率偏差，并提出基于未来可满足概率的采样校正。P38 分开测量原模型、局部 Mask 和截断贡献及其三维读出，未实现 GAD 的未来合法性模型或其采样目标。[Grammar-Aligned Decoding](https://arxiv.org/abs/2405.21047) · [P30 冻结 C2](../../P30_constrained_curriculum/reports/P30_C2_algorithm_audit.md)

【已直接核查】Gumbel Counterfactual Generation 对序列模型定义 Gumbel-Max SCM，通过后验噪声推断构造对应已观察字符串的反事实。P38 固定一个历史前缀及已观察动作，生成两条**新**后缀随机流，分别对原动作与合法替代动作复用，另用 F0 独立重抽作比较。它是可重复的前缀条件干预，未恢复历史个体的潜在噪声。逐 Token 干预和配对随机数本身不是独立新算法。[Gumbel Counterfactual Generation](https://proceedings.iclr.cc/paper_files/paper/2025/hash/e15790966a4a9d85d688635c88ee6d8a-Abstract-Conference.html)

【已直接核查】SLICES 原工作和 MatterGPT 文献确立周期表示和生成框架；P18 已提供图事件和前缀因果可见性，P33 已证明精确 C2 路径局部概率等价，P37 测过自身前缀非法质量与整条成功的差异。P38 的新增证据来自相同模型与真实前缀上的逐层概率、固定掩码单词干预、两种结构度量与失败计数连接。物理有效性与 DFT 属性收益需要另外评价。[SLICES](https://doi.org/10.1038/s41467-023-42870-7) · [MatterGPT](https://arxiv.org/abs/2408.07608) · [P18 代码](../../P18_graph_attention_cpu/src/prefix_graph.py) · [P33 概率合同](../../P33_exact_speculative_decoding/reports/P33_distribution_equivalence.md) · [P37 前缀结果](../../P37_on_policy_distillation/reports/P37_student_constraint_transfer.md)

【由数据推断】若 P39 放行，独立算法贡献仍需显示在线可观测信号能将探索配置到有净收益的状态，并通过冻结 C2 与等预算固定探索对照。单事件提高几何距离、温度扫描或 Token 多样性均不足以作论文贡献判断。本轮定位为解码机制诊断与有边界的干预证据。[预写判据](../config/prereg.md)
