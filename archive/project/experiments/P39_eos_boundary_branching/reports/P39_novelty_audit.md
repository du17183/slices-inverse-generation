# P39 生成算法新颖性核查

核查于 2026-11-23。重点检索 diverse decoding、diverse beam、stochastic beam、tree branching、lookahead、EOS decision/termination、adaptive inference、quality-diversity 与 grammar constrained branching。以下为作者原文或正式实现。

| 技术族 | 已有机制 | 与固定 EBBD 的关系 |
| --- | --- | --- |
| Diverse Beam Search、diverse decoding | 按不同组或同父节点的兄弟项施加多样性分数 | 都将计算分给多个序列，EBBD 在一个 SLICES 终止边界固定分配停止与继续两个候选，后续不维护 beam |
| Stochastic Beam Search | 用 Gumbel-Top-k 从原全序列分布无放回抽样 | B2 有意更改两候选的抽样分层权重。它无法声明原生分布精确，也不等于不放回抽样 |
| Beam、best-first、EOS-aware search | 终止假设进入完成队列，非 EOS 假设继续，通常按模型分数竞争 | 同前缀下同时保留终止和继续已有实现。固定要求各留一个属于特定结构状态下的分配，停止/继续枚举本身新颖性弱 |
| Tree-based Search | 递归扩展候选和评估状态，可回溯 | P39 一次性分叉、两个候选全部保留，未改进通用树搜索 |
| Lookahead 与 exact speculative decoding | 批量验证潜在序列或保持目标分布地加速采样 | P39 条件采样改变输出分布。P33 的精确投机性质不继承 |
| Adaptive computation | 依据 token 信心动态选择模型操作数/层数 | 固定 P39 分支没有动态预算分配；EOS 概率若要作门控，须用新数据证明有选择价值 |
| MAP-Elites | 描述符格子中的高质量候选档案与选择 | P39 不依据几何或代理得分选择分支。几何是事后指标 |
| Grammar-Aligned Decoding | 估计未来可满足率以更接近按整序列语法条件化的分布 | EBBD 沿用局部 C2 mask，不拟合未来合法性，也不优化其目标分布 |
| EOS Decision and Length Extrapolation | 研究 EOS 对长度外推的影响 | 终止机制已被单独研究。P39 的观察对象是 SLICES 编码经冻结后端读出的三维结构 |

来源 [Diverse Beam Search](https://arxiv.org/abs/1610.02424) · [Diverse Decoding](https://arxiv.org/abs/1611.08562) · [Stochastic Beams](https://proceedings.mlr.press/v97/kool19a.html) · [Best-First Beam Search](https://aclanthology.org/2020.tacl-1.51/) · [Transformers BeamSearchScorer](https://huggingface.co/docs/transformers/v4.39.3/en/internal/generation_utils#transformers.BeamSearchScorer)

来源 [Tree of Thoughts](https://arxiv.org/abs/2305.10601) · [Lookahead Decoding](https://proceedings.mlr.press/v235/fu24a.html) · [Speculative Decoding](https://arxiv.org/abs/2211.17192) · [CALM](https://arxiv.org/abs/2207.07061) · [MAP-Elites](https://arxiv.org/abs/1504.04909) · [Grammar-Aligned Decoding](https://arxiv.org/html/2405.21047) · [EOS Decision](https://arxiv.org/abs/2010.07174)

【由数据推断】有限核查未找到在 SLICES 合法闭合边界强制两个分支、用三维结构匹配并区别同前缀重抽与完整独立重抽的同设置实验。它可定位为 SLICES-aware EOS Boundary Branching Strategy 的受控验证。只有经先验预算门控、固定双分支和独立采样等预算外部对照获得净收益，才具备单列算法贡献的依据。有限检索不足以证明首创。[预写规则](../config/prereg.md)
