# P9 查重与文献定位

文献与官方代码页面核查日期 2026-11-21。表内“未见”限定于所列论文及作者资产。DFT 栏描述作者报告。

| 方法与年份 | 机制 | 开源入口 | 不确定性、Pareto | 实际验证与 P9 区别 |
|---|---|---|---|---|
| MatterGPT，2024 预印本 | SLICES 的自回归生成；条件向量接入，直接双性质目标 | SLICES 与作者数据 | 未见在候选批次用校准不确定性或显式 Pareto 优化 | 论文报告少量生成件 DFT。双目标带隙/形成能已是作者任务，复跑本身没有独立算法增量。 [原文](https://arxiv.org/abs/2408.07608) · [作者仓库](https://github.com/xiaohang007/SLICES) · [数据](https://zenodo.org/records/16879675) |
| MatterGen，2025 | 原子类型、坐标、晶格扩散；可微调适配多条件 | 官方 Microsoft 仓库 | 未见用预测器不确定性进行候选级预算调度；多性质示范非显式 Pareto 算法 | 包含 DFT 与合成示范。P9 不改生成器，固定候选池离线选择。 [Nature](https://www.nature.com/articles/s41586-025-08628-5) · [源码](https://github.com/microsoft/mattergen) |
| GenMS，2024 | 语言→组成→扩散结构分层树搜索，GNN 评分；讨论代理投机与计算量 | 作者页面与论文可读，完整可执行发布未核查 | 多目标启发式，未见校准不确定性或 P9 形式 Pareto 批次 | 对自己的部分产物做 DFT，对照 DFT 有缺口。层级候选搜索与防投机已有先例。 [原文](https://arxiv.org/html/2409.06762) · [项目](https://generative-materials.github.io/) |
| SHAFT，2024 预印本 / 2026 期刊 | 用 GFlowNet 分层探索空间群、晶格、原子 | 作者 GitHub，论文称含数据与 DFT 优化结构 | 有性质及对称性、多样目标，校准不确定性与显式 Pareto 批次未见 | 含 DFT 优化结果。复用对称原型作多样性约束不足以声明新机制。 [原文](https://pubs.rsc.org/en/content/articlehtml/2026/dd/d4dd00392f) · [代码](https://github.com/ngminhtri0394/SHAFT) |
| NextCrystal，2026 | 由已知化学计量生成 Wyckoff 位点规则，受限束搜索与约束扩散 | 已查作者期刊页及标题加 GitHub 检索，完整源码地址未核查 | 关注晶体结构预测及对称性，未见两连续性质 Pareto 或误差校准 | HfO₂ 多晶型重发现做统一第一性原理松弛匹配。可比之处是材料约束利用，区别是固定已知化学计量的 CSP。 [原文](https://cpl.iphy.ac.cn/en/article/id/8911e49d-844b-459a-b155-6b50987da02c) |
| SLICES，2023 | 周期拓扑到字符串，SLI2Cry 三阶段重建和独立材料筛选 | 同上游项目 | 未见本文相同的校准不确定性 / Pareto 门 | 论文的 MP-20 94.95% 来自筛过的已知结构及宽松匹配，与 P9 无标签生成重建率有不同分母。 [Nature Communications](https://www.nature.com/articles/s41467-023-42870-7) |
| MatInvent，2025 预印本 | 生成、奖励、筛选、经验回放及强化微调，多目标奖励 | 官方仓库及模型 | 非 P9 的离线 UQ 排序；多目标奖励本身已有 | 部分奖励/验证依赖 DFT，其他是 ML/经验。用于说明偏好和奖励投机的先例，冻结模型无调参的对照需分开。 [原文](https://arxiv.org/html/2511.03112v1) · [代码](https://github.com/schwallergroup/matinvent) |
| MatterGPT cold metals，2026 | 条件化、重建、对称/新颖性过滤、DFT 级联 | DOI 指向作者数据与代码 | 未见 P9 的 UQ+Pareto 排序 | 真正 DFT 与少量高保真后续评估；筛选与重建级联也已出现。 [原文](https://www.sciencedirect.com/science/article/pii/S0264127526013511) · [作者资产](https://doi.org/10.5281/zenodo.18981860) |
| Targeted materials discovery using Bayesian algorithm execution，2024 | 把材料目标定义为待提取信息，比较 Pareto 相关 BO 采集函数 | 论文列出实现与对照资产，未在本地复跑 | 使用 UQ 和 Pareto | 材料方面的多目标 BO 已有直接先例。P9 A6 只实现单批且固定池的 qEI 对照。 [原文](https://www.nature.com/articles/s41524-024-01326-2) |
| qNEHVI，2021；多信息源材料 BO，2020；未知约束 BO，2014 | 批量超体积改进，按评估成本选择信息源，或约束与目标分开观测 | 前两项的论文、未知约束原始方法，未在本地复跑 | 可容噪声、批量、多目标或成本 | 成本和重建成功概率做权重的一般思想有先例。材料专用机制需给出可观测的周期图作用及配对消融。 [qNEHVI](https://papers.nips.cc/paper/2021/hash/11704817e347269b7254e744b5e22dac-Abstract.html) · [多信息源](https://pubs.rsc.org/en/content/articlepdf/2020/mh/d0mh00062k) · [约束 BO](https://proceedings.mlr.press/r12/university14b.html) |
| Varivoda 等，2022 预印本；Romano 等，2019 | 材料回归 UQ Benchmark；条件分位数与 split conformal | materialsUQ 与论文 | 有 UQ、无晶体生成 Pareto | 集成分歧与 conformal 不是创新点，边际覆盖不能替代 OOD 攻击测试。 [材料 UQ](https://arxiv.org/abs/2211.02235) · [代码](https://github.com/usccolumbia/materialsUQ) · [CQR](https://proceedings.neurips.cc/paper/2019/hash/5103c3584b063c431bd1268e9b5e76fb-Abstract.html) |

【由数据推断】P9 实测支持保留基本性质评分作筛选基线。由于平权 Pareto、UCB、分散、单批 BO 均未达到预设主差值，普通方法组合在本数据上没有独立算法成效。唯一尚可单独辨别的研究问题是基于不变周期图等价类的分阶段验证预算分配，关键同时依赖独立真值、重建失败标签和成本。该问题有重建档案证据，但目前没有收益验证。 [候选假设](../reports/P9_Algorithm_Proposal.md)
