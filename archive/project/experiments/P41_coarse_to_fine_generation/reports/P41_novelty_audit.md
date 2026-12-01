# P41 层次化生成机制去重

核查日期 2026-11-23（Asia/Shanghai）。依据下面的论文原文／作者项目与项目内冻结源码，检索覆盖层次自回归、coarse-to-fine、graph-to-sequence、潜计划、VQ、cVAE、分子图两阶段、序列规划和晶体先验。该范围查到结构先验与局部生成的先例，未核查到完全相同的 MatterGPT 节点数／周期边密度二元计划后接原 C2 的实现。此范围内的未发现不能作为首创证明。

| 方法／证据 | 已实现机制 | 与本轮关系 |
|---|---|---|
| Jin、Barzilay、Jaakkola 的 HierG2G，ICML 2020 | 分子图分解成基元层次，再分层组装，与细粒度原子连接共同表示。作者训练脚本公开 | 支持全局结构先验。其细粒度对象是分子图，不是 SLICES 周期商图；输出可用 SMILES 序列化不表示子模型直接解码 SMILES。 [论文](https://proceedings.mlr.press/v119/jin20a.html) · [代码](https://github.com/wengong-jin/hgraph2graph) |
| Tu 和 Coley 的 Graph2SMILES，JCIM 2022 | 已知反应输入图，经图编码器与 Transformer 解码得到 SMILES；作者代码提供训练和预测入口 | 图→序列模块可借，原任务已有输入图。给定形成能的逆向任务必须先得到计划，部署只能消费由请求可得的变量。 [论文 DOI](https://doi.org/10.1021/acs.jcim.2c00321) · [作者仓库说明](https://github.com/coleygroup/Graph2SMILES) |
| Hierarchical Text Generation with Latent Plans，TACL 2022 | 可学习的潜计划控制接下来的文本段落，先决定内容再局部生成 | “学习后再执行的结构计划”已有序列方法先例。可借没有测试真计划的 prior／oracle 对照。 [论文](https://aclanthology.org/2022.tacl-1.40/) |
| Plan-then-Generate，EMNLP Findings 2021 | 数据到文本任务中先构造内容计划，再由生成器读取它 | 阶段隔离和计划控制并非本轮原创，周期图闭合和等预算生成才是需单独检验的部分。 [论文](https://aclanthology.org/2021.findings-emnlp.76/) |
| Sohn、Lee、Yan 的 Conditional VAE，NeurIPS 2015 | 条件先验和训练后验配合，低维隐变量改变输出分布 | 对应随机潜计划的理论表达。P41 计划是可监督的离散计数、无新隐编码器或 ELBO。 [论文](https://papers.nips.cc/paper/2015/hash/8d55a249e6baa5c06772297520da2051-Abstract.html) |
| Taming Transformers，CVPR 2021、VAR，NeurIPS 2024 | VQ 压缩后自回归建模，VAR 用由粗到细的次尺度预测 | 共有分步分解思想。P41 不构造新的量化字典或从视觉权重迁移，继续使用 183 类 SLICES 解码。 [Taming 论文](https://arxiv.org/abs/2012.09841) · [Taming 代码](https://github.com/CompVis/taming-transformers) · [VAR 论文](https://arxiv.org/abs/2404.02905) · [VAR 代码](https://github.com/FoundationVision/VAR) |
| CDVAE，ICLR 2022 | 从晶体潜量先预测原子数、晶格尺度和组成，再初始化和通过周期扩散细化 | 明确已有“先预测规模再生成结构”的晶体先例。P41 的粗标签是周期边记录密度，局部生成器是冻结的 SLICES AR。 [论文](https://people.csail.mit.edu/tommi/papers/Xie_etal_ICLR2022.pdf) · [代码](https://github.com/txie-93/cdvae) |
| CrystalFormer，Science Bulletin 2025 | 原生概率因式分解先空间群，再预测 Wyckoff/元素/自由坐标，最后晶格；作者模型卡列训练与发布资产 | 是先全局类别再局部晶体的直接竞争先例。P41 使用目标形成能与晶系推断粗计数，不直接产生 Wyckoff 模板或连续坐标。 [论文](https://doi.org/10.1016/j.scib.2025.09.035) · [官方实现](https://github.com/deepmodeling/CrystalFormer) |
| SGEquiDiff，NeurIPS 2025 | 自回归采样 Wyckoff、元素及对称不等价原子数，随后做空间群等变坐标扩散 | 更近的结构计划→几何先例。显式节点数本身缺少新颖性；SLICES 的周期多边、端点序列闭合与等预算是本项目特定问题。 [论文](https://arxiv.org/abs/2505.10994) · [代码](https://github.com/rees-c/sgequidiff) |
| Orbitol，2026 预印本 | 给定空间群和占据的 Wyckoff 位置，用轨道 token 生成元素、自由坐标和晶格，代码仓库此次未核查 | 区分“给定/抽取对称模板”和“按形成能学到一个节点—边计划”。不能仅以两阶段为创新。 [论文](https://arxiv.org/abs/2610.30086) |
| MatterGPT | 原作者 arXiv 和冻结 v4.0.2 源码都走属性及晶系条件的下一 Token 预测 | 未发现冻结 checkout 的 checkpoint 有原生 plan 接口。继续可复用 backbone、Tokenizer、首 EOS 与 C2；真正的 M2 需训练新计划支路。 [作者论文](https://arxiv.org/abs/2408.07608) · [冻结接入审计](P41_plan_decoder_interface.md) |

【由数据推断】普通属性 c 是任务输入，结构计划 z 则由 p(z|c) 先抽样后作为后续局部解码变量。同一 c 可采不同 z。同标签只参与训练或评价时属于辅助任务，部署实际传入后才有可检验的生成机制。现有材料方法已覆盖原子数或结构模板预测，能借用 HierG2G／Graph2SMILES 的设计思路和小型模板实现；外域模型权重未用。P41 的正结果停在预测，而 M0 在周期标签阶段数学上没有区分力。当前应定位为有约束的算法可行性试验。 [条件增量](P41_condition_increment_analysis.md) · [停止判定](P41_decision.md)
