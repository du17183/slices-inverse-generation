# P42 残差、条件晶体生成和检索先例

访问日期 2026-11-23（Asia/Shanghai）。已核查作者论文、发布页与可访问的作者仓库。精确训练脚本或权重未能核实时，候选卡明确标注。以下是针对用户要求的五类问题做的有限检索，不能作为首创认证。 [逐条作者资源](../data/literature_registry.tsv)

| 类别 | 可核查先例 | 本轮所处位置与可主张边界 |
|---|---|---|
| 残差学习 | ResNet 通过捷径学习相对恒等映射的残差。Δ-ML 用低成本量子计算的输出作参考，再学习到较高理论级别的分子性质差 | 已有加性残差学习。P42 参考是只见组成的 OOF 统计回归，标签差未验证为真实结构能或理论级差。即便实现加一层残差条件，也不构成机制原创。 [ResNet](https://arxiv.org/abs/1512.03385) · [Δ-ML](https://arxiv.org/abs/1503.04987) |
| 条件残差生成 | cVAE 对条件先验/后验联合建模，Prefix-Tuning 复用冻结语言模型接连续前缀，DiT 将条件作为层内调制 | 这些给出潜生成/注入的方案。同 C 下把 e 改写成 e−f(C) 是可逆平移。独立贡献至少要证明强对照下的同组目标控制或计算增量。当前没有合格监督。 [cVAE](https://papers.nips.cc/paper/2015/hash/8d55a249e6baa5c06772297520da2051-Abstract.html) · [Prefix-Tuning](https://aclanthology.org/2021.acl-long.353/) · [DiT](https://arxiv.org/abs/2212.09748) |
| 分子／图生成 | HierG2G 按分子基元分层后组装。原始分子图训练可参考，但周期边和多重平移未在该设计中定义 | “给定条件生成结构”与层次化图已存在。相同分子式内的能量排序需要配对理论口径。没有发现本次查阅的分子代码直接解决 SLICES 同组成形成能残差。 [HierG2G](https://proceedings.mlr.press/v119/jin20a.html) · [作者代码](https://github.com/wengong-jin/hgraph2graph) |
| 表示解耦 | FactorVAE 对聚合后验控制总相关性，InfoGAN 用可辨潜代码，SimCLR 用多视图对比 | 同一元素比例可能隐含真实晶体规律，强制独立可能删去可学习结构。P20 以同结构视图训练时已发现组成捷径。P42 用配方留出下的几何含氧 AUROC 检查同一问题。 [FactorVAE](https://proceedings.mlr.press/v80/kim18b.html) · [InfoGAN](https://arxiv.org/abs/1606.03657) · [SimCLR](https://proceedings.mlr.press/v119/chen20j.html) · [P20](../../P20_multiview_contrastive_cpu/reports/P20_decision.md) |
| 晶体条件生成 | DiffCSP 给定组成联合预测晶胞与坐标，CDVAE 先从潜表示得到组成/晶胞/规模。MatterGPT 在 SLICES 上用目标性质与晶系自回归，MatterGen 用性质条件适配预训练周期扩散。已有 VAE 逆向设计工作用 property-structured latent 控制形成能 | 已知组成的结构生成有直接基线，未知组成的下一 Token 预测是另一个输入合同。用预测组成再条件结构是工程选项。P42 对训练快照的 OOF 残差诊断无可归因的生成证据。 [DiffCSP](https://arxiv.org/abs/2309.04475) · [CDVAE](https://arxiv.org/abs/2110.06197) · [MatterGPT](https://arxiv.org/abs/2408.07608) · [MatterGen](https://arxiv.org/abs/2312.03687) · [property-structured VAE](https://arxiv.org/abs/2005.07609) |
| 检索增强 | kNN-LM 将 datastore 与冻结 LM 的下一 Token 分布做插值，RETRO 将近邻 chunk 接入局部条件注意力 | 索引、概率插值和邻居注意力已有成熟机制。SLICES 版本的可检验命题是用 Train-only 等价剔除、周期前缀和固定 C2，在同计算增加训练外合理唯一结构。P42 只保留对照价值，不启动检索改造。 [kNN-LM](https://arxiv.org/abs/1911.00172) · [作者代码](https://github.com/urvashik/knnlm) · [RETRO](https://arxiv.org/abs/2112.04426) |

【由数据推断】P17 的 Cross-Attention/Gate、P40 的条件调制准备、P41 的粗计划路线都应继续保留原判。现阶段需要强化的是同组成、同计算口径、分离等价结构的评测，而不是加一个替代网络。未来主张只有在同任务、相同可用条件、等算力并独立验证后才可成立。 [P17 冻结判定](../../P17_cross_attention/reports/P17_decision.md) · [P40](../../P40_condition_hierarchical_generation/reports/P40_decision.md) · [P41](../../P41_coarse_to_fine_generation/reports/P41_decision.md) · [本轮去向](P42_decision.md)
