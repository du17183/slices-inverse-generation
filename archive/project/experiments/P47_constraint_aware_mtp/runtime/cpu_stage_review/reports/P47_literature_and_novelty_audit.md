# P47 文献与原创性

2026-11-24 阅读作者论文与作者仓库公开内容。检索 adaptive / confidence-aware / sequential MTP、dynamic horizon、gradient conflict、grammar-forced training、legal token mass、SLICES/SMILES structure auxiliary prediction。以下技术比较以可核查的原始来源为准。

| 工作 | 差异 |
| --- | --- |
| Gloeckle 等 ICML 2024 | 并行因果预测头、共享词表投影。P47 直接复用 P46 K=2 的数学和实现，增量只有 H2 的样本权重。[论文](https://proceedings.mlr.press/v235/gloeckle24a.html) · [官方模型卡](https://huggingface.co/facebook/multi-token-prediction) |
| DeepSeek-V3、ProphetNet、L-MTP | 顺序预测用前级信息和后续真词嵌入，future n-gram 预测多位置，Leap 改变跨距。三个设计均不是固定 SLICES t+2 的已校准非法质量权重。[DeepSeek-V3](https://arxiv.org/abs/2412.19437) · [作者仓库](https://github.com/deepseek-ai/DeepSeek-V3) · [ProphetNet](https://aclanthology.org/2020.findings-emnlp.217/) · [L-MTP](https://arxiv.org/abs/2505.17505) · [作者实现](https://github.com/Xiaohao-Liu/L-MTP) |
| AdaMTP、AMTP、Soft-MTP | AdaMTP 按预测性自适应训练跨度，是最接近的训练先例。AMTP 在验收反馈中控制推理草稿跨度。Soft-MTP 调整备选下一词监督。P47 固定跨距及标签，只用因果 SLICES 约束边界内外的概率质量分配 H2 梯度。AdaMTP 的官方训练代码与权重未核实。[AdaMTP](https://arxiv.org/abs/2608.00434) · [AMTP](https://arxiv.org/abs/2610.28619) · [Soft-MTP](https://arxiv.org/abs/2610.38331) |
| GradNorm、同方差不确定性、PCGrad、Du 等 | 各自以任务梯度幅度、可学习任务不确定性、梯度投影、或梯度对齐控制多任务目标。P47 使用冻结逐词元权重，梯度相似度只用于诊断。[GradNorm](https://proceedings.mlr.press/v80/chen18a.html) · [Kendall](https://arxiv.org/abs/1705.07115) · [PCGrad](https://arxiv.org/abs/2001.06782) · [辅助任务梯度相似度](https://arxiv.org/abs/1812.02224) |
| ASAp / XGrammar | ASAp 已在约束解码中使用被屏蔽概率质量及对未来合法的上界估计。XGrammar 先实现快速状态式掩码。两者处理推理的合法或条件分布。P47 保留 P30 掩码定义和推理分布合同。[ASAp](https://proceedings.nips.cc/paper_files/paper/2024/hash/2bdc2267c3d7d01523e2e17ac0a754f3-Abstract-Conference.html) · [XGrammar](https://arxiv.org/abs/2411.15100) · [实现](https://github.com/mlc-ai/xgrammar) |
| Grammar-Forced Translation | 已在训练中用合法 token mask 改变当前 CE 的分母。使用语法集合辅助训练已有先例。P47 保留 H1 CE、H2 全词表 CE，只重加权 H2。[论文](https://proceedings.mlr.press/v267/english25a.html) |
| MatterGPT、MolGPT、结构与属性双向模型 | 前者使用 SLICES 条件生成，后两者用分子序列，普通逐词预测相关。当前检索没有核实到相同的 r→固定跨距 H2 分位数加权实现。[MatterGPT](https://arxiv.org/abs/2408.07608) · [SLICES 源码](https://github.com/xiaohang007/SLICES) · [MolGPT](https://doi.org/10.1021/acs.jcim.1c00600) · [分子双向模型](https://pmc.ncbi.nlm.nih.gov/articles/PMC10940637/) |

【由数据推断】可主张的候选贡献是把冻结 C2 合法集合的前缀冲突质量用于 K=2 未来监督再分配，并用同分布置换和固定阶段对照识别匹配关系。动态 MTP、使用语法集合、记录非法质量均有先例。有限检索不证明全球首创。真实权重、合法集合、rank table 和鉴别对照须全部留证。没有独立生成增量及三 Seed 证据时，只写方法与探索结果。
