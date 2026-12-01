# P42 十五个候选的加权筛查

【主观估计】排序只用于文献匹配与工程筛查，P42 的正式 H1–H3 阶段均 BLOCKED。算法／开源／实现／可区分／可测／答辩六项 0–5，权重 25/20/20/15/15/5。同分看可测，末按 ID。全部算力为有独立放行时的单卡规划量级，参考 P40 的生成速度，未经实测、没有授权。

| 排名 | 概念候选 | 六项分 | 总分 | 当前止损 |
|---:|---|---|---:|---|
| 1 | Composition-aware Retrieval Augmentation | 5/5/5/3/3/4 | 87 | 准确性来自复制或覆盖不足即停 |
| 2 | Retrieval-guided Autoregressive Generation | 5/5/4/3/3/4 | 83 | 等墙钟唯一结构率未改善即停 |
| 3 | Structure Prototype Memory | 5/5/4/4/2/4 | 83 | 独立合理唯一结构不提高即停 |
| 4 | Residual Property Conditioning | 5/5/5/3/1/5 | 82 | 同组排序或两协议不同时改善即停 |
| 5 | Composition-conditioned Residual Adapter | 5/5/4/3/2/4 | 80 | 零初始化、因果 cache 或同参对照失败即停 |
| 6 | Residual-conditioned Retrieval | 4/5/4/3/1/4 | 72 | 无可靠残差标签或同 C 无邻居即停 |
| 7 | Joint Composition and Structure Generation | 5/5/2/4/1/4 | 72 | 已知组成控制没有收益时不发起未知组成 |
| 8 | Residual-aware Conditional Transformer | 5/5/3/2/1/4 | 70 | 仅增强组成或无结构净收益即停 |
| 9 | Residual Latent Generation | 5/4/2/3/1/3 | 64 | 训练组外 latent 回环或等预算没收益即停 |
| 10 | Multi-view Structure Representation | 4/5/3/2/1/3 | 64 | 在同配方负例无独立提升即停 |
| 11 | Conditional Mutual Information | 4/4/3/3/1/3 | 63 | 固定组成对照无辨识信号即停 |
| 12 | Composition-Structure Disentanglement | 5/3/2/3/1/3 | 60 | 未通过配方内排序先验即停 |
| 13 | Invariant Representation Learning | 4/2/3/3/1/3 | 55 | 来源跟标签不可拆开时不训练 |
| 14 | Conditional Residual VAE | 4/2/2/3/1/3 | 51 | 部署 prior 未提高独立结构排序即停 |
| 15 | Conditional Factorized Latent Space | 4/2/2/3/1/3 | 51 | 真实生成依赖 Oracle latent 即停 |

## 1. Composition-aware Retrieval Augmentation
【由数据推断】迁移设想为仅 Train 索引，从已知 C 找等价排除的候选结构。涉及 规范组成索引与对账接口。训练与假设成本为CPU 索引无新训练；未来生成观测 0.04–0.15 GPU·h。
待检验对照为同组成均值、随机邻居、近配方覆盖与 C2。主要风险为组成已知任务更易，检索复制模型。停止条件为准确性来自复制或覆盖不足即停。
先报告留出组成的索引未覆盖率、成分键冲突与三维近重复。已知组成只允许 Train 图索引，目标候选同结构邻居剔除。低成本可作为统计或检索基线，在只有两个锚点的当前验证不能过门。
原方法 Generalization through Memorization: Nearest Neighbor Language Models，Urvashi Khandelwal, Omer Levy, Dan Jurafsky, Luke Zettlemoyer, Mike Lewis，ICLR 2020。用近邻 Token 条件分布插值冻结 LM。原版 README 与源码可读，训练 含 base 训练、datastore 与 eval 入口，权重 需要语言模型 checkpoint；原论文 task 权重可获取性本次未核查。 [论文](https://arxiv.org/abs/1911.00172) · [代码](https://github.com/urvashik/knnlm)
原方法 Improving Language Models by Retrieving from Trillions of Tokens，Sebastian Borgeaud, Arthur Mensch 等，ICML 2022。RETRO 用 chunk 检索加跨注意力生成文本。作者论文与 DeepMind 发布文可访问；官方 GitHub 未核查，训练 未核查，权重 未核查。 [论文](https://arxiv.org/abs/2112.04426)

## 2. Retrieval-guided Autoregressive Generation
【由数据推断】迁移设想为从当前因果前缀检索合法延续并做原词表概率插值。涉及 前缀索引、概率混合、计时。训练与假设成本为不重训；有门后 GPU 0.06–0.25 GPU·h。
待检验对照为等计算 C2、邻居置换、不混入验证样本。主要风险为挤掉合法多样性，额外查询抵消吞吐。停止条件为等墙钟唯一结构率未改善即停。
索引键由已提交 prefix 构成，值为观测下一 Token。P42 只定位源码思路。若数据资格将来通过，必须单测排序、尾部重复、C2 合法集同形、零混合权重的样本一致和单位候选成本。与 P17 的额外可训练 cross-attention 路径分开。
原方法 Generalization through Memorization: Nearest Neighbor Language Models，Urvashi Khandelwal, Omer Levy, Dan Jurafsky, Luke Zettlemoyer, Mike Lewis，ICLR 2020。用近邻 Token 条件分布插值冻结 LM。原版 README 与源码可读，训练 含 base 训练、datastore 与 eval 入口，权重 需要语言模型 checkpoint；原论文 task 权重可获取性本次未核查。 [论文](https://arxiv.org/abs/1911.00172) · [代码](https://github.com/urvashik/knnlm)
原方法 Improving Language Models by Retrieving from Trillions of Tokens，Sebastian Borgeaud, Arthur Mensch 等，ICML 2022。RETRO 用 chunk 检索加跨注意力生成文本。作者论文与 DeepMind 发布文可访问；官方 GitHub 未核查，训练 未核查，权重 未核查。 [论文](https://arxiv.org/abs/2112.04426)

## 3. Structure Prototype Memory
【由数据推断】迁移设想为建去等价的周期图原型记忆，检测组成捷径与近重复。涉及 原型索引、结构指纹与局部控制。训练与假设成本为CPU 索引；若小记忆投影约 0.15–0.5 GPU·h。
待检验对照为同配方随机模板、静态模板、无记忆。主要风险为稀疏多态导致样本复制。停止条件为独立合理唯一结构不提高即停。
将独立原型的数量、来源与物性区间先冻结。图原型只编码周期与拓扑，不把验证结构引入。与 P41 粗节点—边计数不同，仍要验证结构信息在组内有代表性。多原型不会自动变成新颖晶体。
原方法 Hierarchical Generation of Molecular Graphs using Structural Motifs，Wengong Jin, Regina Barzilay, Tommi Jaakkola，ICML 2020。先学习分子基元的结构层次再组装图。作者代码可访问，训练 train_generator.py，权重 README 列分子任务预训练模型路径。 [论文](https://proceedings.mlr.press/v119/jin20a.html) · [代码](https://github.com/wengong-jin/hgraph2graph)
原方法 Generalization through Memorization: Nearest Neighbor Language Models，Urvashi Khandelwal, Omer Levy, Dan Jurafsky, Luke Zettlemoyer, Mike Lewis，ICLR 2020。用近邻 Token 条件分布插值冻结 LM。原版 README 与源码可读，训练 含 base 训练、datastore 与 eval 入口，权重 需要语言模型 checkpoint；原论文 task 权重可获取性本次未核查。 [论文](https://arxiv.org/abs/1911.00172) · [代码](https://github.com/urvashik/knnlm)

## 4. Residual Property Conditioning
【由数据推断】迁移设想为在给定 C 时比较 e 与 e−f(C) 的条件坐标，跨组成归纳偏置须独立验证。涉及 CPU 组成 OOF 回归和属性向量映射。训练与假设成本为假设数据过门，单卡小头约 0.15–0.55 GPU·h，冻结主干。
待检验对照为同 C 同参数 e 对 r，对照独立已知同组成均值。主要风险为坐标平移等价，容易把拟合改善归因为结构。停止条件为同组排序或两协议不同时改善即停。
给定 C 时 r 与 e 可逆，真正额外收益来自损失尺度或训练归纳偏置。强对照必须同条件、同数据和同架构；配对报告同组成的排序、生成命中与几何。CPU 未过门，未来工作量仅供规划。
原方法 Deep Residual Learning for Image Recognition，Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun，CVPR 2016。通过恒等捷径训练网络残差。作者仓库可访问，训练 原同版完整训练脚本未核查，权重 Caffe 预训练模型等列于 README。 [论文](https://arxiv.org/abs/1512.03385) · [代码](https://github.com/KaimingHe/deep-residual-networks)
原方法 Crystal Structure Prediction by Joint Equivariant Diffusion，Rui Jiao, Wenbing Huang, Peijia Lin 等，NeurIPS 2023。给定组成，联合扩散生成晶胞与分数坐标。作者仓库可访问，训练 训练配置和命令公开，权重 精确 checkpoint 可用性本次未核查。 [论文](https://arxiv.org/abs/2309.04475) · [代码](https://github.com/jiaor17/DiffCSP)

## 5. Composition-conditioned Residual Adapter
【由数据推断】迁移设想为用小条件前缀或零增量残差投影读 r，保留原固定属性路径。涉及 条件 encoder 及原 KV 续写接线。训练与假设成本为只训小支路；假设预算 0.22–0.65 GPU·h。
待检验对照为同参静态前缀、绝对 e、关停与组内置换。主要风险为静态容量或原属性路径余量解释增益。停止条件为零初始化、因果 cache 或同参对照失败即停。
关闭时应逐位置恢复原 logits，正常时检查因果缓存与属性支路不泄露完整图。只训练新参数，配对同容量静态输入、原条件与增量 r；即使工程通过也不能借用 P17 或 P40 结果做生成证明。
原方法 Prefix-Tuning: Optimizing Continuous Prompts for Generation，Xiang Lisa Li, Percy Liang，ACL-IJCNLP 2021。冻结语言模型，训练连续前缀。作者仓库和目录可读，训练 GPT-2/BART 可用训练入口，权重 作者发布的 adapter 资产未核查。 [论文](https://aclanthology.org/2021.acl-long.353/) · [代码](https://github.com/XiangLi1999/PrefixTuning)
原方法 Scalable Diffusion Models with Transformers，William Peebles, Saining Xie，ICCV 2023。对图像潜扩散做 AdaLN-Zero 条件调制。作者 PyTorch 源码可访问，训练 train.py，权重 公开 DiT-XL/2 的图像任务权重。 [论文](https://arxiv.org/abs/2212.09748) · [代码](https://github.com/facebookresearch/DiT)

## 6. Residual-conditioned Retrieval
【由数据推断】迁移设想为仅在同协议库内按 OOF 残差与 C 检索。涉及 带不确定度的检索分数。训练与假设成本为CPU 索引，未来推理 0.05–0.2 GPU·h。
待检验对照为距离、绝对 e、r 置换、同预算。主要风险为索引误差尺度远大于组内差。停止条件为无可靠残差标签或同 C 无邻居即停。
原方法 Generalization through Memorization: Nearest Neighbor Language Models，Urvashi Khandelwal, Omer Levy, Dan Jurafsky, Luke Zettlemoyer, Mike Lewis，ICLR 2020。用近邻 Token 条件分布插值冻结 LM。原版 README 与源码可读，训练 含 base 训练、datastore 与 eval 入口，权重 需要语言模型 checkpoint；原论文 task 权重可获取性本次未核查。 [论文](https://arxiv.org/abs/1911.00172) · [代码](https://github.com/urvashik/knnlm)

## 7. Joint Composition and Structure Generation
【由数据推断】迁移设想为未知组成先有可验证的先验，再以 C, e 生成 SLICES。涉及 组成先验及条件 decoder。训练与假设成本为至少训练先验和局部适配器；0.7–2.5 GPU·h。
待检验对照为原单阶段、oracle C、相同真实部署 C。主要风险为误差传播和输出组成变化冒充条件收益。停止条件为已知组成控制没有收益时不发起未知组成。
原方法 Crystal Structure Prediction by Joint Equivariant Diffusion，Rui Jiao, Wenbing Huang, Peijia Lin 等，NeurIPS 2023。给定组成，联合扩散生成晶胞与分数坐标。作者仓库可访问，训练 训练配置和命令公开，权重 精确 checkpoint 可用性本次未核查。 [论文](https://arxiv.org/abs/2309.04475) · [代码](https://github.com/jiaor17/DiffCSP)
原方法 Crystal Diffusion Variational Autoencoder for Periodic Material Generation，Tian Xie, Xiang Fu, Octavian-Eugen Ganea, Regina Barzilay, Tommi Jaakkola，ICLR 2022。从潜变量预测组成、尺寸和晶胞再细化。作者仓库可访问，训练 cdvae/run.py，权重 原任务具体下载物本次未核查。 [论文](https://arxiv.org/abs/2110.06197) · [代码](https://github.com/txie-93/cdvae)

## 8. Residual-aware Conditional Transformer
【由数据推断】迁移设想为按层以 r 调制归一化，复用原模型。涉及 新 LN 调制支路与冻结 cache。训练与假设成本为只训局部头；0.3–0.9 GPU·h。
待检验对照为固定位置对静态与 e 调制。主要风险为重复 P40 AdaLN 候选且无深层遗忘证据。停止条件为仅增强组成或无结构净收益即停。
原方法 Scalable Diffusion Models with Transformers，William Peebles, Saining Xie，ICCV 2023。对图像潜扩散做 AdaLN-Zero 条件调制。作者 PyTorch 源码可访问，训练 train.py，权重 公开 DiT-XL/2 的图像任务权重。 [论文](https://arxiv.org/abs/2212.09748) · [代码](https://github.com/facebookresearch/DiT)

## 9. Residual Latent Generation
【由数据推断】迁移设想为在压缩结构空间学 r 条件，周期等价类做潜编码。涉及 新结构 encoder、先验、局部解码接口。训练与假设成本为新训潜模块，约 0.9–3 GPU·h，当前无法实测。
待检验对照为只用 C 潜码、打乱 r、等码本结构检验。主要风险为潜码可逆性及化学多视图稀疏。停止条件为训练组外 latent 回环或等预算没收益即停。
原方法 Crystal Diffusion Variational Autoencoder for Periodic Material Generation，Tian Xie, Xiang Fu, Octavian-Eugen Ganea, Regina Barzilay, Tommi Jaakkola，ICLR 2022。从潜变量预测组成、尺寸和晶胞再细化。作者仓库可访问，训练 cdvae/run.py，权重 原任务具体下载物本次未核查。 [论文](https://arxiv.org/abs/2110.06197) · [代码](https://github.com/txie-93/cdvae)
原方法 Hierarchical Generation of Molecular Graphs using Structural Motifs，Wengong Jin, Regina Barzilay, Tommi Jaakkola，ICML 2020。先学习分子基元的结构层次再组装图。作者代码可访问，训练 train_generator.py，权重 README 列分子任务预训练模型路径。 [论文](https://proceedings.mlr.press/v119/jin20a.html) · [代码](https://github.com/wengong-jin/hgraph2graph)

## 10. Multi-view Structure Representation
【由数据推断】迁移设想为对同一周期图合法转写做一致性，控制配方标签。涉及 等价视图、encoder 和对比头。训练与假设成本为局部训练约 0.25–0.8 GPU·h。
待检验对照为组内负例、同曝光 token、保持多样性。主要风险为重踩 P20 元素捷径。停止条件为在同配方负例无独立提升即停。
原方法 A Simple Framework for Contrastive Learning of Visual Representations，Ting Chen, Simon Kornblith, Mohammad Norouzi, Geoffrey Hinton，ICML 2020。2020 原文的图像多视图对比，仓库也包含 v2。作者原仓库可访问，训练 有训练和迁移示例，权重 作者仓库列示图像权重。 [论文](https://proceedings.mlr.press/v119/chen20j.html) · [代码](https://github.com/google-research/simclr)

## 11. Conditional Mutual Information
【由数据推断】迁移设想为同 C 同晶系置换，用条件互信息差检查对齐。涉及 分析器或小诊断头。训练与假设成本为CPU 条件探针；生成目标暂无预算。
待检验对照为配方内置换和组外评估。主要风险为极小配方重复样本产生乐观 bias。停止条件为固定组成对照无辨识信号即停。
原方法 InfoGAN: Interpretable Representation Learning by Information Maximizing Generative Adversarial Nets，Xi Chen, Yan Duan, Rein Houthooft, John Schulman, Ilya Sutskever, Pieter Abbeel，NeurIPS 2016。用变分信息下界激活生成器中可控潜代码。作者复现实验仓库可访问，训练 仓库提供训练实验，权重 未核查。 [论文](https://arxiv.org/abs/1606.03657) · [代码](https://github.com/openai/InfoGAN)

## 12. Composition-Structure Disentanglement
【由数据推断】迁移设想为在同 C 条件下比较低可辨信息，不强制真实物性与结构独立。涉及 新结构编码器与组内可辨统计。训练与假设成本为新训编码器，约 0.6–2 GPU·h；先 CPU。
待检验对照为组内对照与组成探针、平坦同参。主要风险为统计因子因数据不足不可识别。停止条件为未通过配方内排序先验即停。
原方法 Disentangling by Factorising，Hyunjik Kim, Andriy Mnih，ICML 2018。因子化 VAE 聚合后验降低总相关性。后续研究库，原论文作者版未核查，训练 后续库包含复现入口；原同版未核查，权重 未核查。 [论文](https://proceedings.mlr.press/v80/kim18b.html) · [代码](https://github.com/google-research/disentanglement_lib)

## 13. Invariant Representation Learning
【由数据推断】迁移设想为先做跨来源组成控制，几何特征保留可核查信息。涉及 特征学习与来源对抗头。训练与假设成本为待两源后小模型 0.3–1 GPU·h。
待检验对照为同源与跨源、关闭对抗头。主要风险为目前只一来源，误删真正信号。停止条件为来源跟标签不可拆开时不训练。
原方法 Domain-Adversarial Training of Neural Networks，Yaroslav Ganin, Evgeniya Ustinova 等，JMLR 2016。反转域鉴别梯度以学习可迁移表示。本次未核查原作者 GitHub，训练 未核查，权重 未核查。 [论文](https://www.jmlr.org/papers/v17/15-239.html)

## 14. Conditional Residual VAE
【由数据推断】迁移设想为先学由 C,r 决定的形态先验，同配方多态条件控制。涉及 潜变量 encoder、先验、原词序解码适配。训练与假设成本为新训 3 个小模块；条件就绪后 0.8–2.5 GPU·h。
待检验对照为oracle 后验、prior、固定 C 的绝对能量。主要风险为坍缩或只记配方。停止条件为部署 prior 未提高独立结构排序即停。
原方法 Learning Structured Output Representation using Deep Conditional Generative Models，Kihyuk Sohn, Honglak Lee, Xinchen Yan，NeurIPS 2015。给定条件下分别学习潜先验、训练后验与生成器。原论文作者 GitHub 未核查，训练 未核查，权重 未核查。 [论文](https://papers.nips.cc/paper/2015/hash/8d55a249e6baa5c06772297520da2051-Abstract.html)

## 15. Conditional Factorized Latent Space
【由数据推断】迁移设想为按已知 C、结构潜量重构，竞品先验 p(z|C,e)。涉及 条件 prior、posterior、decoder 适配。训练与假设成本为新训小先验与适配器；约 0.8–2.5 GPU·h。
待检验对照为latent null、仅组成、真实 z 与部署 z。主要风险为组内变化不可估或 posterior 作弊。停止条件为真实生成依赖 Oracle latent 即停。
原方法 Learning Structured Output Representation using Deep Conditional Generative Models，Kihyuk Sohn, Honglak Lee, Xinchen Yan，NeurIPS 2015。给定条件下分别学习潜先验、训练后验与生成器。原论文作者 GitHub 未核查，训练 未核查，权重 未核查。 [论文](https://papers.nips.cc/paper/2015/hash/8d55a249e6baa5c06772297520da2051-Abstract.html)
原方法 Crystal Diffusion Variational Autoencoder for Periodic Material Generation，Tian Xie, Xiang Fu, Octavian-Eugen Ganea, Regina Barzilay, Tommi Jaakkola，ICLR 2022。从潜变量预测组成、尺寸和晶胞再细化。作者仓库可访问，训练 cdvae/run.py，权重 原任务具体下载物本次未核查。 [论文](https://arxiv.org/abs/2110.06197) · [代码](https://github.com/txie-93/cdvae)
