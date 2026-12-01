# P103 文献核查

44 篇中 25 篇新核对，另 19 篇复用 P102 的原文核查并重新对照 P103。完整题名、作者、出版状态、标识符、实现入口、方法定位、相同点、区别、移植价值和重复创新风险见 [逐篇目录](P103_literature_catalog.csv)。无法确认作者代码的项目单列。

## 图等价

- **Practical graph isomorphism, II**（2014，Journal of Symbolic Computation，已发表）。划分精化、个体化搜索和自同构剪枝生成可证规范标号。P103 可用于将颜色和多重边作为严格搜索约束。边界是普通有色图，不含周期电压 switching 与整数基。 [原文方法 §2–3 individualization/refinement and canonical labelling](https://arxiv.org/pdf/1301.1493)
- **Deep Sets**（2017，NeurIPS，已发表）。对集合元素映射后求和并施加非线性读出，以置换不变函数建模。P103 可用于已提交结构可用对称池化。边界是无周期边或多阶段因果语法。 [原文方法 §3 及 Theorem 2](https://arxiv.org/html/1703.06114)
- **How Powerful are Graph Neural Networks?**（2019，ICLR，已发表）。可注入的聚合在论文设定中达到 1-WL 图区分能力。P103 可用于把 WL 当过滤条件而非等价证书。边界是1-WL 碰撞不证明图同构。 [原文方法 §3–4 injective aggregation 和 1-WL](https://arxiv.org/html/1810.00826)
- **Set Transformer: A Framework for Attention-based Permutation-Invariant Neural Networks**（2019，ICML，已发表）。集合等变注意力和不变池化，诱导点降低输入尺度开销。P103 可用于可作为同参数池化对照。边界是对有明确边槽结构的 SLICES 仍需图映射。 [原文方法 §2.2 SAB、ISAB、PMA](https://arxiv.org/html/1810.00825)
- **Semi-Supervised Classification with Graph Convolutional Networks**（2017，ICLR，已发表）。归一化带自环邻接传播以近似谱图卷积。P103 可用于等参数消息传递基线。边界是普通邻接聚合无电压与节点参考序列。 [原文方法 §2 卷积传播式](https://arxiv.org/html/1609.02907)

## 等价生成

- **GraphVAE: Towards Generation of Small Graphs Using Variational Autoencoders**（2018，ICANN，已发表）。VAE 输出概率图，用近似图匹配对齐图的重构损失。P103 可用于用匹配不确定性屏蔽伪正例。边界是小图、近似指派，未建周期电压图等价。 [原文方法 §3 graph matching reconstruction](https://arxiv.org/html/1802.03480)
- **Permutation Invariant Graph Generation via Score-Based Generative Modeling**（2020，AISTATS，已发表）。用置换等变 score 与噪声退火采样得到置换不变图分布。P103 可用于明确轨道不变与单个代表之间的不同。边界是连续邻接噪声，没有 SLICES 有效词表。 [原文方法 §2–3 permutation-equivariant score](https://proceedings.mlr.press/v108/niu20a/niu20a.pdf)

## 对比学习

- **A Simple Framework for Contrastive Learning of Visual Representations**（2020，ICML，已发表）。同源变换的两视图做正例，投影归一余弦与温度损失。P103 可用于加组成匹配的困难负例。边界是图上的正例须能认证其电压和几何。 [原文方法 §2.1–2.2 NT-Xent](https://arxiv.org/html/2002.05709)
- **Momentum Contrast for Unsupervised Visual Representation Learning**（2020，CVPR，已发表）。动量编码器维持键的一致性，固定队列扩展负样本字典。P103 可用于分组排除假负例。边界是存量图可能是合法多晶型，队列误当负例会引入冲突。 [原文方法 §3 momentum 与 queue](https://arxiv.org/pdf/1911.05722)
- **Bootstrap your own latent: A new approach to self-supervised Learning**（2020，NeurIPS，已发表）。在线分支预测另一视图的 EMA 目标向量，目标停止梯度。P103 可用于与有负例检索及有效秩并测。边界是无负例仍不能证明同组成结构可分。 [原文方法 §3 online/target 更新](https://arxiv.org/html/2006.07733)
- **Barlow Twins: Self-Supervised Learning via Redundancy Reduction**（2021，ICML，已发表）。交叉相关矩阵逼近单位阵，联合维持对角一致与非对角去冗余。P103 可用于分别检查对角一致及结构分辨率。边界是不提供图节点对齐。 [原文方法 §2 cross-correlation 式 (1)](https://arxiv.org/html/2103.03230)
- **VICReg: Variance-Invariance-Covariance Regularization for Self-Supervised Learning**（2022，ICLR，已发表）。视图距离、标准差下界和协方差去冗余一起抑制坍缩。P103 可用于检查同组成不同 E2 的可分性。边界是变量方差可由组成主导。 [原文方法 §3 variance/invariance/covariance](https://arxiv.org/html/2105.04906)
- **Graph Contrastive Learning with Augmentations**（2020，NeurIPS，已发表）。节点丢弃、删改边、掩蔽属性、子图采样构造对比视图。P103 可用于比较有证书的视图与破坏性扰动。边界是这些增强可改边集，P103 正例需严格保持周期图。 [原文方法 §3–4 graph augmentation 与 contrastive objective](https://arxiv.org/html/2010.13902)
- **InfoGraph: Unsupervised and Semi-supervised Graph-Level Representation Learning via Mutual Information Maximization**（2020，ICLR，已发表）。在节点/子结构嵌入与图向量之间最大化互信息下界。P103 可用于区分全局、局部损失和信息量。边界是patch 共享关系不等同节点、边槽精确对应。 [原文方法 §3 graph 与 patch mutual information](https://arxiv.org/html/1908.01000)
- **GCC: Graph Contrastive Coding for Graph Neural Network Pre-Training**（2020，KDD，已发表）。用图子结构、关联根及对比目标预训练可迁移编码器。P103 可用于检查两前缀实际已经提交的多重边。边界是部分图须见证相同比特信息，不能用完整图标签替代。 [原文方法 §3 subgraph instances](https://arxiv.org/html/2006.09963)

## 自主前缀

- **Scheduled Sampling for Sequence Prediction with Recurrent Neural Networks**（2015，NeurIPS，已发表）。训练时按调度把真实输入换成模型上一时刻采样。P103 可用于用图状态、剩余合法事件与弃权监督。边界是真实下一词在损坏图前缀上可能不合法。 [原文方法 §2 curriculum sampling](https://arxiv.org/pdf/1506.03099)
- **Professor Forcing: A New Algorithm for Training Recurrent Networks**（2016，NeurIPS，已发表）。辨别真实前缀与自由生成的隐藏轨迹，用对抗损失拉近两者分布。P103 可用于需要阶段、已提交图与长度控制的判别器。边界是轨迹接近不能证明合法引用或合适目标。 [原文方法 §2 adversarial trajectory discriminator](https://arxiv.org/html/1610.09038)
- **A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning**（2011，AISTATS，已发表）。学习者或混合策略访问状态，请专家标注并聚合新轨迹。P103 可用于设置部分定义专家和弃权，记录覆盖。边界是裸 SLICES 对越域前缀没有总定义专家。 [原文方法 §3.2 Algorithm 1](https://proceedings.mlr.press/v15/ross11a/ross11a.pdf)
- **Sequence Level Training with Recurrent Neural Networks**（2016，ICLR，已发表）。真前缀交叉熵与后缀 REINFORCE 混合，逐渐增加预测长度。P103 可用于用冻结 E3 和图合法性分别分析。边界是奖励须保留失败和计算成本，代理不可冒充物理真值。 [原文方法 §3 MIXER policy gradient](https://arxiv.org/html/1511.06732)
- **Minimum Risk Training for Neural Machine Translation**（2016，ACL，已发表）。在候选集合按模型序列概率重归一，最小化给定任务损失。P103 可用于与 P32 的实做并列，做等预算对照。边界是有限候选风险受采样和结构去重权重影响。 [原文方法 §2 finite candidate expected risk](https://arxiv.org/html/1512.02433)
- **On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes**（2024，ICLR，已发表）。混合经验序列与学生样本，在同序列最小化教师学生散度。P103 可用于热启动学生、冻结教师与等时蒸馏对照。边界是SLICES 另需 C2 支持和显式截断。 [原文方法 §2 Generalized Knowledge Distillation](https://arxiv.org/pdf/2306.13649)
- **How (not) to Train your Generative Model: Scheduled Sampling, Likelihood, Adversary?**（2015，arXiv 原稿，预印本）。证明 Scheduled Sampling 的目标可以与正确联合分布不一致。P103 可用于避免拿原下一词监督任意采样前缀。边界是合法结构的动态专家需另定义。 [原文方法 §2 scheduled sampling 反例](https://arxiv.org/html/1511.05101)
- **Sequence-Level Knowledge Distillation**（2016，EMNLP，已发表）。教师序列近似边际，把束搜索译文当训练目标。P103 可用于先比较等曝光的离线结构教师。边界是离线固定伪目标与学生在线访问状态不同。 [原文方法 §3 beam-search sequence KD](https://arxiv.org/html/1606.07947)
- **Self-training with Noisy Student improves ImageNet classification**（2020，CVPR，已发表）。教师给未标注样本伪标签，带噪声学生迭代学习。P103 可用于记录标签不确定和迭代漂移。边界是分类伪标签，无恢复自动回归图前缀的专家。 [原文方法 §3 pseudo-label and iterative student](https://arxiv.org/html/1911.04252)
- **FUDGE: Controlled Text Generation With Future Discriminators**（2021，NAACL，已发表）。用未来属性预测器重权当前模型的下一词分布。P103 可用于与 P28 已有 FUDGE 对照。边界是推理期重权且依赖外部判别器，不自动产生正确续写标签。 [原文方法 §2 Bayes reweighting of prefixes](https://arxiv.org/html/2104.05218)

## 图生成顺序

- **GraphRNN: Generating Realistic Graphs with Deep Auto-regressive Models**（2018，ICML，已发表）。按 BFS 序列化，先更新图记忆再逐项预测新节点的旧邻接。P103 可用于以 BFS 排列为序列基线。边界是普通图的节点边序列没有周期电压。 [原文方法 §3 Graph-level and Edge-level RNNs](https://proceedings.mlr.press/v80/you18a/you18a.pdf)

## 局部约束生成

- **GraphAF: a Flow-based Autoregressive Model for Molecular Graph Generation**（2020，ICLR，已发表）。部分分子图条件化节点与边密度，通过逐步价态验证拒绝冲突边。P103 可用于部分图条件和价态检查与在线合法支持。边界是价态和图概率不能定义周期图的 E3。 [原文方法 §3.2–3.4，Autoregressive Flow 与 Most Probable Generation](https://arxiv.org/html/2001.09382)

## 离散图生成

- **GraphDF: A Discrete Flow Model for Molecular Graph Generation**（2021，ICML，已发表）。模平移构造可逆离散变换，显式分解节点和键的概率，应用价态合法性检查。P103 可用于用离散图概率建模并比较局部约束。边界是可逆流的顺序合同不同于显式等价边际。 [原文方法 §3，离散模平移](https://proceedings.mlr.press/v139/luo21a/luo21a.pdf)

## 置换不变生成

- **GraphGDP: Generative Diffusion Processes for Permutation Invariant Graph Generation**（2022，IEEE ICDM，已发表（作者项目确认））。在邻接空间用连续扩散逆过程和图位置编码，设计置换不变生成分布。P103 可用于对照先天不变的图分布。边界是连续时间逆扩散没有自回归前缀。 [原文方法 §3，连续过程和 position-enhanced score](https://arxiv.org/html/2212.01842)
- **DiGress: Discrete Denoising diffusion for graph generation**（2023，ICLR，已发表）。分类 Markov 转移逐步扰动离散节点边，反向预测干净图并加入结构特征。P103 可用于固定预算的图生成机制对照。边界是离散去噪不同于轨道概率求和。 [原文方法 §3–4，categorical transition 和 Graph Transformer](https://arxiv.org/html/2209.14734)

## 规范序列生成

- **GraphGen: A Scalable Approach to Domain-agnostic Labeled Graph Generation**（2020，The Web Conference，已发表）。借助最小 DFS 编码得到图的确定序列，再拟合边事件元组分布。P103 可用于最小 DFS 码可作无学习规范化基线。边界是非周期图且规范码的模型收益需另验。 [原文方法 方法节，minimum DFS code](https://arxiv.org/html/2001.08184)

## 顺序边缘化

- **Efficient Graph Generation with Graph Recurrent Attention Networks**（2019，NeurIPS，已发表）。自回归添加一批节点，对同一块内边建混合伯努利并跨节点顺序边缘化。P103 可用于近似边缘的显式排序对照。边界是普通有限图块不覆盖周期 chart 轨道。 [原文方法 §2–3，block 条件与 mixture Bernoulli](https://arxiv.org/html/1910.00760)

## 等变结构编码

- **Do Transformers Really Perform Bad for Graph Representation?**（2021，NeurIPS，已发表）。节点中心性嵌入，最短路距离和路径边作为 attention bias。P103 可用于最短路位置和边编码作为既有代表。边界是完整图偏置会越过生成当前前缀。 [原文方法 §3.1 Spatial and Edge Encoding](https://arxiv.org/html/2106.05234)
- **Recipe for a General, Powerful, Scalable Graph Transformer**（2022，NeurIPS，已发表）。节点 PE/SE、局部消息和全局注意力并联再融合。P103 可用于局部消息与全局 Transformer 同容量对照。边界是图编码不保证两个不同部分图等信息。 [原文方法 §3.1–3.2，三模块 GPS](https://arxiv.org/pdf/2205.12454)

## 合法前缀解码

- **PICARD: Parsing Incrementally for Constrained Auto-Regressive Decoding from Language Models**（2021，EMNLP，已发表）。从 LM 候选 Token 中过滤解析及语义检查失败者。P103 可用于对照不更新模型的独立 C2 合法集合。边界是过滤 token 不能估计错误传播。 [原文方法 §3，incremental checks](https://arxiv.org/html/2109.05093)

## 晶体生成

- **MatterGPT: A Generative Transformer for Multi-Property Inverse Design of Solid-State Materials**（2024，arXiv 原稿，预印本口径）。离散周期拓扑序列与属性和晶系条件，三维重构委托 SLI2Cry。P103 可用于共同词表、同样结构条件作原生基线。边界是本轮只使用归档，无新训练或生成。 [原文方法 §2，SLICES 与 conditional Transformer](https://arxiv.org/pdf/2408.07608)
- **MatterGen: a generative model for inorganic materials design**（2025，Nature，已发表）。离散元素和周期坐标、晶格分别加噪并联合逆过程，属性条件通过适配器。P103 可用于用显式几何生成做表示域对照。边界是独立的扩散字段不对应 SLICES 顺序。 [原文方法 方法节，atom types/fractional coordinates/lattice diffusion](https://arxiv.org/html/2312.03687)
- **Space Group Informed Transformer for Crystalline Materials Generation**（2025，Science Bulletin 在线，已发表）。按空间群条件自回归预测 Wyckoff、元素、自由坐标并建模晶格。P103 可用于有约束变量的自回归可比较。边界是Wyckoff 与几何变量不同于周期多重边。 [原文方法 方法节，Autoregressive generation 与 Wyckoff](https://arxiv.org/pdf/2403.15734v2)
- **Crystal Diffusion Variational Autoencoder for Periodic Material Generation**（2022，ICLR，已发表）。聚合 latent 预测组成、晶格，周期 Langevin 更新坐标和元素。P103 可用于结构级去重和形成能参考。边界是VAE 扩散与本轮序列目标不同。 [原文方法 §3–4，periodic decoder 与 Langevin](https://arxiv.org/html/2110.06197)
- **Crystal Structure Prediction by Joint Equivariant Diffusion**（2023，NeurIPS，已发表）。高斯晶格扩散配合周期 wrapped 分数坐标扩散，使用等变去噪。P103 可用于原子级和周期晶格等变参考。边界是不优化多轨序列似然。 [原文方法 §3，lattice/fractional coordinates joint diffusion](https://arxiv.org/html/2309.04475)
- **FlowMM: Generating Materials with Riemannian Flow Matching**（2024，ICML，已发表）。对组成、周期分数坐标、晶格定义乘积空间上的条件流匹配。P103 可用于周期黎曼流可作显式几何生成参照。边界是无 autoregressive prefix exposure。 [原文方法 §3，manifold product and geodesics](https://proceedings.mlr.press/v235/miller24a/miller24a.pdf)
- **Crystal Structure Generation with Autoregressive Large Language Modeling**（2024，Nature Communications，已发表）。直接生成包含几何、晶格及对称信息的 CIF Token。P103 可用于CIF tokenization 的不同序列域可作对照。边界是SLICES 周期图与 CIF 物理坐标信息不同。 [原文方法 Methods，CIF tokenization 和 GPT](https://arxiv.org/pdf/2307.04340)
- **FlowLLM: Flow Matching for Material Generation with Large Language Models as Base Distributions**（2024，NeurIPS，已发表）。将语言模型的晶体样本作为连续几何流的基分布再细化。P103 可用于基分布与后续几何精修应分别对照。边界是不同于用等价视图修复序列概率。 [原文方法 §3，LM base distribution 与 flow matching](https://papers.neurips.cc/paper_files/paper/2024/file/51d317df78eded9eb3c9d3fb1091c279-Paper-Conference.pdf)

## 周期晶体表示

- **An invertible, invariant crystal representation for inverse design of solid-state materials using generative deep learning**（2023，Nature Communications，已发表）。线性周期图表示、重心嵌入、GFN-FF 几何优化与精修。P103 可用于保留原生编码、边槽与 SLI2Cry 几何边界。边界是可实证的编码逆映射受重构选择与几何容差限制。 [原文方法 Methods，SLICES-to-structure three stages](https://www.nature.com/articles/s41467-023-42870-7)

## 决策相关的重复机制

REVA 对应已有结构增强和 P29。ECML 与精确图序列化的边缘化直接对照，P63 已验证针对该数据的有效视图权重塌缩。SACL 需要通过精确图对齐及同组成困难负例，GraphCL 和 P20 的对照已排除把朴素视图对比当成新算法。对自有前缀做蒸馏必须先有合法且定义完整的教师，DAgger、GKD 及 P37 是直接前作。
