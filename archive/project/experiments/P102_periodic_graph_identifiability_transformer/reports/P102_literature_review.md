# P102 文献核查

共核查 44 篇。逐篇完整作者、标题、年份、出版状态、实现入口、证据定位及机制见 [文献目录](P102_literature_catalog.csv)。题名作者与出版原件或 arXiv 核对，机制根据正文的方法或定理归纳。Systre 的方法依据原论文元数据及作者项目资料交叉核对。DGL 的 DGMG 是公开实现入口。未核查的代码状态单列。核查日期 2026-11-29。

## 图生成

- **GraphRNN: Generating Realistic Graphs with Deep Auto-regressive Models**（2018，ICML，已发表）。按 BFS 序列化，先更新图记忆再逐项预测新节点的旧邻接。阶段式图状态已有先例，图状态没有晶格观测或周期秩。 [正文 §3 Graph-level and Edge-level RNNs](https://proceedings.mlr.press/v80/you18a/you18a.pdf)
- **GraphAF: a Flow-based Autoregressive Model for Molecular Graph Generation**（2020，ICLR，已发表）。部分分子图条件化节点与边密度，通过逐步价态验证拒绝冲突边。局部接受状态近似 C2，价态约束不提供嵌入唯一性。 [正文 §3.2–3.4，Autoregressive Flow 与 Most Probable Generation](https://arxiv.org/html/2001.09382)
- **GraphDF: A Discrete Flow Model for Molecular Graph Generation**（2021，ICML，已发表）。模平移构造可逆离散变换，显式分解节点和键的概率，应用价态合法性检查。可逆离散概率与周期整数增益图是不同问题。 [正文 §3，离散模平移](https://proceedings.mlr.press/v139/luo21a/luo21a.pdf)
- **GraphGDP: Generative Diffusion Processes for Permutation Invariant Graph Generation**（2022，IEEE ICDM，已发表（作者项目确认））。在邻接空间用连续扩散逆过程和图位置编码，设计置换不变生成分布。使用图结构条件，目标不含周期几何等价类。 [正文 §3，连续过程和 position-enhanced score](https://arxiv.org/html/2212.01842)
- **GraphGen: A Scalable Approach to Domain-agnostic Labeled Graph Generation**（2020，The Web Conference，已发表）。借助最小 DFS 编码得到图的确定序列，再拟合边事件元组分布。图标签规范化早有先例，普通图编码不等于 GL(3,Z) 周期等价。 [正文 方法节，minimum DFS code](https://arxiv.org/html/2001.08184)
- **Efficient Graph Generation with Graph Recurrent Attention Networks**（2019，NeurIPS，已发表）。自回归添加一批节点，对同一块内边建混合伯努利并跨节点顺序边缘化。明确使用部分图，块级图生成为先例，未给观测矩阵证书。 [正文 §2–3，block 条件与 mixture Bernoulli](https://arxiv.org/html/1910.00760)
- **DiGress: Discrete Denoising diffusion for graph generation**（2023，ICLR，已发表）。分类 Markov 转移逐步扰动离散节点边，反向预测干净图并加入结构特征。用当前图计算结构统计已有；周期观测缺失的根因仍在。 [正文 §3–4，categorical transition 和 Graph Transformer](https://arxiv.org/html/2209.14734)
- **Learning Deep Generative Models of Graphs**（2018，arXiv 原稿，预印本口径）。离散添加节点、添加边、选择旧端点，更新部分图状态。因果图状态与引用机制为先例，逐次观测秩需独立证据。 [正文 §2.2–2.3，addnode/addedge/choose node](https://arxiv.org/html/1803.03324)

## 图架构

- **Do Transformers Really Perform Bad for Graph Representation?**（2021，NeurIPS，已发表）。节点中心性嵌入，最短路距离和路径边作为 attention bias。图统计拼接与偏置不构成 CST 独立机制，完整图偏置直接搬进 AR 会泄漏。 [正文 §3.1 Spatial and Edge Encoding](https://arxiv.org/html/2106.05234)
- **Recipe for a General, Powerful, Scalable Graph Transformer**（2022，NeurIPS，已发表）。节点 PE/SE、局部消息和全局注意力并联再融合。依赖结构编码的通用架构已有，必须区分因果前缀和已知完整输入。 [正文 §3.1–3.2，三模块 GPS](https://arxiv.org/pdf/2205.12454)
- **A Generalization of Transformer Networks to Graphs**（2021，AAAI DL4G 工作坊，工作坊）。用图拉普拉斯位置编码及边信息调制邻接注意力。谱结构编码是前作，谱尺度不是物理可识别性。 [正文 §2，Laplacian position and edge features](https://arxiv.org/html/2012.09699)

## 周期刚性

- **Generic combinatorial rigidity of periodic frameworks**（2013，Advances in Mathematics，已发表）。整数着色商图及子图群秩进入二维可变晶格的稀疏计数。已有周期刚性结构性秩理论，观测是距离框架而非裸 SLICES。 [正文 Theorem A，colored-Laman 与方向网络](https://arxiv.org/html/1008.1837)
- **The rigidity of periodic frameworks as graphs on a fixed torus**（2014，Journal of Engineering Mathematics，已发表）。固定晶格下增益图边的周期位移构造一阶刚性矩阵，平移为平凡运动。与未知晶格及不观测边长的协议不同。 [正文 §3–4，fixed-torus rigidity matrix](https://arxiv.org/html/1202.6652)
- **Ultrarigid periodic frameworks**（2017，Proceedings of the London Mathematical Society，已发表）。用扭特征计算更大周期的刚性破缺，处理固定与柔性晶格。单晶胞的局部秩不足以覆盖所有超胞扰动。 [正文 §2–3，torsion character 与 ultrarigidity](https://arxiv.org/html/1404.2319)
- **Generic rigidity of frameworks with orientation-preserving crystallographic symmetry**（2014，Discrete & Computational Geometry，已发表）。二维平移、旋转等保向群的商图稀疏性与泛型刚性。对称标签可以成为严格约束，需要明确观测和维度。 [正文 Theorem 1，cone-Laman 条件](https://arxiv.org/pdf/1108.2518)
- **Global Rigidity of Periodic Graphs under Fixed-lattice Representations**（2021，Journal of Combinatorial Theory, Series B，已发表）。在固定晶格表示下研究泛型全局刚性，局部与全局条件分别证明。当前没有物理晶格和已观测边长，定理前提不满足。 [正文 固定晶格下的主要定理及顶点连通/冗余条件](https://arxiv.org/pdf/1612.01379)
- **Sufficient conditions for the global rigidity of periodic graphs**（2021，Discrete & Computational Geometry 在线，已发表）。固定晶格的顶点冗余周期刚性给出全局充分条件。全局证书要求强于连通性和数值满秩。 [正文 引言主要定理，vertex-redundantly periodically rigid](https://arxiv.org/pdf/1804.08008)
- **Identification of and symmetry computation for crystal nets**（2003，Acta Crystallographica A，已发表）。重心/平衡嵌入及周期网同构与对称提取。规范嵌入是计算坐标，不能替代真实观测和相对分量位置。 [正文 Equilibrium placement，作者项目文档交叉核对](https://epinet.anu.edu.au/page/glossary)
- **Periodic Body-and-Bar Frameworks**（2015，SIAM Journal on Discrete Mathematics，已发表）。周期刚体位姿与可变晶格的自由度计数，周期轴以群增益出现，主定理给泛型最小刚性。刚体观测假设比历史拓扑强，P102 不把弧秩作刚体刚性。 [正文 周期 body-bar rigidity matrix 与 Maxwell–Laman 主定理](https://arxiv.org/pdf/1110.4660)

## 全局刚性

- **Characterizing Generic Global Rigidity**（2010，American Journal of Mathematics，已发表）。一般位置有限框架用平衡应力矩阵的最小核维数刻画全局刚性。需已指定框架，不能以 P96 方弧秩冒充全局刚性。 [正文 §1，generic global rigidity 的 stress rank](https://arxiv.org/html/0710.0926)

## 距离几何

- **Euclidean Distance Matrices: Essential Theory, Algorithms and Applications**（2015，IEEE Signal Processing Magazine，已发表）。双中心化构造 Gram 矩阵，半正定性与秩控制欧氏嵌入，讨论缺失距离。距离数据是观测，现有 SLICES 边并未编码该矩阵。 [正文 §II–III，Gram 矩阵和距离矩阵](https://arxiv.org/html/1502.07541)

## 约束学习

- **OptNet: Differentiable Optimization as a Layer in Neural Networks**（2017，ICML，已发表）。隐式微分 KKT，输出求解器保证形式约束可行。可微层是既有机制，不能求出输入未给出的约束右端。 [正文 §3，QP/KKT 式 (4)](https://proceedings.mlr.press/v70/amos17a/amos17a.pdf)
- **Differentiable Convex Optimization Layers**（2019，NeurIPS，已发表）。标准化成锥规划，通过仿射变换与解映射微分。多球非凸和观测不足仍需另证，不适合直接宣称一定全局唯一。 [正文 §4，affine-solver-affine](https://arxiv.org/html/1910.12430)
- **DC3: A learning method for optimization with hard constraints**（2021，ICLR，已发表）。补全变量保等式，校正违反的不等式。几何观测、可行性与训练损失须分开。 [正文 §3，completion 与 correction](https://arxiv.org/html/2104.12225)
- **A Semantic Loss Function for Deep Learning with Symbolic Knowledge**（2018，ICML，已发表）。对满足符号约束的赋值求概率质量再取负对数。IATO 的约束辅助项不是全新范式，缺少观测标签时不适用。 [正文 §3 Semantic Loss，满足公式的概率](https://proceedings.mlr.press/v80/xu18h/xu18h.pdf)
- **Grammar Variational Autoencoder**（2017，ICML，已发表）。生成上下文无关文法产生式，依据栈顶非终结符屏蔽无效产生式。结构语法归纳偏置早有，动态端点与闭合预算的任务域应继承 C2。 [正文 §3，grammar production rules](https://arxiv.org/html/1703.01925)
- **DL2: Training and Querying Neural Networks with Logic**（2019，ICML，已发表）。把满足逻辑等式、不等式的条件编译成连续罚函数。惩罚设计前要确定约束适用对象；参数族不应当被当作非法。 [正文 §3，continuous interpretation of logic](https://proceedings.mlr.press/v97/fischer19a/fischer19a.pdf)

## 约束解码

- **PICARD: Parsing Incrementally for Constrained Auto-Regressive Decoding from Language Models**（2021，EMNLP，已发表）。从 LM 候选 Token 中过滤解析及语义检查失败者。ICD 若仅加合法掩码属于同类，当前欠定并非前缀不可达。 [正文 §3，incremental checks](https://arxiv.org/html/2109.05093)
- **Grammar-Constrained Decoding for Structured NLP Tasks without Finetuning**（2023，EMNLP，已发表）。输入指定文法，用可解析前缀限制 Token 支持，无需微调。适合对照 C2，文法成功与几何可观测性分属不同合同。 [正文 §2–3，input-dependent grammar](https://arxiv.org/html/2305.13971)
- **Guiding LLMs The Right Way: Fast, Non-Invasive Constrained Generation**（2024，ICML，已发表）。子词对齐文法状态，预计算允许集合并减少额外约束开销。高效掩码不是独立创新，周期子群状态本身也不产生几何观测。 [正文 §3–4，subword 和 grammar states](https://arxiv.org/html/2403.06988)

## 算法状态

- **Neural Execution of Graph Algorithms**（2020，ICLR，已发表）。用 BFS、最短路等显式中间状态监督神经处理器。辅助预测图算法状态有先例；DSU 可准确计算，不宜额外训练来拟合。 [正文 §3，关系处理和算法轨迹](https://arxiv.org/html/1910.10593)
- **The CLRS Algorithmic Reasoning Benchmark**（2022，ICML，已发表）。通过节点/边/图级 hints 记录算法步骤，分布外规模检验。为因果状态和规模评估提供参照，不解决物理观测缺失。 [正文 §3，Inputs/Hints/Outputs 与算法探针](https://proceedings.mlr.press/v162/velickovic22a.html)
- **Neural Algorithmic Reasoning**（2021，Patterns，已发表观点论文）。学习编码从自然输入映射到算法处理空间，重用处理器。一般范式而非 P102 的新网络，确定性状态先做非学习对照。 [正文 正文，encode–process–decode 和算法对齐](https://arxiv.org/html/2105.02761)
- **Pointer Networks**（2015，NeurIPS，已发表）。将 softmax 的支持绑定输入位置，处理可变长组合输出。PRA 的引用机制有直接先例，指针不等价于可辨识性。 [正文 §2，attention 分布作为指针输出](https://arxiv.org/pdf/1506.03134)

## 晶体生成

- **MatterGPT: A Generative Transformer for Multi-Property Inverse Design of Solid-State Materials**（2024，arXiv 原稿，预印本口径）。离散周期拓扑序列与属性和晶系条件，三维重构委托 SLI2Cry。P102 的直接基座，序列不提供边长和跨分量位移。 [正文 §2，SLICES 与 conditional Transformer](https://arxiv.org/pdf/2408.07608)
- **MatterGen: a generative model for inorganic materials design**（2025，Nature，已发表）。离散元素和周期坐标、晶格分别加噪并联合逆过程，属性条件通过适配器。显式采样几何和晶格，避免从裸拓扑反解观测，但重构唯一性非目标。 [正文 方法节，atom types/fractional coordinates/lattice diffusion](https://arxiv.org/html/2312.03687)
- **Space Group Informed Transformer for Crystalline Materials Generation**（2025，Science Bulletin 在线，已发表）。按空间群条件自回归预测 Wyckoff、元素、自由坐标并建模晶格。显式生成自由度是可行参照，对称性不自动等于真实刚性。 [正文 方法节，Autoregressive generation 与 Wyckoff](https://arxiv.org/pdf/2403.15734v2)
- **Crystal Diffusion Variational Autoencoder for Periodic Material Generation**（2022，ICLR，已发表）。聚合 latent 预测组成、晶格，周期 Langevin 更新坐标和元素。直接生成几何，评价目标与条件拓扑辨识不同。 [正文 §3–4，periodic decoder 与 Langevin](https://arxiv.org/html/2110.06197)
- **Crystal Structure Prediction by Joint Equivariant Diffusion**（2023，NeurIPS，已发表）。高斯晶格扩散配合周期 wrapped 分数坐标扩散，使用等变去噪。避免隐式坐标观测，条件结构预测仍可能一对多。 [正文 §3，lattice/fractional coordinates joint diffusion](https://arxiv.org/html/2309.04475)
- **FlowMM: Generating Materials with Riemannian Flow Matching**（2024，ICML，已发表）。对组成、周期分数坐标、晶格定义乘积空间上的条件流匹配。连续几何运输提供生成先验，无裸周期图唯一性保证。 [正文 §3，manifold product and geodesics](https://proceedings.mlr.press/v235/miller24a/miller24a.pdf)
- **Crystal Structure Generation with Autoregressive Large Language Modeling**（2024，Nature Communications，已发表）。直接生成包含几何、晶格及对称信息的 CIF Token。信息通道比 SLICES 多，直接比较须相同数据及计算预算。 [正文 Methods，CIF tokenization 和 GPT](https://arxiv.org/pdf/2307.04340)
- **FlowLLM: Flow Matching for Material Generation with Large Language Models as Base Distributions**（2024，NeurIPS，已发表）。将语言模型的晶体样本作为连续几何流的基分布再细化。两阶段几何生成属于已有方向，无法把后处理归因为观测唯一性。 [正文 §3，LM base distribution 与 flow matching](https://papers.neurips.cc/paper_files/paper/2024/file/51d317df78eded9eb3c9d3fb1091c279-Paper-Conference.pdf)
- **Space Group Constrained Crystal Generation**（2024，arXiv 原稿，预印本口径）。在对称允许的晶格及 Wyckoff 自由变量上扩散，从非对称单元恢复结构。硬约束依赖晶体学定义，断连分量物理关系仍需观测。 [正文 方法节，Wyckoff orbit/asymmetric unit](https://arxiv.org/pdf/2402.03992)
- **An invertible, invariant crystal representation for inverse design of solid-state materials using generative deep learning**（2023，Nature Communications，已发表）。线性周期图表示、重心嵌入、GFN-FF 几何优化与精修。其经验逆映射不构成一般数学全局唯一性，与 P96 的输入观测边界相符。 [正文 Methods，SLICES-to-structure three stages](https://www.nature.com/articles/s41467-023-42870-7)

## 对候选的约束

CST 的图状态编码已有图 Transformer 和神经算法状态学习作先例。独立贡献需要一个从输入真实可得、对失败有新增解释力的观测状态。ICD 若只按连通性或闭合预算屏蔽下一 Token，最接近已有文法约束和 P73/P74 的可达性检查。周期刚性和全局刚性定理提供了严谨的命题前提，其秩作用于观测映射的导数。固定框架的坐标或边长条件在历史 SLICES 中缺失。直接生成晶格与坐标的晶体模型使用信息更丰富的输出表示，提出新观测表示时应当同时对照这些方法。
