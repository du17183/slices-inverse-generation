# P105-G · 文献与机制重复

共 38 篇，15 篇新增原文核查，23 篇复核 P103 的原文收据并从边际目标重新归类。ICML 2021 Order Matters 与 JMLR 2023 扩展共享研究路线，不能当作两个独立算法发现。代码未能确认的保留未核查。

## 对象边际与顺序

- **Efficient Graph Generation with Graph Recurrent Attention Networks**（NeurIPS 2019）。有限视图边际的直接机制先例。没有整数周期电压或 SLICES 合法域。 [§2–3，block 条件与 mixture Bernoulli](https://arxiv.org/html/1910.00760)

- **Order Matters: Probabilistic Modeling of Node Sequence for Graph Generation**（ICML 2021）。对象边际、重复路径、推断 q 与本项目直接重合。无离散周期电压 switching 和有限晶胞图表。 [§2.1–2.2, 式3–8；§3 式12；Appendix A.3](https://arxiv.org/html/2106.06189)

- **Fitting Autoregressive Graph Generative Models through Maximum Likelihood Estimation**（JMLR 2023）。直接重叠，是 ICML 2021 线路的扩展。未处理周期边三元组和 E3。 [§4–6，式8–9](https://jmlr.org/papers/volume24/22-0337/22-0337.pdf)

- **Randomized SMILES strings improve the quality of molecular generative models**（Journal of Cheminformatics 2019）。直接的有限字符串概率和及 REVA 类增强先例。没有 GL(3,ℤ)、周期边/晶胞，也没有保证完整 SMILES 前像。 [Methods 的训练以及 Results 的 Figure 5](https://doi.org/10.1186/s13321-019-0393-0)

## 概率估计和下界

- **Auto-Encoding Variational Bayes**（ICLR 2014）。ELBO 公式完全相关。结构视图离散，不能沿用连续重参数化。 [§2.2 式1–3](https://arxiv.org/pdf/1312.6114)

- **Importance Weighted Autoencoders**（ICLR 2016）。IW-ECML 估计/训练目标是对应特例。缺 SLICES 支持、离散评分梯度不能直接照搬。 [§2–3，IWAE bound 和 Theorem 1](https://arxiv.org/pdf/1509.00519)

- **Variational Sequential Monte Carlo**（AISTATS 2018）。提供 SMC-ELBO 的理论先例。需先给出能覆盖合法 SLICES 的序贯 proposal 和重复路径校正。 [§2–3，Alg.1 与 VSMC 下界](https://arxiv.org/pdf/1705.11140)

- **Filtering Variational Objectives**（NeurIPS 2017）。与序贯 ECML 的数学机制重叠。SLICES 需路径前缀合法性及规范映射。 [§2–3，MC objective 与粒子估计](https://proceedings.neurips.cc/paper/2017/file/fa84632d742f2729dc32ce8cb5d49733-Paper.pdf)

- **Annealed Importance Sampling**（Statistics and Computing 2001）。能估归一化常数并应审计混合。全 E2 起始归一化/可遍历变换未给出。 [§2，annealed importance weights](https://arxiv.org/pdf/physics/9803008)

- **Tighter Variational Bounds are Not Necessarily Better**（ICML 2018）。解释 K 增长与可训练性并行区别。公式具体假设不一定适于离散 SLICES。 [§3，Theorem 1 的梯度 SNR](https://proceedings.mlr.press/v80/rainforth18b.html)

- **Doubly Reparameterized Gradient Estimators for Monte Carlo Objectives**（ICLR 2019）。可训练梯度上的先例。离散文本排列通常不满足所需可微重参数化。 [§2–3，IWAE 梯度重写](https://arxiv.org/pdf/1810.04152)

## 材料、相邻方向及定位

MatterGPT 对条件 SLICES 教师强制，SLICES表示使用周期商图和电压；MatterGen、CDVAE、DiffCSP、FlowMM 则原生在周期结构空间建模。后者发表的结构评价不构成任何 SLICES 字符串估计器的有效性证明。CrystalFormer 的空间群/Wyckoff 序列、CrystalLLM 与 FlowLLM 也提供不同表示的生成对照。 [MatterGPT](https://arxiv.org/abs/2408.07608) · [SLICES](https://www.nature.com/articles/s41467-023-42870-7) · [FlowMM](https://arxiv.org/abs/2406.04713)

**查重结论** 普通图的顺序边际化和自动同构修正、分子的有限 SMILES 概率求和、变分和重要性边际各有直接先例。当前以已知排列集合做 logsumexp 的实现还与 P63 完全对应。潜在独立贡献需要可审计的周期电压等价域完整性证明和高效估计器，并给出超出已有方法的产出证据。

[逐篇目录与代码出处](P105_literature_catalog.csv)
