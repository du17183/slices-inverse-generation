# P68 文献核查

查阅日期 2026-11-26（北京时间）。均按作者、出版社或会议来源核查，外部任务结果不并入 P68。

| 工作 | 与本实验直接相关的机制 | 领域与边界 |
| --- | --- | --- |
| Sohn、Yan、Lee, NeurIPS 2015 | 观测 (c\) 决定 Gaussian prior，识别网络用 (S,c\)，训练最优化重构与 KL | 原实验为图像结构输出。P68 复核相同条件 ELBO 机制。[论文 §4](https://papers.nips.cc/paper/2015/hash/8d55a249e6baa5c06772297520da2051-Abstract.html) |
| Bowman 等，CoNLL 2016 | 自回归语言解码器、KL annealing、潜空间插值。强自回归条件造成潜变量利用困难 | 文本 LSTM，支持把坍塌作为待证伪机制。[论文](https://aclanthology.org/K16-1002/) |
| Optimus, EMNLP 2020 | Transformer 文本 VAE，BERT Encoder/GPT-2 Decoder，比较不同 latent injection 及大规模预训练 | 源码有 32 维语言实验，P68 的双向 Encoder 和预训练 Decoder 借鉴该思路，晶体实验另立。[论文](https://aclanthology.org/2020.emnlp-main.378/) |
| Kipf 与 Welling, VGAE | Graph encoder 和内积 adjacency decoder | 句法和带电压的周期边需其他机制，引用作图潜表示背景。[论文](https://arxiv.org/abs/1611.07308) |
| JT-VAE，ICML 2018 | 先生成分子子结构 树，再用消息传递装配，体现离散结构归纳偏置 | 分子子结构的组装规则与晶体周期图不同。[论文](https://proceedings.mlr.press/v80/jin18a.html) |
| Liu 等，Constrained Graph VAE | 图编码器与逐边扩张的图解码器，在潜空间设计属性目标 | 直接表明图约束加潜变量已有先例，周期边与已缓存的 C2 前缀状态仍需专门处理。[论文](https://arxiv.org/abs/1805.09076) |
| Kang 与 Cho | 半监督 VAE 联合属性预测和有条件分子生成 | 分子性质条件化先例，性能不迁移。[论文](https://arxiv.org/abs/1805.00108) |
| Ladder VAE；Variational Lossy Autoencoder | 多层随机变量、top-down 推断修正及局部信息/全局变量的建模已有先例 | 将“多层”写成算法首创缺少依据。可验证的增量必须落在 SLICES 周期结构事件上。[Ladder](https://arxiv.org/abs/1602.02282) · [VLAE](https://arxiv.org/abs/1611.02731) |
| Zhang 等，Graph-Induced Syntactic-Semantic Spaces | 图句法和语义使用不同潜空间的 Transformer VAE | 结构与潜变量对齐已有文本先例，非带电压晶体。[论文](https://arxiv.org/abs/2311.08579) |
| CDVAE，ICLR 2022；Con-CDVAE | 晶体全局潜表示、周期性质；Con-CDVAE 提供目标性质条件和多种生成策略 | 3D 坐标与原子类型扩散解码，与固定 C2 的自回归 Token 路线不同。[CDVAE](https://arxiv.org/abs/2110.06197) · [Con-CDVAE](https://arxiv.org/abs/2403.12478) |
| MatterGPT；SLICES-PLUS | 文本化周期图、属性与晶系控制的自回归生成；SLICES-PLUS 显式结合空间对称性 | 论文本轮核查的模型没有条件 VAE 证据。[MatterGPT](https://arxiv.org/abs/2408.07608) · [SLICES-PLUS](https://www.sciencedirect.com/science/article/pii/S026412752500276X) |

关键词覆盖 MatterGPT／SLICES + conditional VAE/Transformer VAE/latent/periodic graph。公开结果里未核实与 **本冻结 SLICES、MatterGPT 双流、C2 条件解码**完全匹配的成熟实现。该结论受检索范围约束。
