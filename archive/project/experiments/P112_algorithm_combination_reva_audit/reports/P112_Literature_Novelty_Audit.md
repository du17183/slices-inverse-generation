# P112 近邻文献及原创性审查

检索日期 2026-11-30，检索窗口 2020–2026，补记定义初源。仅采用论文、会议页和作者论文记录。关键词覆盖 parallel/structured multi-token prediction、pointer endpoint/ordered edge generation、grammar-constrained decoding、random permutation/equivalent view、invariant graph likelihood、quality/fairness max-min diversification。没有在这一有限检索中找到独立的 SLICES 条件覆盖预算算法对照；这一检索结果不能支持首创声明。

| 路线 | 已核实的论文 | 机制与本项目差异 |
|---|---|---|
| 并行 MTP | Gloeckle、Idrissi、Rozière、Lopez-Paz、Synnaeve，*Better & Faster Large Language Models via Multi-token Prediction*，ICML 2024，arXiv:2404.19737。 [PMLR](https://proceedings.mlr.press/v235/gloeckle24a.html) | 共享 trunk，独立 future heads，词表 unembedding 可共享。局部 K2 使用原下一词路径加一因果 block、共享词表投影、等权两个 CE。本文用代码/自然语言任务及可用的推理加速评估，项目推理只用第一头；K2 属复用已有优化目标。 |
| 顺序 MTP | DeepSeek-AI（Aixin Liu 等），*DeepSeek-V3 Technical Report*，2024 arXiv，2025 v2，arXiv:2412.19437 §2.2。 [原文](https://arxiv.org/html/2412.19437#S2.SS2) | 第 k 层读前深度的状态以及已知未来输入嵌入，再预测更远一词。并行 K2 不读下一目标词。两类共享投影无法证明任务收益或加速可迁移。 |
| 指针 | Vinyals、Fortunato、Jaitly，*Pointer Networks*，NeurIPS 2015，arXiv:1506.03134。 [论文](https://proceedings.neurips.cc/paper_files/paper/2015/hash/29921001f2f04bd3baee84a12e98098f-Abstract.html) | 在输入位置集合上输出指针。PRA 用已观察的元素声明为位置，并把位置映射到 0–19 的固定编号。 |
| 门控融合 | See、Liu、Manning，*Get To The Point: Summarization with Pointer-Generator Networks*，ACL 2017，DOI 10.18653/v1/P17-1099。 [原文](https://aclanthology.org/P17-1099/) | gate 混合复制与词汇生成概率，训练用融合词的 NLL。PRA 仅对 U/V 式上下文用已声明节点，门控和损失形式有先例。额外读出约 O(20·96) 打分，缓存不需要全历史节点扫描。 |
| 结构边序 | Shi、Xu、Zhu、W. Zhang、M. Zhang、Tang，*GraphAF*，ICLR 2020，arXiv:2001.09382；Chen、Han、Hu、Ruiz、Liu，*Order Matters*，ICML 2021，arXiv:2106.06189。 [GraphAF](https://arxiv.org/abs/2001.09382) · [Order Matters](https://proceedings.mlr.press/v139/chen21j.html) | GraphAF 逐步分子图生成中可施加价键检查。Order Matters 用节点顺序后验和图似然变分界。PRA 的端点是周期商图编号引用；REVA 执行完整边事件的输入排列，优化 token CE。训练目标仍是期望对数似然，没有显式边际化。 |
| 语法约束 | Geng、Josifoski、Peyrard、West，*Grammar-Constrained Decoding for Structured NLP Tasks without Finetuning*，EMNLP 2023，DOI 10.18653/v1/2023.emnlp-main.674；Park、Wang、Berg-Kirkpatrick、Polikarpova、D’Antoni，*Grammar-Aligned Decoding*，NeurIPS 2024，arXiv:2405.21047。 [EMNLP](https://aclanthology.org/2023.emnlp-main.674/) · [NeurIPS](https://proceedings.nips.cc/paper_files/paper/2024/hash/2bdc2267c3d7d01523e2e17ac0a754f3-Abstract-Conference.html) | 前者逐 Token 语法支持，后者刻画重归一化的序列偏差并估计未来可行概率。C2 的实质在周期商图已声明节点地址、覆盖位集和剩余闭合预算；无需训练，在每步更新整数状态，也没有保真条件采样的证明。 |
| 语法内核 | Park、Zhou、D’Antoni，*Flexible and Efficient Grammar-Constrained Decoding*，ICML 2025，PMLR 267；Dong 等，*XGrammar*，MLSys 2025，arXiv:2411.15100。 [Park 等](https://proceedings.mlr.press/v267/park25l.html) · [XGrammar](https://proceedings.mlsys.org/paper_files/paper/2025/file/5c20ca4b0b20b0bd2f1d839dc605e70f-Paper-Conference.pdf) | 优化分词对齐、运行时 Token mask 与缓存。未实测与它们的同条件性能；C2 主要贡献是语义状态和可证伪闭合约束。 |
| 随机视图与不变性 | Arús-Pous 等，*Randomized SMILES strings improve the quality of molecular generative models*，J. Cheminform. 2019，DOI 10.1186/s13321-019-0393-0；Murphy、Srinivasan、Rao、Ribeiro，*Janossy Pooling*，ICLR 2019，arXiv:1811.01900；Liao 等，*Efficient Graph Generation with Graph Recurrent Attention Networks*，NeurIPS 2019，arXiv:1910.00760。 [SMILES](https://link.springer.com/article/10.1186/s13321-019-0393-0) · [Janossy](https://arxiv.org/abs/1811.01900) · [GRAN](https://papers.neurips.cc/paper_files/paper/2019/hash/d0921d442ee91b896ad95059d13df618-Abstract.html) | 第一项对同分子随机写法训练，第二项算排列池化及随机近似，第三项对若干排序边际化。REVA 使用有证书的周期边多重集置换，选择预算与固定顺序、均匀重复相同；均衡调度的实验差能建立任务适配，对通用随机扩增的算法原创性帮助有限。 |
| 图表示与生成基线 | Xiao 等，*An invertible, invariant crystal representation for inverse design of solid-state materials using generative deep learning*，Nat. Commun. 2023，DOI 10.1038/s41467-023-42870-7；Chen 等，*MatterGPT: A Generative Transformer for Multi-Property Inverse Design of Solid-State Materials*，2024 预印本，arXiv:2408.07608。 [SLICES](https://doi.org/10.1038/s41467-023-42870-7) · [MatterGPT](https://arxiv.org/abs/2408.07608) | 周期商图表示、结构结构化序列和双属性生成是项目的基线。已有表示不变性与固定 checkpoint 的序列概率不变性是两个问题。 |
| MaxMin 与带约束子集 | Wang、Mathioudakis、Li、Fabbri，*Max-Min Diversification with Fairness Constraints: Exact and Approximation Algorithms*，SIAM SDM 2023，DOI 10.1137/1.9781611977653.ch11；Carbonell、Goldstein，*The use of MMR, diversity-based reranking for reordering documents and producing summaries*，SIGIR 1998，DOI 10.1145/290941.291025。 [SIAM 作者版](https://arxiv.org/abs/2301.02053) · [MMR](https://doi.org/10.1145/290941.291025) | MaxMin 有明确先例，有约束子集也已有精确和近似算法。P112 的已冻结 P0 质量集合为逐项条件，缺额用质量顺序补齐。预计算距离 O(K²)，直接选 R 个的朴素复杂度 O(KR²)。比较目标是同池几何质量和有效产出，算法部件属于任务适配。 |

## 按机制裁决

- C2 可主张周期图的任务专用结构状态和有限 token 预算约束；通用 mask、语法解析和 KV 调度具备公开先例。
- K2 作成熟并行多步预测基线。参数和计算未采用文献完全相同的匹配设计，须原样报告预算。
- PRA 的声明槽索引、角色触发和周期图闭合交互属于 SLICES 特定结构，概率混合属于已有 Pointer-Generator 家族。
- REVA 层面是经过证书约束的等价输入扰动，理论期望是降低对已验证一族视图的敏感性。未采用 permutation-invariant 架构、联合分布边际化或 consistency loss。
- D4 的经验贡献取决于 MaxMin 加过滤、回退的逐项消融和跨模型的真实终点；合用多个部件不足以声明独立算法原创。

## 2024–2026 的直接邻近方向

- Frydenlund、Wong、Lambert、Rudzicz，*Multi-Token Prediction and Alternative Tokenization Improve Learning Latent Multi-Hop Graph Search at Scale*，2026 预印本，arXiv:2610.31439。研究已知隐含图和给定端点下的最短路序列，分开考察多步监督与 tokenization。P112 是属性条件下的周期图生成，无法将路径正确率换算为材料终点收益。局部未来 Token 目标已覆盖到图任务，进一步削弱把 K2 直接用于结构序列称为原创的理由。[原文](https://arxiv.org/abs/2610.31439)。
- Wang、Shi、Heess、Gretton、Titsias，*Learning-Order Autoregressive Models with Application to Molecular Graph Generation*，ICML 2025，arXiv:2503.05979。以可学习状态条件 order policy 和变分目标选择生成顺序。REVA 不学习顺序策略，只对已证等价的输入重排，可保持简单监督预算，无法宣称解决图顺序的概率边际化。[原文](https://arxiv.org/abs/2503.05979)。
- Zhao、Ding、Akoglu，*PARD: Permutation-Invariant Autoregressive Diffusion for Graph Generation*，NeurIPS 2024，arXiv:2402.03687。先定义基于图的偏序，再按块自回归并用等变扩散处理块内节点。与 REVA 对固定 token 主干做随机轨迹曝光相比，它给分布层面的结构性约束，训练和推理复杂度不可同表推断。[会议论文](https://proceedings.neurips.cc/paper_files/paper/2024/file/0d89cf183391e12063cb63ff0d75ed95-Paper-Conference.pdf)。
