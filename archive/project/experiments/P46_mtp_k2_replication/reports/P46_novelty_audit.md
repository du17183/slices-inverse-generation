# P46 独立创新性审计

**判级 A，已有 MTP 的直接领域适配。** 本地次一词预测共享 unembedding、因果主干和一个未来头。输入与标签保持既有 SLICES 见词序，没有对周期边的合法集合、图拓扑或结构闭合引入新的预测机制。附加对照、三个 Seed 与真实结构分析提高证据质量。即使统计过门也仍为 A。

访问日期 2026-11-24；使用原论文、作者公开仓库和发布模型卡。检索 SLICES/MatterGPT 与 multi-token / future token prediction、SMILES 与 multi-token prediction、molecular/graph-to-sequence 与 next-token 或 future event。检索范围内未找到可核对到「SLICES 周期边 + K=2 因果双头训练」的作者实现。这一检索结果不能证明首创。

| 方法 | 审计到的机制 | P46 的区别与证据 |
| --- | --- | --- |
| Gloeckle 等，ICML 2024 | 独立预测头同读一条前缀、共享词表投影，各自使用固定未来偏移标签。 | P46 按这一机制接一头，训练样本、初始化和数据量不同。[论文](https://proceedings.mlr.press/v235/gloeckle24a.html) · [作者模型](https://huggingface.co/facebook/multi-token-prediction)。 |
| ProphetNet，Findings EMNLP 2020 | Seq2Seq future n-gram，分支注意力并行预测未来词。 | 提前监督未来在通用序列已有先例，此处保留解码器的 H1。[论文](https://aclanthology.org/2020.findings-emnlp.217/)。 |
| DeepSeek-V3 §2.2 | 顺序 MTP，把上一层表示与真后续词 embedding 融合，逐跳共享词表。 | P46 独立未来头不读偏移后真词；使用原主干及相同的 H1 生成。[作者技术报告](https://arxiv.org/abs/2412.19437) · [仓库](https://github.com/deepseek-ai/DeepSeek-V3)。 |
| L-MTP | 跨步预测远端位置。 | 改预测跨度本身已有先例。P45 的 EA1 为边界标签重新分配，实测 STOP。[论文](https://arxiv.org/abs/2505.17505) · [作者实现](https://github.com/Xiaohao-Liu/L-MTP)。 |
| MatterGPT 与 SLICES-PLUS | 条件 causal 下一词生成，利用可逆晶体序列和晶系参与控制。局部结构包含两个端点和一个周期词，重构才得到三维几何。 | P46 同词表、同终止、同核心实现。不能因为词元代表周期边就把固定未来标签写成图结构方法。[MatterGPT](https://arxiv.org/abs/2408.07608) · [SLICES-PLUS](https://arxiv.org/abs/2410.22828) · [官方发布](https://github.com/xiaohang007/SLICES/releases)。 |
| MolGPT、结构与属性双向模型 | 条件化 SMILES 解码器与逐词训练。 | 证明小分子序列表示先例，未核实其中有 P46 的双偏移先例。[MolGPT](https://doi.org/10.1021/acs.jcim.1c00600) · [双向模型](https://pmc.ncbi.nlm.nih.gov/articles/PMC10940637/)。 |
| GraphGPT、CamS | GraphGPT 将图表征作为额外编码目标；CamS 将 motif 拓扑线性化并以标准 NTP 做分子性质。 | 两篇是拓扑表示相关对照，未把它们说成生成同分布的 MTP。[GraphGPT](https://doi.org/10.3390/ijms242316761) · [CamS](https://arxiv.org/abs/2601.02530)。 |
| 化学反应投机复制、SoftMol | 从输入拷贝片段后验收；将分子片段纳入块扩散。 | 关注推理提速或块生成，均不能支持 P46 的固定偏移训练机制有原创性。[反应生成](https://pmc.ncbi.nlm.nih.gov/articles/PMC11895308/) · [SoftMol](https://arxiv.org/abs/2601.21964)。 |

B 级至少需要关于节点引用或边闭合的可验证预测机制、冻结标签生成/推理证明、排除同标签数或重加权的对照及三个 Seed 独立结果。C 级还需要迁移到其它结构化领域和一般性推导。本轮只允许 K=2，未实现 B/C。适合论文的措辞为「面向 SLICES 自回归生成的多词元预测方法适配与实验研究」。
