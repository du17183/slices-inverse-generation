# 相关工作与复现范围

查阅 2026-11-26（北京时间）。

- Diverse Beam Search 用多个 beam 组与跨组共享 Token 的惩罚扩展多样性。AAAI 2018 版本题名为 *Diverse Beam Search for Improved Description of Complex Scenes*，较早预印本题名与附件一致。这里用原论文组间 Hamming 形式，适配 C2 与 KV。附件给出的第三方地址本次未核实可访问。没有复跑图像描述任务。[原预印本](https://arxiv.org/abs/1610.02424) · [AAAI 原文](https://cdn.aaai.org/ojs/12340/12340-13-15868-1-2-20201228.pdf) · [作者仓库](https://github.com/ashwinkalyan/dbs)
- Maximal Marginal Relevance 以相关性和相对于已选集合的最大冗余作逐项选择。本轮对应生成模型序列分数和冻结结构核。保持一槽一结构、同条件记忆。[Carbonell 与 Goldstein，1998 原文](https://www.cs.cmu.edu/afs/cs/Web/People/jgc/publication/MMR_DiversityBased_Reranking_SIGIR_1998.pdf)
- DPP 的 L-ensemble 把质量与相似性合入行列式。这里比较经 PSD 核查、受输出槽约束的贪心最大边际行列式。[Kulesza 与 Taskar](https://arxiv.org/abs/1207.6083)
- FPS 采用最远优先，保持各槽中与已选结构距离的最小值。Gonzalez 的近似界依赖度量和原问题，本轮加了条件、槽约束及经验距离，不援引该界。[原文](https://www.cs.columbia.edu/~verma/classes/uml/ref/clustering_minimize_intercluster_distance_gonzalez.pdf)
- 部分图采用带电压邻居的 Weisfeiler–Lehman 标签细化与多重集计数。本轮没有用 WL 相同证明周期图同构。最终图验证与三维匹配各自独立。[Shervashidze 等](https://jmlr.org/papers/v12/shervashidze11a.html)
