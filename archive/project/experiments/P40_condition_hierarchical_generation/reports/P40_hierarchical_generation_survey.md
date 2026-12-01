# P40 层次化生成文献核验

访问日期 2026-11-23（Asia/Shanghai）。【已直接核查】链接为论文或作者发布页；未确认的权重与原版代码原样标记。未下载权重。

优先复核五个实现 DiT 的 AdaLN、Prefix-Tuning、FiLM、HierG2G 的分层图解码、BLT 的局部–全局事件接口。评分和 P41 放行分开。

以离散计划 z 解释 p(S|c,s)=Σ_z p(z|c,s)p(S|z,c,s)。区分三层证据：z 的验证 NLL／Brier，真实 z 输入作为 oracle 上界，推理从 p(z|c,s) 采样的端点结果。只用训练真实标签辅助学习；无法从部署时提供的条件取得的图、边数和未来 Token，不准在推理当输入。P40 的节点与边密度先验通过离线预测门，结构增量生成门仍失败。

两阶段分子模型提供分解方法。直接拷贝化学 motif 或 junction tree 会漏掉周期边、整数平移与多分量，VQ-VAE 则须先证实编号/重排后编码稳定、非塌缩、E2/E3 恢复。Graph2SMILES 的图是已知输入，逆向生成需付出另一个先验。VAR 跨尺度与 SEDD 外层离散先验可借鉴，但额外编码器、先验、生成调用和训练数据都计入。BLT 提供局部事件与全局路由的工程模式，必须从因果可见位置决定分块，保持 183-token 格式和 415 窗口。只合并词元无法说明为什么闭合或结构产出改善。

1,847 家族支持低维标签和小型适配器的证伪试验。它不足以预设可稳定学习无监督多级潜空间、通用周期图生成器和量化字典。从头搭整套模型需要单独的数据与算力证据。成熟公开实现是代码参考，公开图像/分子/字节权重不能直接载进 MatterGPT。

## Hierarchical Generation of Molecular Graphs using Structural Motifs · ICML 2020

Jin, Barzilay, Jaakkola。分子图、motif 层次编码和装配、层次 VAE。 [论文](https://proceedings.mlr.press/v119/jin20a.html) · [作者代码](https://github.com/wengong-jin/hgraph2graph)

训练代码 Yes; train_generator.py。预训练权重 作者 README 含 ChEMBL 模型路径 ckpt/chembl-pretrained/model.ckpt。

【由数据推断】迁移方法为借先全局后局部训练与观测计划消融，保留 SLICES LM。拟新增 plan_labels.py; plan_prior.py; plan_adapter.py; train_plan.py。训练及单机约束为只训先验和解码适配器；单卡可做。差异为周期边与编号不变计划；无需分子 motif 词表。

## Byte Latent Transformer: Patches Scale Better Than Tokens · ACL 2025

Pagnoni 等。字节，局部编码/解码与低频全局 Transformer，熵驱动分块。 [论文](https://arxiv.org/abs/2412.09871) · [作者代码](https://github.com/facebookresearch/blt)

训练代码 Yes; bytelatent.train。预训练权重 有公开 1B/8B 发布入口，许可与访问条件见仓库。

【由数据推断】迁移方法为以可逆结构事件为块，局部仍用原 183 类条件词法。拟新增 event_codec.py; event_scheduler.py; event_adapter.py。训练及单机约束为小冻结混合原型可测；完整 BLT 需从头训练。差异为固定周期边事件作为可证伪分块，不能用未来 Token 决策。

## Visual Autoregressive Modeling: Scalable Image Generation via Next-Scale Prediction · NeurIPS 2024

Tian, Jiang, Yuan, Peng, Wang。图像多尺度 VQ 字典与 next-scale Transformer。 [论文](https://arxiv.org/abs/2404.02905) · [作者代码](https://github.com/FoundationVision/VAR)

训练代码 Yes; train.py and multiscale model。预训练权重 作者 zoo 列出 VAE 和 VAR d16–d36 权重。

【由数据推断】迁移方法为将粗计划作为单独先验，再预测细 SLICES。拟新增 plan_prior.py; train_plan.py。训练及单机约束为仅借因式分解，单 H20 可行。差异为独立可见计划，不迁移视觉 tokenization 和权重。

## Permutation Invariant Graph-to-Sequence Model for Template-Free Retrosynthesis and Reaction Prediction · JCIM 2022

Tu, Coley。分子有向消息传递加图注意力编码，Transformer 读出 SMILES。 [论文](https://doi.org/10.1021/acs.jcim.2c00321) · [作者代码](https://github.com/coleygroup/graph2smiles)

训练代码 Yes; official train and prediction commands。预训练权重 官方 checkpoint 说明及脚本，USPTO 任务。

【由数据推断】迁移方法为周期图编码仅训练端或生成计划输入，不能用未来真图。拟新增 periodic_encoder.py; graph_plan_adapter.py。训练及单机约束为需要图编码器和先验，当前规模风险高。差异为化学反应任务始终提供完整图，SLICES 生成没有该条件。

## Taming Transformers for High-Resolution Image Synthesis · CVPR 2021

Esser, Rombach, Ommer。视觉 VQGAN 压缩与自回归 Transformer。 [论文](https://arxiv.org/abs/2012.09841) · [作者代码](https://github.com/CompVis/taming-transformers)

训练代码 Yes; main.py training and sampling scripts。预训练权重 README 发布 VQGAN 和多个 Transformer checkpoint。

【由数据推断】迁移方法为仅借压缩后先验；需验证周期图严格恢复。拟新增 vq_slices.py; ar_prior.py; train_vq.py。训练及单机约束为编码器、量化器、先验均新训；单卡可小试。差异为现有词表和 C2 仍在局部读出，不能只统计字符串重构。

## NVAE: A Deep Hierarchical Variational Autoencoder · NeurIPS 2020

Vahdat, Kautz。图像多层随机潜变量与残差高斯建模。 [论文](https://arxiv.org/abs/2007.03898) · [作者代码](https://github.com/NVlabs/NVAE)

训练代码 Yes; author train/evaluate。预训练权重 读取到官方发布预训练模型说明。

【由数据推断】迁移方法为全局图计划＋局部随机潜变量。拟新增 nvae_plan.py; train_elbo.py。训练及单机约束为多级先验需训练，冻结 AR 仅作末端。差异为两重潜变量未在小样本上证明可识别。

## Discrete Diffusion Modeling by Estimating the Ratios of the Data Distribution · ICML 2024

Lou, Meng, Ermon。文本离散状态 score entropy 扩散。 [论文](https://arxiv.org/abs/2310.16834) · [作者代码](https://github.com/louaaron/Score-Entropy-Discrete-Diffusion)

训练代码 Yes; author training and sampling。预训练权重 官方链接 louaaron/sedd-small 等。

【由数据推断】迁移方法为若已存在高质量离散计划，可对按位置的计划扩散。拟新增 plan_diffusion.py; scoring_states.py。训练及单机约束为需另训先验，多次采样调用，当前不放行。差异为外层离散计划，不替换原有词元生成接口。

## DiGress: Discrete Denoising Diffusion for Graph Generation · ICLR 2023

Vignac, Krawczuk, Siraudin, Wang, Cevher, Frossard。离散节点边扩散，图 Transformer，图级条件。 [论文](https://arxiv.org/abs/2209.14734) · [作者代码](https://github.com/cvignac/DiGress)

训练代码 Yes; author graph diffusion training。预训练权重 同任务公开权重未核查。

【由数据推断】迁移方法为研究压缩周期图先验，需重新定义整数平移状态。拟新增 periodic_plan_states.py; plan_diffusion.py。训练及单机约束为仅 toy 可行；不走大规模训练。差异为分子图级状态不能直接覆盖周期边，需证明变换不变。

## Junction Tree Variational Autoencoder for Molecular Graph Generation · ICML 2018

Jin, Barzilay, Jaakkola。分子 junction tree 骨架与图装配。 [论文](https://proceedings.mlr.press/v80/jin18a.html) · [作者代码](https://github.com/wengong-jin/icml18-jtnn)

训练代码 Yes; author training and optimization。预训练权重 官方仓库有预训练入口，未下载。

【由数据推断】迁移方法为借 oracle 骨架/先验的隔离方式，暂不构造周期树。拟新增 junction_plan.py; plan_adapter.py。训练及单机约束为图拓扑需要新学；数据和对称复制风险高。差异为SLICES 的周期环与多重边无法直接转成分子 junction tree。
