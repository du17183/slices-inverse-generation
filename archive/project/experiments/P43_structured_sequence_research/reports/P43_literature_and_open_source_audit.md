# P43 论文与开源代码核查

【已直接核查】访问日期 2026-11-23。逐项查看论文或作者发布页、对应 GitHub 浏览页面以及相关 README/入口。权重状态指仓库里有公开链接或发布说明，未实际下载验证。L04 为第三方实现。成本是同项目 H20 上的小机制探针，按原 MatterGPT 的 5,137 万参数日志估算，未从外部论文的训练速度外推。

概念区分为六组。MLM 用可双向的语境预测被遮位置；跨度恢复为连续空段的结构设计；DAE 从损坏输入恢复目标，可用不同网络；AR 用已见前缀因果地产生下一个单位；层次 AR 改变长程更新粒度并使用局部解码；图生成要明确图对象和等价，事件串保留序列化顺序。BART、T5、MASS 是 encoder–decoder，InCoder 是因果 decoder-only，GLM 的 blank 训练方案也不等同于普通 next-token。附件将 MASS 写作 ICML 2020，与 PMLR 的 ICML 2019 记录不一致，以 PMLR 为准。

## 五个优先借鉴的设计

1. **InCoder（L11）**。首选目标格式。保留因果解码器，把可见段放在左侧，把完整边答案移到提示后。P43 已导出 5,705 个等长打包测试。用原词表和位置适配器，以自由生成检验迁移。
2. **T5（L09）**。首选强阴性对照。把跨度长度和监督词元数固定，单独更换为事件掩码，区分通用恢复和 SLICES 事件收益。沿用本地架构，避免 encoder 增加成为混杂。
3. **GraphMAE（L14）**。结构依赖消融。需在 SLICES 上固定端点可见程度、度、槽位及缺失跨度分布，随机邻域的性能用于排除布局捷径。
4. **BLT（L02）**。层次设计参考。全局事件主干及局部原 Token 解码器分工。固定普通分块与同参数平坦模型是关键。当前 A 主门失败，未获可训练资格。
5. **Chemformer（L13）**。结构化化学序列的去噪与迁移先例。将分子字符串编辑换成周期三元组的完整遮盖，独立报告自由生成、几何与语法。不能声称已复现其论文数据或可直接载入其权重。

## 核查条目

| 编号、作者、发表 | 原任务和真实架构 | 训练、数据和权重公开状态 | SLICES 迁移、兼容性 | 首检 GPU·h（估计） |
| --- | --- | --- | --- | --- |
| L01 Sukjun Hwang, Brandon Wang, Albert Gu · ICLR 2026 · [Dynamic Chunking for End-to-End Hierarchical Sequence Modeling](https://arxiv.org/abs/2507.07955) | 文本字节级；动态切分、全局压缩与局部重建 | README 含推理与权重；完整原规模预训练入口未核实。[GitHub](https://github.com/goombalab/hnet) | 用 SLICES 真事件边界替换学习式边界；对比学习切分版本。只可移植结构；H-Net 权重与本地位置和词表不同。 | 0.3–1.0 |
| L02 Artidoro Pagnoni 等 · ACL 2025 · [Byte Latent Transformer: Patches Scale Better Than Tokens](https://arxiv.org/abs/2412.09871) | 字节级文本；熵分块、Global Transformer、Local encoder/decoder | README 给 bytelatent.train 与 1B/8B 模型入口；访问许可另核。[GitHub](https://github.com/facebookresearch/blt) | 借全局一次、局部出词的消融，块边界改由真事件确定。只可复用本地 Payload 词表与宽度匹配的初始化。 | 0.3–1.0 |
| L03 Piotr Nawrot, Jan Chorowski, Adrian Łańcucki, Edoardo M. Ponti · ACL 2023 · [Efficient Transformers with Dynamic Token Pooling](https://aclanthology.org/2023.acl-long.353/) | 字节语言模型；端到端学习边界及池化，同时维持因果 | 有动态池化训练入口和配置；公开 checkpoint 未核实。[GitHub](https://github.com/PiotrNawrot/dynamic-pooling) | 把 EOS 与完成边当已知边界，做相同全局步数的随机或固定切分对照。不能加载异词表权重；只借因果池化设计。 | 0.3–0.8 |
| L04 Lili Yu 等 · NeurIPS 2023 · [MEGABYTE: Predicting Million-byte Sequences with Multiscale Transformers](https://arxiv.org/abs/2305.07185) | 字节语言模型；固定长度 patch 的全局、局部两个模型 | 可访问第三方实现有训练示例；作者完整训练链和公开权重未核实。[GitHub](https://github.com/lucidrains/MEGABYTE-pytorch) | 把固定分块作为 A2 的非语义结构控制。需要本项目词元和新分块模块；外部权重未用。 | 0.25–0.8 |
| L05 Keyu Tian 等 · NeurIPS 2024 · [Visual Autoregressive Modeling: Scalable Image Generation via Next-Scale Prediction](https://arxiv.org/abs/2404.02905) | 图像生成；逐尺度离散码本预测 | 有 train.py 和 VAE/VAR 模型获取说明。[GitHub](https://github.com/FoundationVision/VAR) | 解释层级不等于只预测节点数；试图改成局部事件需重新检验。VQ 图像权重与 SLICES 不兼容。 | 0.8–2.0 |
| L06 Wengong Jin, Regina Barzilay, Tommi Jaakkola · ICML 2020 · [Hierarchical Generation of Molecular Graphs using Structural Motifs](https://proceedings.mlr.press/v119/jin20a.html) | 分子图 motif、组装和分层图 VAE | 有训练/词表处理/微调脚本及 ChEMBL checkpoint 入口。[GitHub](https://github.com/wengong-jin/hgraph2graph) | 借完整事件及组合消融；周期商图和节点语法需本地实现。分子图模型权重不能用于 MatterGPT；新事件图层。 | 0.6–2.0 |
| L07 Ziqi Tu, Connor W. Coley · JCIM 2022 · [Permutation invariant graph-to-sequence model for template-free retrosynthesis and reaction prediction](https://arxiv.org/abs/2110.09681) | 图编码 + 自回归分子语言解码；反应预测与逆合成 | 训练、预处理、checkpoint 获取脚本见 README。[GitHub](https://github.com/coleygroup/graph2smiles) | 可作完整图→序列上界；生成端只用可见 prefix 图避免未来泄漏。只借图至序列接口，旧 head 需同宽同词表另接。 | 0.5–1.5 |
| L08 Mike Lewis 等 · ACL 2020 · [BART: Denoising Sequence-to-Sequence Pre-training for Natural Language Generation, Translation, and Comprehension](https://aclanthology.org/2020.acl-main.703/) | 文本去噪 seq2seq；双向编码损坏文档，因果解码整个原文 | README 含下游训练与 base/large 权重；完整原体量预训练复刻未核实。[GitHub](https://github.com/facebookresearch/fairseq/tree/main/examples/bart) | 设计 span 基线，按相同遮盖预算；不把新增 encoder 归因给语法。现有 Transformer 可作 decoder 初始，架构整体不相同。 | 0.5–1.5 |
| L09 Colin Raffel 等 · JMLR 2020 · [Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer](https://jmlr.org/papers/v21/20-074.html) | encoder–decoder；sentinel 折叠缺失跨度，预测跨度而非整个原文 | 有 trainer/配置/数据和预训练权重说明。[GitHub](https://github.com/google-research/text-to-text-transfer-transformer) | 直接移植目标和统一遮盖预算到 D2；保持本地因果 formatter。不能严格加载 T5 checkpoint，只复用 MatterGPT 原权重及目标设计。 | 0.12–0.35 |
| L10 Kaitao Song, Xu Tan, Tao Qin, Jianfeng Lu, Tie-Yan Liu · ICML 2019 · [MASS: Masked Sequence to Sequence Pre-training for Language Generation](https://proceedings.mlr.press/v97/song19d.html) | encoder–decoder；编码看到未遮段，解码遮盖连续片段 | README 有预训练/微调与中英预训练模型入口。[GitHub](https://github.com/microsoft/MASS) | 等面积 D2 的强控制；不采用翻译 tokenizer 或权重。架构改变不能整份加载 MatterGPT；目标可复用。 | 0.20–0.60 |
| L11 Daniel Fried 等 · ICLR 2023 · [InCoder: A Generative Model for Code Infilling and Synthesis](https://arxiv.org/abs/2204.05999) | decoder-only；把缺失区移到尾端预测的 causal infilling | 可访问示例、HF 1B/6B 权重链接；完整工业预训练流水线未核实。[GitHub](https://github.com/dpfried/incoder) | 同架构重用 MatterGPT，把代码的缺失区换成 SLICES 事件，复用原词表并保留源坐标。复用 MatterGPT 词表和所有同形状主干权重；不用代码权重。 | 0.12–0.35 |
| L12 Zhengxiao Du 等 · ACL 2022 · [GLM: General Language Model Pretraining with Autoregressive Blank Infilling](https://arxiv.org/abs/2103.10360) | 单主干；blank infilling，遮盖跨度自回归及二维位置 | README 含训练/微调入口和 GLM 权重；完整数据运行未复核。[GitHub](https://github.com/THUDM/GLM) | 借源位置定位，保留既有 causal mask；二维位置从轻量适配开始。原位置和 head 可保留；双向 prompt 不直接启用。 | 0.18–0.5 |
| L13 Ross Irwin, Spyridon Dimitriadis, Jiazhen He, Esben Jannik Bjerrum · MLST 2022 卷（2021 online） · [Chemformer: a pre-trained transformer for computational chemistry](https://doi.org/10.1088/2632-2153/ac3ffb) | 分子 SMILES encoder–decoder；损坏 SMILES 重建和下游迁移 | README 载训练、数据处理和预训练模型说明。[GitHub](https://github.com/MolecularAI/Chemformer) | 借化学语法去噪作为正对照，SLICES 边与周期槽必须重做。原分子词表/模型不兼容，依同任务比较。 | 0.35–1.0 |
| L14 Zhenyu Hou 等 · KDD 2022 · [GraphMAE: Self-Supervised Masked Graph Autoencoders](https://arxiv.org/abs/2205.10803) | 掩盖图节点属性，GNN 编码解码，自监督重建 | 有 main.py 与 configs.yml；对应任务公开预训练权重未核实。[GitHub](https://github.com/THUDM/GraphMAE) | 借图依赖遮盖及随机锚点对照；不能把真未来图送到自由生成模型。GNN 不能权重直迁；D5 仍可沿用 MatterGPT。 | 0.18–0.60 |
| L15 Matt J. Kusner, Brooks Paige, José Miguel Hernández-Lobato · ICML 2017 · [Grammar Variational Autoencoder](https://proceedings.mlr.press/v70/kusner17a.html) | 语法生成规则的 VAE；约束有效的推导规则 | 仓库有训练入口和语法数据处理；完整复现所需确切权重未核实。[GitHub](https://github.com/mkusner/grammarVAE) | 可作为真事件定义和语法投影参考；VAE 非本轮模型。只复用 parser 约束；checkpoint 不兼容。 | 0.35–0.90 |
| L16 Yixin Dong 等 · MLSys 2025 · [XGrammar: Flexible and Efficient Structured Generation Engine for Large Language Models](https://arxiv.org/abs/2411.15100) | LLM 解码；增量解析、合法词元屏蔽和 mask 开销 | 推理引擎和 GrammarMatcher；自身无训练与权重。[GitHub](https://github.com/mlc-ai/xgrammar) | 供与 C2 区分；可借标准 mask 引擎，动态图覆盖还需自定义。使用已有自回归权重；只改变解码过滤。 | 0–0.15 |
| L17 Torsten Scholak, Nathan Schucher, Dzmitry Bahdanau · EMNLP 2021 · [PICARD: Parsing Incrementally for Constrained Auto-Regressive Decoding from Language Models](https://aclanthology.org/2021.emnlp-main.779/) | SQL；从候选前缀调用增量解析产生合法生成 | 官方有 T5 与 SQL 配置/运行入口；README 有已训练模型说明。[GitHub](https://github.com/ServiceNow/picard) | 比较 C2 的算法已有先例；评估 EOS/图闭合约束的领域差异。同 LM 原权重，换 parser 与 tokenizer 集成。 | 0–0.15 |

外部代码均仅浏览。新方法脚本直接从本地语法和历史权重接口开发。什么叫可复用以形状、语义及真实目标三者共同成立为准。
