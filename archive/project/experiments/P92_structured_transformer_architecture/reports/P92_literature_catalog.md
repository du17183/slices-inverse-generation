# P92 文献与原始源码核查

访问日 2026-11-28。论文收益逐篇保留其原任务、训练方式与尺度。四个 P92 原型都是本项目重实现。Git HEAD 与下载文件逐个核验，作者 README 和核心源码覆盖不同位置。没有可确认仓库的一律标记未核查。

## Hourglass · Hierarchical Transformers Are More Efficient Language Models

Nawrot, Tworkowski, Tyrolski, Kaiser, Wu, Szegedy, Michalewski，Findings of NAACL 2022。已核查方法与实验正文。 [论文](https://aclanthology.org/2022.findings-naacl.117.pdf)

- **原始结构** Shortening with pooling and upsampling, shifted in the autoregressive model。核心关系 `z_j=Pool(x_{j k:(j+1)k}); read only shifted support`。
- **训练与规模** Byte/image AR CE, enwik8 comparison includes 48M and 277M。
- **论文结果和消融** §4 and Tables 1–3 compare shortening schedules and operators with FLOP controls; enwik8 near 0.99 bpc。[Hourglass.txt](../sources/Hourglass.txt)，快速核查行 20, 52, 73, 79, 87, 89, 91, 132, 133。
- **适配与历史区别** Reuse causal shift contract only; HET adds a separate semantic event scale to the pretrained dual stream。潜在失败点为 Fixed blocks do not identify SLICES edge boundaries。
- **源码** [作者仓库 @31022d6cd7dd](https://github.com/google/trax/tree/31022d6cd7dd525ed11a04d84cd3936228499173)。封存文件见取证 JSON。

## MegaByte · MEGABYTE: Predicting Million-byte Sequences with Multiscale Transformers

Yu, Simig, Flaherty, Aghajanyan, Zettlemoyer, Lewis，arXiv 2023 edition。已核查方法与实验正文。 [论文](https://arxiv.org/pdf/2305.07185)

- **原始结构** Local byte decoder with fixed patches and global Transformer。核心关系 `p(x)=product_j product_i p(x_ji given x_<j,x_j,<i)`。
- **训练与规模** Autoregressive CE from scratch; 1.3B global/218M local in scaling comparison。
- **论文结果和消融** Table 5 enwik8 context-efficient 0.991 bpb for reported configuration; §§8.2–8.4 global/local ablation and stride。[MegaByte.txt](../sources/MegaByte.txt)，快速核查行 15, 24, 42, 95, 99, 176, 184, 208, 215。
- **适配与历史区别** Patch causality and transfer of readout idea; not checkpoint-compatible。潜在失败点为 SLICES context 415 and fixed token backbone limit hierarchy speedup。
- **源码** 可定位作者版本未核查。P92 实现标记 REIMPLEMENTATION。

## BLT · Byte Latent Transformer: Patches Scale Better Than Tokens

Pagnoni, Pasunuru, Rodriguez, Nguyen, Muller, Li, Zhou, Yu, Weston, Zettlemoyer, Ghosh, Lewis, Holtzman, Iyer，ACL 2025。已核查方法与实验正文。 [论文](https://aclanthology.org/2025.acl-long.453.pdf)

- **原始结构** Entropy-boundary patches and latent/global transformer with local encoder/decoder crossing attention。核心关系 `z_j=CrossAttn(pool_query_j,bytes_in_patch_j)`。
- **训练与规模** Byte CE; 8B comparison, matched 4T bytes in Table 2。
- **论文结果和消融** §7/Table 4 test patch type and crossing attention; Table 2 HellaSwagOriginal 79.1/80.7/80.6 across reported models。[BLT.txt](../sources/BLT.txt)，快速核查行 16, 31, 39, 45, 53, 54, 93, 95, 112。
- **适配与历史区别** P91/P88 entropy is not HET event definition; no BLT weights used。潜在失败点为 Cost of learned patching and changes to tokenizer obstruct exact replication。
- **源码** [作者仓库 @9774ed4fcc78](https://github.com/facebookresearch/blt/tree/9774ed4fcc78313f9f218295f3d7e4decdadf2ae)。封存文件见取证 JSON。

## HNet · Dynamic Chunking for End-to-End Hierarchical Sequence Modeling

Hwang, Wang, Gu，arXiv 2025 inspected。已核查方法与实验正文。 [论文](https://arxiv.org/pdf/2507.07955)

- **原始结构** Adjacent token routing, U-shaped dynamic encoder/main/decoder, progressive smoothing。核心关系 `p_i=(1−cos(q_i,k_{i−1}))/2`。
- **训练与规模** From-scratch byte modeling with compression loss; base and XL Table 1。
- **论文结果和消融** §3.3 remove smoothing/norm balance and change layer composition, §3.1 reports matched byte-level improvements。[HNet.txt](../sources/HNet.txt)，快速核查行 10, 40, 43, 46, 58, 65, 71, 131, 148。
- **适配与历史区别** Borrow causal visibility and stage bookkeeping only。潜在失败点为 HET has known boundaries, no learned chunk ratio or speed claim。
- **源码** [作者仓库 @3673fe1217eb](https://github.com/goombalab/hnet/tree/3673fe1217ebeb0d1438c7c71d58d32bdd190ec2)。封存文件见取证 JSON。

## SpaceByte · SpaceByte: Towards Deleting Tokenization from Large Language Modeling

Slagle，arXiv 2024 inspected。已核查方法与实验正文。 [论文](https://arxiv.org/pdf/2404.14408)

- **原始结构** Large blocks at a subset of byte positions, shallow local blocks everywhere。核心关系 `h_t=Global(h_t,past selected) for boundary positions`。
- **训练与规模** Autoregressive CE; multiple compute scales in Tables 1–3。
- **论文结果和消融** Table 1 BpB under equal training budget and discussion of boundary selection。[SpaceByte.txt](../sources/SpaceByte.txt)，快速核查行 12, 17, 18, 19, 33, 56, 63, 67, 68。
- **适配与历史区别** Deterministic structural event scheduling is a related inductive bias。潜在失败点为 Space heuristics do not transfer to element/index/period typed grammar。
- **源码** [作者仓库 @321111315c92](https://github.com/kjslag/spacebyte/tree/321111315c92bce0bc2f9f1630cb0bc82b897c57)。封存文件见取证 JSON。

## PerceiverAR · General-purpose, long-context autoregressive modeling with Perceiver AR

Hawthorne, Jaegle, Cangea, Borgeaud, Nash, Malinowski, Dieleman, Vinyals, Botvinick, Simon, Sheahan, Zeghidour, Alayrac, Carreira, Engel，ICML 2022。已核查方法与实验正文。 [论文](https://proceedings.mlr.press/v162/hawthorne22a/hawthorne22a.pdf?pdf=1)

- **原始结构** Causal cross-attention from fewer output latents to long input followed by latent causal stack。核心关系 `z=CrossAttn(q_suffix,K(x),V(x); causal mask)`。
- **训练与规模** AR next-token objective, long-context PG-19 and media models in §4。
- **论文结果和消融** §4/context scaling and appendix compare related baselines; fewer latents decouple depth cost。[PerceiverAR_1.txt](../sources/venue/PerceiverAR_1.txt)，快速核查行 16, 26, 36, 42, 46, 65, 66, 68, 72。
- **适配与历史区别** Reparameterize event prefix readout, which is an additive stream。潜在失败点为 No token compression in HET native path and no arbitrary 100k window。
- **源码** [作者仓库 @cc756f5e43f3](https://github.com/google-research/perceiver-ar/tree/cc756f5e43f3863733d58e41f701716558184d62)。封存文件见取证 JSON。

## Funnel · Funnel-Transformer: Filtering out Sequential Redundancy for Efficient Language Processing

Dai, Lai, Yang, Le，NeurIPS 2020。已核查方法与实验正文。 [论文](https://arxiv.org/pdf/2006.03236v1)

- **原始结构** Pooling queries stages, sequence-level encoder then token decoder。核心关系 `h'=MHA(Pool(h),h,h)`。
- **训练与规模** Encoder pretraining and task fine-tuning; 12/24-layer comparisons。
- **论文结果和消融** Tables 4–5 compare downstream quality, compute and operator settings。[Funnel.txt](../sources/Funnel.txt)，快速核查行 9, 37, 38, 72, 74, 103, 128, 129, 143。
- **适配与历史区别** Pool-first design is relevant; original symmetric visibility cannot be reused。潜在失败点为 Masking future is essential for an AR SLICES stream。
- **源码** [作者仓库 @1085523bc768](https://github.com/laiguokun/Funnel-Transformer/tree/1085523bc768e499d8c55edf6af0d70cb1cd27d2)。封存文件见取证 JSON。

## TransformerXL · Transformer-XL: Attentive Language Models Beyond a Fixed-Length Context

Dai, Yang, Yang, Carbonell, Le, Salakhutdinov，ACL 2019。已核查方法与实验正文。 [论文](https://aclanthology.org/P19-1285.pdf)

- **原始结构** Cache previous segment states with relative position attention。核心关系 `h'_t=Attn(h_t,[SG(h_prev);h])`。
- **训练与规模** AR LM, 277M largest enwik8 row。
- **论文结果和消融** Table 2 enwik8 0.99 bpc, ablation distinguishes recurrence and relative position。[TransformerXL.txt](../sources/TransformerXL.txt)，快速核查行 19, 73, 76, 120, 182, 245, 280, 296, 298。
- **适配与历史区别** Only segment cache discipline transfers; HET addresses event order not more context。潜在失败点为 Same-token sectional cache is not event inference。
- **源码** [作者仓库 @44781ed21dba](https://github.com/kimiyoung/transformer-xl/tree/44781ed21dbaec88b280f74d9ae2877f52b492a5)。封存文件见取证 JSON。

## PointerNet · Pointer Networks

Vinyals, Fortunato, Jaitly，NeurIPS 2015。已核查方法与实验正文。 [论文](https://arxiv.org/pdf/1506.03134)

- **原始结构** Attention distribution indexes candidate input positions。核心关系 `p(j|i)=softmax_j(v^T tanh(W1 e_j+W2 d_i))`。
- **训练与规模** Seq2seq RNN supervised on hull, triangulation and TSP; lengths varied。
- **论文结果和消融** §4 Tables 1–2 with fixed-vocabulary attention controls and held-out input lengths。[PointerNet.txt](../sources/PointerNet.txt)，快速核查行 5, 16, 27, 36, 40, 58, 136, 151, 171。
- **适配与历史区别** PRA reuses normalized address choice, while target first declares its own nodes。潜在失败点为 P35 indicates pure replacement can hurt strongly。
- **源码** 可定位作者版本未核查。P92 实现标记 REIMPLEMENTATION。

## CopyNet · Incorporating Copying Mechanism in Sequence-to-Sequence Learning

Gu, Lu, Li, Li，ACL 2016。已核查方法与实验正文。 [论文](https://arxiv.org/pdf/1603.06393)

- **原始结构** Generation and copying compete in shared normalization with selective read。核心关系 `p(y)=p_gen(y)+sum_{j:x_j=y}p_copy(j)`。
- **训练与规模** Encoder-decoder MLE; synthetic sequence and summarization models。
- **论文结果和消融** §4 tests family and copy rate, Table 1 synthetic with variable copy loads。[CopyNet.txt](../sources/CopyNet.txt)，快速核查行 18, 228, 245, 270, 309, 329, 333, 334, 343。
- **适配与历史区别** PRA uses a first-to-later within-sequence target reference, not source-encoder copy。潜在失败点为 No external source sequence at inference。
- **源码** 可定位作者版本未核查。P92 实现标记 REIMPLEMENTATION。

## PointerGenerator · Get To The Point: Summarization with Pointer-Generator Networks

See, Liu, Manning，ACL 2017。已核查方法与实验正文。 [论文](https://arxiv.org/pdf/1704.04368)

- **原始结构** Pointer mixture plus optional cumulative coverage。核心关系 `p(w)=p_gen p_vocab(w)+(1−p_gen) Σ_{pos:wpos=w}a_pos`。
- **训练与规模** 128-d embeddings and 256-d hidden seq2seq MLE; coverage variant。
- **论文结果和消融** Table 1 pointer+coverage ROUGE-1/2/L 39.53/17.28/36.38, with plain pointer row。[PointerGenerator.txt](../sources/PointerGenerator.txt)，快速核查行 22, 44, 47, 77, 230, 255, 258, 259, 264。
- **适配与历史区别** Mixture math supports PRA transfer while grammar is held fixed。潜在失败点为 Summarization coverage loss not imported; repeated nodes can be valid。
- **源码** [作者仓库 @b29e986f24fd](https://github.com/abisee/pointer-generator/tree/b29e986f24fdd01a6b6d6008187c5c887f0be282)。封存文件见取证 JSON。

## PointerSentinel · Pointer Sentinel Mixture Models

Merity, Xiong, Bradbury, Socher，ICLR 2017。已核查方法与实验正文。 [论文](https://arxiv.org/pdf/1609.07843)

- **原始结构** Pointer to recent context with learned sentinel as switch。核心关系 `p(w)=g p_vocab(w)+(1−g)p_ptr(w)`。
- **训练与规模** Penn Treebank/WikiText-2 LM, recurrent mixture with parameter table。
- **论文结果和消融** Table 2 compares recurrent controls and mixture, with region dependent gains。[PointerSentinel.txt](../sources/PointerSentinel.txt)，快速核查行 16, 103, 106, 213, 217, 229, 277, 305, 307。
- **适配与历史区别** PRA uses typed declaration bank rather than copying any recent word。潜在失败点为 PTB vocabulary repeats differ from element to index references。
- **源码** [作者仓库 @1d466ec58756](https://github.com/salesforce/awd-lstm-lm/tree/1d466ec5875675ca6b6f0caacbb741240a29da9e)。封存文件见取证 JSON。

## Copycat · Deep Copycat Networks for Text-to-Text Generation

Ive, Madhyastha, Specia，EMNLP-IJCNLP 2019。已核查方法与实验正文。 [论文](https://aclanthology.org/D19-1318.pdf)

- **原始结构** Transformer encoder-decoder attention reused for copying with a learned selector。核心关系 `p(y)=mixture(word head, source1 pointer, optional source2 pointer)`。
- **训练与规模** Transformer MLE for automated post-editing and summarization。
- **论文结果和消融** Tables 1/4 compare ROUGE and HTER/BLEU, source copying and vocabulary choices。[Copycat.txt](../sources/Copycat.txt)，快速核查行 9, 17, 22, 40, 51, 56, 64, 68, 90。
- **适配与历史区别** PRA shares probability semantics but declares online keys and emits numeric references。潜在失败点为 Sometimes copy helps only source-overlap cases。
- **源码** 可定位作者版本未核查。P92 实现标记 REIMPLEMENTATION。

## CopyReference · Pointer: Linear-Complexity Long-Range Modeling without Pre-training

Li，arXiv 2025 inspected。已核查方法与实验正文。 [论文](https://arxiv.org/pdf/2508.02631)

- **原始结构** Layerwise pointer chaining over sparse relationships。核心关系 `z_t=Σ_{j in selected pointers} a_tj v_j`。
- **训练与规模** Copy synthetic sequences and efficiency benchmarks; no MatterGPT weights。
- **论文结果和消融** §5 Tables 1–2 state >95% copy accuracy up to distance 2,048, with comparisons to full attention。[CopyReference.txt](../sources/CopyReference.txt)，快速核查行 9, 13, 16, 23, 25, 32, 43, 51, 52。
- **适配与历史区别** Sparse routing displays a different role from PRA output copying。潜在失败点为 Preprint evidence and sequence lengths are not MatterGPT treatment effects。
- **源码** 可定位作者版本未核查。P92 实现标记 REIMPLEMENTATION。

## GraphRNN · GraphRNN: Generating Realistic Graphs with Deep Auto-regressive Models

You, Ying, Ren, Hamilton, Leskovec，ICML 2018。已核查方法与实验正文。 [论文](https://proceedings.mlr.press/v80/you18a/you18a.pdf)

- **原始结构** Outer node recurrent state and inner adjacent-edge sequence。核心关系 `p(S^pi)=Π_i p(S_i|S_<i); p(S_i)=Π_j p(edge_ij|prefix)`。
- **训练与规模** Supervised edge likelihood across graph datasets, RNN and MLP variants。
- **论文结果和消融** §5 Tables compare MMD in degrees, clustering, orbits and BFS ordering。[GraphRNN.txt](../sources/GraphRNN.txt)，快速核查行 5, 29, 42, 65, 140, 344, 351, 352, 353。
- **适配与历史区别** PRA compares explicit references, FEPT preserves the existing lexical stream。潜在失败点为 Graph order and no periodic labels prevent direct weight reuse。
- **源码** [作者仓库 @3444b8ad2fd7](https://github.com/JiaxuanYou/graph-generation/tree/3444b8ad2fd7ecb6ade45086b4c75f8e2e9f29d1)。封存文件见取证 JSON。

## GRAN · Efficient Graph Generation with Graph Recurrent Attention Networks

Liao, Li, Song, Wang, Hamilton, Duvenaud, Urtasun, Zemel，NeurIPS 2019。已核查方法与实验正文。 [论文](https://proceedings.neurips.cc/paper_files/paper/2019/file/d0921d442ee91b896ad95059d13df618-Paper.pdf)

- **原始结构** Blockwise graph generator, attention message passing and mixture of Bernoullis。核心关系 `p(block)=Σ_k π_k Π_e Bern(A_e;θ_ke)`。
- **训练与规模** Graph likelihood over canonical orderings and block configurations。
- **论文结果和消融** Paper §4 evaluates graph MMD and blocks/stride trade-offs, up to 5,000 nodes。[GRAN_0.txt](../sources/venue/GRAN_0.txt)，快速核查行 37, 84, 172, 315, 351, 357, 385, 388, 395。
- **适配与历史区别** Motivates independent event prior; P63 already studies representation likelihood。潜在失败点为 Independent block emission is outside frozen SLICES decode transitions。
- **源码** [作者仓库 @fc9c04a3f002](https://github.com/lrjconan/GRAN/tree/fc9c04a3f002c55acf892f864c03c6040947bc6b)。封存文件见取证 JSON。

## DeepGMG · Learning Deep Generative Models of Graphs

Li, Vinyals, Dyer, Pascanu, Battaglia，arXiv 2018 inspected。已核查方法与实验正文。 [论文](https://arxiv.org/pdf/1803.03324)

- **原始结构** AddNode/AddEdge/AddSelect through graph propagation。核心关系 `p(a)=Π_t p(a_t|G_t)`。
- **训练与规模** Autoregressive action NLL on molecular and graph datasets。
- **论文结果和消融** Tables on molecular validity/action order and propagation grouped competitors。[DeepGMG.txt](../sources/DeepGMG.txt)，快速核查行 15, 69, 140, 149, 168, 179, 219, 251, 259。
- **适配与历史区别** Typed structured prediction relates to FEPT; no graph network added here。潜在失败点为 Routine generation order can shape metrics and validity。
- **源码** 可定位作者版本未核查。P92 实现标记 REIMPLEMENTATION。

## GraphGen · GraphGen: A Scalable Approach to Domain-agnostic Labeled Graph Generation

Goyal, Jain, Ranu，WWW 2020。已核查方法与实验正文。 [论文](https://arxiv.org/pdf/2001.08184)

- **原始结构** Minimum DFS code linearization and autoregressive tuple prediction。核心关系 `p(DFS)=Π_t p(tuple_t|history)`。
- **训练与规模** Labeled node/edge recurrent prediction on graph corpora。
- **论文结果和消融** §5 includes validity/label statistics and comparison to GraphRNN; DFS avoids some order redundancies。[GraphGen.txt](../sources/GraphGen.txt)，快速核查行 7, 23, 32, 48, 80, 93, 176, 195, 240。
- **适配与历史区别** FEPT does not change the sequence or assume globally canonical graph。潜在失败点为 Reference vocab, periodic shifts, and inequivalent representations differ from DFS data。
- **源码** [作者仓库 @626ab73a1a4e](https://github.com/idea-iitd/graphgen/tree/626ab73a1a4ecf2b2c1863c0f4d63eeee3023240)。封存文件见取证 JSON。

## AdaptiveSoftmax · Efficient softmax approximation for GPUs

Grave, Joulin, Cissé, Grangier, Jégou，ICML 2017。已核查方法与实验正文。 [论文](https://arxiv.org/pdf/1609.04309)

- **原始结构** Learn frequent classes and broader cluster distributions with independent tails。核心关系 `p(w)=p(cluster(w))p(w|cluster(w))`。
- **训练与规模** LM likelihood on One Billion Word and Penn Treebank, RNN/large vocabulary。
- **论文结果和消融** §4 timing and perplexity against hierarchical and sampled alternatives。[AdaptiveSoftmax.txt](../sources/AdaptiveSoftmax.txt)，快速核查行 14, 17, 23, 35, 57, 62, 79, 114, 162。
- **适配与历史区别** Exact probability factorization corresponds to FEPT, groups fixed by materials type。潜在失败点为 183 words means vocabulary scaling benefit unlikely。
- **源码** [作者仓库 @279432271064](https://github.com/facebookresearch/adaptive-softmax/tree/2794322710643eabfa6ac9456c4928c771a1c08f)。封存文件见取证 JSON。

## SyntaxNet · Globally Normalized Transition-Based Neural Networks

Andor, Alberti, Weiss, Severyn, Presta, Ganchev, Petrov, Collins，ACL 2016。已核查方法与实验正文。 [论文](https://arxiv.org/pdf/1603.06042)

- **原始结构** Action transition network and beam-approximated globally normalized likelihood。核心关系 `p(a_1:T)∝exp(Σ_t score(a_t,s_t))`。
- **训练与规模** POS tagging and parsing with local/global normalization。
- **论文结果和消融** §4 Tables 1–3 compare local, global and beam settings。[SyntaxNet.txt](../sources/SyntaxNet.txt)，快速核查行 42, 65, 326, 328, 331, 333, 340, 342, 345。
- **适配与历史区别** P92 stays locally normalized and uses state as input, not reranking。潜在失败点为 Teacher parsing has external sentence; full normalization would change objectives and cost。
- **源码** [作者仓库 @8f3b2e48fff9](https://github.com/tensorflow/models/tree/8f3b2e48fff92a7fa8d504908b51a6eb51e868a0)。封存文件见取证 JSON。

## RNNG · Recurrent Neural Network Grammars

Dyer, Kuncoro, Ballesteros, Smith，NAACL 2016。已核查方法与实验正文。 [论文](https://arxiv.org/pdf/1602.07776v1)

- **原始结构** Stack state, explicit parse/open/reduce/emit actions。核心关系 `p(x,y)=Π_t p(action_t|stack,buffer,action history)`。
- **训练与规模** Generative/joint MLE or discriminative transition modeling on PTB and CTB。
- **论文结果和消融** §5 Tables 2–4 distinguish discriminative/generative parsing/perplexity。[RNNG.txt](../sources/RNNG.txt)，快速核查行 49, 226, 235, 254, 256, 257, 307, 310, 320。
- **适配与历史区别** Prefix parser can encode model state, but no explicit action tokens inserted into SLICES。潜在失败点为 Hidden syntax trees need construction, and cross event geometry absent。
- **源码** [作者仓库 @439950aa30ce](https://github.com/clab/rnng/tree/439950aa30ce1190f948c74ae4ef2fd17ae7a8d3)。封存文件见取证 JSON。

## TransformerGrammars · Transformer Grammars: Augmenting Transformer Language Models with Syntactic Inductive Biases at Scale

Sartran, Barrett, Kuncoro, Stanojević, Blunsom, Dyer，TACL 2022。已核查方法与实验正文。 [论文](https://aclanthology.org/2022.tacl-1.81.pdf)

- **原始结构** Recursive composition and causal action-dependent mask。核心关系 `p(y)=Π_t p(y_t|restricted past and composed states)`。
- **训练与规模** Autoregressive actions for syntax and document LM; model tables by regime。
- **论文结果和消融** §4–5 compare recursive constraints against ordinary attention and note harm for long document context。[TransformerGrammars.txt](../sources/TransformerGrammars.txt)，快速核查行 83, 127, 289, 311, 333, 342, 346, 406, 414。
- **适配与历史区别** HET places a projected event lens alongside full Token stream; PSCT preserves prior masks。潜在失败点为 P18 pairwise bias and P57 memory remain explicit negative histories。
- **源码** [作者仓库 @0f546f025121](https://github.com/google-deepmind/transformer_grammars/tree/0f546f025121b77fc3514c49d36c0a30944ca078)。封存文件见取证 JSON。

## StructuralGuidance · Structural Guidance for Transformer Language Models

Qian, Naseem, Levy, Astudillo，ACL-IJCNLP 2021。已核查方法与实验正文。 [论文](https://aclanthology.org/2021.acl-long.289.pdf)

- **原始结构** Joint generation of grammar actions or scaffolding loss for prefix parser state。核心关系 `L=L_word+λ L_parse`。
- **训练与规模** From-scratch language modeling with syntactic supervision on corpus subsets。
- **论文结果和消融** §3–4 and Figures compare structurally guided with small and larger unmodified LMs。[StructuralGuidance.txt](../sources/StructuralGuidance.txt)，快速核查行 9, 10, 30, 39, 78, 163, 219, 244, 250。
- **适配与历史区别** PSCT conditions causal representation and does not use gold future structure targets。潜在失败点为 Teacher forcing outcomes need C0 and C2 validation。
- **源码** 可定位作者版本未核查。P92 实现标记 REIMPLEMENTATION。

## PICARD · PICARD: Parsing Incrementally for Constrained Auto-Regressive Decoding from Language Models

Scholak, Schucher, Bahdanau，EMNLP 2021。已核查方法与实验正文。 [论文](https://arxiv.org/pdf/2109.05093)

- **原始结构** Incremental parser checks function over partially emitted SQL。核心关系 `p'(token)∝p(token) I[ parser accepts token extension ]`。
- **训练与规模** Pretrained T5 variants and fine-tuning, Spider/CoSQL including T5-3B。
- **论文结果和消融** §4 Tables 1–2 compare filtering modes and execution/EM。[PICARD.txt](../sources/PICARD.txt)，快速核查行 15, 36, 45, 79, 91, 145, 147, 150, 167。
- **适配与历史区别** Preserves architecture. Proper analogy for C2 alone, not FEPT or HET。潜在失败点为 End-to-end graph/geometric success cannot be certified by surface grammar。
- **源码** [作者仓库 @6a252386bed6](https://github.com/ServiceNow/picard/tree/6a252386bed6d4233f0f13f4562d8ae8608e7445)。封存文件见取证 JSON。

## GCD · Grammar-Constrained Decoding for Structured NLP Tasks without Finetuning

Geng, Josifoski, Peyrard, West，EMNLP 2023。已核查方法与实验正文。 [论文](https://aclanthology.org/2023.emnlp-main.674.pdf)

- **原始结构** Input-dependent allowed vocabulary from incremental parser。核心关系 `p'(id|x)=p(id|x)I[id∈A(x,input)]/mass`。
- **训练与规模** No fine-tuning in the constraint method; intervention on several model sizes。
- **论文结果和消融** §4–5/Tables 1–4 include benchmarks and latency by max token candidates。[GCD.txt](../sources/GCD.txt)，快速核查行 24, 67, 104, 107, 110, 173, 230, 275, 281。
- **适配与历史区别** Baseline mechanism analogy for C2; PSCT reads observed-state features to change probabilities。潜在失败点为 Results depend on expressive grammar, coverage and tokenization。
- **源码** [作者仓库 @d45378338131](https://github.com/epfl-dlab/GCD/tree/d45378338131a7fc08fc06aeec5eee26238cb25d)。封存文件见取证 JSON。

## MatterGPT · MatterGPT: A Generative Transformer for Multi-Property Inverse Design of Solid-State Materials

Chen, Wang, Deng, Liu, Chen, Zhang, Wang, Xiao，arXiv 2024 edition。已核查方法与实验正文。 [论文](https://arxiv.org/pdf/2408.07608)

- **原始结构** SLICES token generation with condition and structural reconstruction。核心关系 `p(x|c)=Π_t p(x_t|x_<t,c)`。
- **训练与规模** Conditional transformer; local reproducibility depends on exact checkpoint bundle。
- **论文结果和消融** Results §3 separate formation energy and band gap with DFT analyses; different task-specific success and broad tail。[MatterGPT.txt](../sources/MatterGPT.txt)，快速核查行 47, 54, 61, 89, 111, 139, 141, 153, 160。
- **适配与历史区别** Local v4.0.2 checkpoint/SHA is exact anchor, not an external checkpoint migration。潜在失败点为 P92 energy windows and independent proxy horizons differ from original DFT experiment。
- **源码** [作者仓库 @94ef8e079b69](https://github.com/xiaohang007/SLICES/tree/94ef8e079b69c37138159805e3c701b8df87a5d7)。封存文件见取证 JSON。

## InCoder · InCoder: A Generative Model for Code Infilling and Synthesis

Fried, Aghajanyan, Lin, Wang, Wallace, Shi, Zhong, Yih, Zettlemoyer, Lewis，ICLR 2023。已核查方法与实验正文。 [论文](https://arxiv.org/pdf/2204.05999v3)

- **原始结构** Causal infilling with moved masked spans。核心关系 `p(original visible, then sentinel-delimited target spans)=Π p(next|prefix)`。
- **训练与规模** Decoder transformers 1.3B and 6.7B with code/English autoregressive training。
- **论文结果和消融** §4–5/Tables code completion, infilling compared with left-to-right model; visible suffix helps masked-span tasks。[InCoder_1.txt](../sources/venue/InCoder_1.txt)，快速核查行 50, 233, 234, 240, 243, 247, 252, 255, 256。
- **适配与历史区别** P43/P44 prior, not HET online event stream。潜在失败点为 Observed suffix available for editing is disallowed at SLICES generation time。
- **源码** [作者仓库 @428012b76151](https://github.com/dpfried/incoder/tree/428012b761516bc9e8d9b5db9021914aab1f07b0)。封存文件见取证 JSON。

## StructCoder · StructCoder: Structure-Aware Transformer for Code Generation

Tipirneni, Zhu, Reddy，ACM TOSEM 2024。已核查方法与实验正文。 [论文](https://arxiv.org/pdf/2206.05239)

- **原始结构** T5-style encoder with AST/DFG structure, decoder predicts paths and flow。核心关系 `L=L_token+λ1 L_AST+λ2 L_DFG`。
- **训练与规模** Pretrained CodeT5 base, structure-aware denoising and downstream tasks。
- **论文结果和消融** §4.3.1 and Tables 5/8 component ablations, Table code-translation StructCoder BLEU 84.43 Java→C#。[StructCoder.txt](../sources/StructCoder.txt)，快速核查行 21, 33, 98, 102, 103, 105, 121, 122, 125。
- **适配与历史区别** Closest to P54 auxiliary structure prediction; FEPT directly changes likelihood。潜在失败点为 Full target AST for supervision cannot serve as an inference feature。
- **源码** [作者仓库 @b3e5325cf9ae](https://github.com/reddy-lab-code-research/StructCoder/tree/b3e5325cf9ae5a94b669a35f5b065ae1b2fa09c5)。封存文件见取证 JSON。

## Transformer · Attention Is All You Need

Vaswani, Shazeer, Parmar, Uszkoreit, Jones, Gomez, Kaiser, Polosukhin，NeurIPS 2017。已核查方法与实验正文。 [论文](https://papers.nips.cc/paper_files/paper/2017/file/3f5ee243547dee91fbd053c1c4a845aa-Paper.pdf)

- **原始结构** Multi-head attention, masked decoder, encoder-decoder。核心关系 `Attn=softmax(QKᵀ/√d_k+mask)V`。
- **训练与规模** Encoder-decoder CE; 65M base/213M big。
- **论文结果和消融** §6 Table 2 big 28.4 en-de/41.0 en-fr; Table 3 varies attention heads and dimensions。[Transformer.txt](../sources/Transformer.txt)，快速核查行 17, 19, 32, 38, 58, 83, 90, 97, 218。
- **适配与历史区别** Unmodified local Causal SDPA and training path retained。潜在失败点为 Translation model performance is not crystal reconstruction evidence。
- **源码** [作者仓库 @bafdc1b67730](https://github.com/tensorflow/tensor2tensor/tree/bafdc1b67730430d38d6ab802cbd51f9d053ba2e)。封存文件见取证 JSON。

## Graphormer · Do Transformers Really Perform Bad for Graph Representation?

Ying, Cai, Luo, Zheng, Ke, He, Shen, Liu，NeurIPS 2021。已核查方法与实验正文。 [论文](https://arxiv.org/pdf/2106.05234)

- **原始结构** Graph structural encoding adds centrality, distance and edge information。核心关系 `a_ij=q_i k_j/√d+b_spatial+b_edge`。
- **训练与规模** Graph-level regression/classification. PCQM4M-LSC model tables。
- **论文结果和消融** §4.3/Table 5 ablate encodings, §§4.1–4.2 report task metrics。[Graphormer.txt](../sources/Graphormer.txt)，快速核查行 13, 19, 23, 37, 50, 71, 84, 103, 159。
- **适配与历史区别** P18 directly related; no re-use of post-completion graph distances in P92。潜在失败点为 Bidirectional input graph exists before readout, unlike generation。
- **源码** [作者仓库 @c55f56923c2d](https://github.com/microsoft/Graphormer/tree/c55f56923c2d7cd654161a6c84b28a2db65b5f3d)。封存文件见取证 JSON。

## 适配结论

HET 使用固定语法提交点、单层事件 Transformer 及保留可见 Token 主干。PRA 只在有已声明节点时混合可见地址分布。FEPT 共享词表并分开归一化词元组。PSCT 仅有当前状态调制。针对性的收益必须在固定 C0/C2 下重新评价。

## 易复查的原表数值

| 方法 | 原表或原节 | 已核对的数值 |
| --- | --- | --- |
| Pointer Networks | Tbl 1，50 点凸包 | 精确率 72.6% 对普通 Attention 38.9%。训练范围 5–50 的 Ptr-Net 在 200 点下降到 22.1%。 |
| CopyNet | Tbl 1，合成规则 x→xy | 精确率 77.5%，RNNSearch 2.6%。x→∅ 为 97.3% 对 99.0%。 |
| Pointer Sentinel | Tbl 2，PTB | 21M 模型 test ppl 80.8，20M variational LSTM 96.3。 |
| Copycat | Tbl 1，CNN/Daily Mail | ROUGE 39.15 / 17.60 / 36.17；直接引入复制不能假定所有指标改善。 |
| Funnel-Transformer | Tbl 1 | GLUE 平均 87.0 对 86.6，相关配置在表中为 B10-10-10 与 L24H1024。 |
| RNNG | Tbl 4 | PTB/CTB ppl 102.4 / 171.9，对 LSTM 的 113.4 / 207.3。 |
| PICARD | Tbl 1，Spider 开发 | T5-3B 原表无数据库内容行 EM 69.9→74.1，EX 71.4→76.3，beam size 4。 |
| GCD | Tbl 1，SynthIE-text-small | LLaMA-33B 四样例 micro-F1 17.5±1.0→36.0±0.7，原文为 90% 区间。 |
| Graphormer | Tbl 4，ZINC | 489,321 参数 SLIM 模型 test MAE 0.122±0.006，SAN 为 0.139±0.006。 |
| GRAN | §4.3–4.4 | stride=16 比 GraphRNN 超过 80 倍但样本质量明显下降。Tbl 2 分列混合数、块大小、顺序与 MMD。 |
| InCoder | Tbl 1、Fig 2、Tbl 5 | 在 HumanEval 单/多行遮盖中，相对同族从左到右及重排基线提高通过率和精确匹配。定义依赖已知右侧上下文。原文区间与 P92 不通用。 |

文件获取首次错误地将一个 arXiv 编号匹配为 Transformer Grammars，已核验 PDF 首标题并改以 ACL 发表版定位。原返回保留在 sources/rejected，主目录只用有 ACL SHA 记录的副本。两篇 PDF 的出版站点正文已检查，未将 HTML 访问验证页当成下载成功。
