# P90 Transformer 原始文献与实现

于 2026-11-28 核查。2020–2026 正文已核查 **52 篇**，另附 UT 与 ACT 两篇先行工作。源作者的收益均以原任务为单位。特定仓库当前提交与论文中实验的训练提交可能不同。仅拿到 README 的项目按文档核查记，未找到代码写明。

各家族正文数：Attention 11 / FFN/MoE 8 / Normalization/Residual 12 / Position 7 / Dynamic Depth 7 / Embedding/Output 4 / Other architecture 3。

| 方向 | 论文与作者 | 发表 | 原论文的对照与结果 | 适配判断 | 来源 |
| --- | --- | --- | --- | --- | --- |
| Attention | [Query-Key Normalization for Transformers](https://arxiv.org/abs/2010.04245) · Alex Henry, Prudhvi Raj Dachapally, Shubham Pawar, Yuxuan Chen | 2020 · Findings of EMNLP 2020 | Table 2 averages +0.928 BLEU over the strongest previous baseline on five low-resource translation pairs. | Add previously neutral interpolation at the final block on both branches. Estimate saturation, legal mass, and long references separately. | [原文索引](https://arxiv.org/pdf/2010.04245) / [作者材料](https://raw.githubusercontent.com/CyndxAI/QKNorm/c628cb5d21f1475ba95db779a175748ff9efe940/QKNorm/layers.py) / `c628cb5d21f1` |
| Attention | [Talking-Heads Attention](https://arxiv.org/abs/2003.02436) · Noam Shazeer, Zhenzhong Lan, Youlong Cheng, Nan Ding, Le Hou | 2020 · Preprint | Table 1, 12 heads of size 64, held-out ln(PPL) 1.678→1.641 at 524,288 updates. SQuAD dev F1 90.87→91.38. | Late-head mixing is distinct from P86 layer mixing and P85 per-head output gating. | [原文索引](https://arxiv.org/pdf/2003.02436) / [作者材料](https://raw.githubusercontent.com/tensorflow/mesh/e6798a2610a2c2f4c4cd236d8214422cb1ecc00a/mesh_tensorflow/transformer/transformer_layers.py) / `e6798a2610a2` |
| Attention | [Theory, Analysis, and Best Practices for Sigmoid Self-Attention](https://arxiv.org/abs/2409.04431) · Jason Ramapuram, Federico Danieli, Eeshan Dhekane, Floris Weers, Dan Busbridge, Pierre Ablin, Tatiana Likhomanenko et al. | 2025 · ICLR 2025 | Language/vision/speech ablations compare against tuned softmax. The paper reports a 17% inference-kernel speed advantage for FlashSigmoid over FlashAttention2 on H100. | Use an initially neutral single-block mix. Run native latency because P90 uses regular torch ops for the added path. | [原文索引](https://arxiv.org/pdf/2409.04431) / [作者材料](https://raw.githubusercontent.com/apple/ml-sigmoid-attention/76a8d3ad9ac8c074de92cbe3791768924e7ebd86/README.md) / `76a8d3ad9ac8` |
| Attention | [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245) · Joshua Ainslie, James Lee-Thorp, Michiel de Jong, Yury Zemlyanskiy, Federico Lebrón, Sumit Sanghai | 2023 · EMNLP 2023 | Decoder experiments find GQA close to MHA quality and comparable to MQA speed after uptraining with 5% of pretraining compute. | Park until a short-window H20 workload exhibits a material KV bottleneck. Eight to four groups halves only the affected cache. | [原文索引](https://arxiv.org/pdf/2305.13245) / [作者材料](https://raw.githubusercontent.com/google/flaxformer/399ea3a85e9807ada653fd0de1a9de627eb0acde/flaxformer/components/attention/dense_attention.py) / `399ea3a85e98` |
| Attention | [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135) · Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, Christopher Ré | 2022 · NeurIPS 2022 | Paper reports 15% end-to-end training speedup for BERT-large length 512 against the cited MLPerf 1.1 record, plus separate long-context results. | Existing MatterGPT uses torch scaled dot-product attention. Keep timing and profiler accounting explicit. | [原文索引](https://arxiv.org/pdf/2205.14135) / [作者材料](https://raw.githubusercontent.com/Dao-AILab/flash-attention/4b6dee0c070a169a770f2ee3ebc18f2f2a9ed558/README.md) / `4b6dee0c070a` |
| Attention | [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388) · Qwen Team | 2025 · Technical report | The report's multilingual, reasoning and coding tables compare complete Qwen3 models against contemporary Qwen2.5 and other LMs. They do not isolate QK-Norm as the source of a gain. | Context for QK stability and grouped attention. Only individual components enter P90. | [原文索引](https://arxiv.org/pdf/2505.09388) / [作者材料](https://raw.githubusercontent.com/QwenLM/Qwen3/7a2f61ffc7a20d47efcd2bf97f6f2bf52729042e/README.md) / `7a2f61ffc7a2` |
| FFN/MoE | [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202) · Noam Shazeer | 2020 · Preprint | Matched Table 1 final ln(PPL) GELU 1.679, ReLU 1.677, GEGLU 1.633, SwiGLU 1.636. | Two separate arms isolate gate activation choice at fixed late-block width. Overlap with P86 elementwise nonlinearity controls is partial. | [原文索引](https://arxiv.org/pdf/2002.05202) / [作者材料](https://raw.githubusercontent.com/google-research/text-to-text-transfer-transformer/42909aa15d1fbd16c69333aa474a00ae8ed9fde4/t5/models/mesh_transformer.py) / `42909aa15d1f` |
| FFN/MoE | [Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity](https://arxiv.org/abs/2101.03961) · William Fedus, Barret Zoph, Noam Shazeer | 2022 · JMLR 2022 | T5-based pretraining reports up to 7× speedup at matched computational resources in the cited experiments and a separate 4× comparison versus T5-XXL. | One late block, four experts, top-1 per token, no drops. Report routed usage and dense-capacity control. | [原文索引](https://arxiv.org/pdf/2101.03961) / [作者材料](https://raw.githubusercontent.com/google/flaxformer/399ea3a85e9807ada653fd0de1a9de627eb0acde/flaxformer/architectures/moe/routing.py) / `399ea3a85e98` |
| FFN/MoE | [DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models](https://arxiv.org/abs/2401.06066) · Damai Dai, Chengqi Deng, Chenggang Zhao, R.X. Xu, Huazuo Gao, Deli Chen et al. | 2024 · ACL 2024 | Table comparing the 2B model on the Pile reports loss 1.808 vs 1.867 for GShard 2B in the ablation. | Miniature shared plus routed model compared directly with Switch and DenseExperts. | [原文索引](https://arxiv.org/pdf/2401.06066) / [作者材料](https://raw.githubusercontent.com/deepseek-ai/DeepSeek-MoE/66edeee5a4f75cbd76e0316229ad101805a90e01/README.md) / `66edeee5a4f7` |
| FFN/MoE | [Mixture-of-Experts with Expert Choice Routing](https://arxiv.org/abs/2202.09368) · Yanqi Zhou, Tao Lei, Hanxiao Liu, Nan Du, Yanping Huang, Vincent Zhao, Andrew Dai, Zhifeng Chen, Quoc Le, James Laudon | 2022 · NeurIPS 2022 | Authors report more than 2× faster convergence for the 8B/64-expert configuration versus Switch in their pretraining comparison. | No direct run. A prefix-only capacity controller would need a separate proof and experiment. | [原文索引](https://arxiv.org/pdf/2202.09368) / [作者材料](https://raw.githubusercontent.com/google/flaxformer/399ea3a85e9807ada653fd0de1a9de627eb0acde/flaxformer/architectures/moe/routing.py) / `399ea3a85e98` |
| FFN/MoE | [From Sparse to Soft Mixtures of Experts](https://arxiv.org/abs/2308.00951) · Joan Puigcerver, Carlos Riquelme, Basil Mustafa, Neil Houlsby | 2024 · ICLR 2024 | Vision experiments compare ViT and sparse MoE. A 128-expert ViT-Huge configuration scales expert parameters substantially while its reported inference time rises around 2% relative to dense ViT-Huge. | No direct autoregressive run. Audit prevents data leakage via slot construction. | [原文索引](https://arxiv.org/pdf/2308.00951) / [作者材料](https://raw.githubusercontent.com/google-research/vision_transformer/64801f1b3b367b3611cc27a3d45cc22870a36fb3/README.md) / `64801f1b3b36` |
| FFN/MoE | [GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding](https://arxiv.org/abs/2006.16668) · Dmitry Lepikhin, HyoukJoong Lee, Yuanzhong Xu, Dehao Chen, Orhan Firat, Yanping Huang, Maxim Krikun, Noam Shazeer, Zhifeng Chen | 2021 · ICLR 2021 | Multilingual translation experiments include a sparse 600B-parameter model and prior large multilingual dense baseline. The 600B run trained for four days on 2,048 TPU v3 cores. | Capacity and parallel placement reference only. No cross-GPU expert sharding for P90. | [原文索引](https://arxiv.org/pdf/2006.16668) / [作者材料](https://raw.githubusercontent.com/tensorflow/lingvo/edd1f5dce1c0c19adf5ccf6b07c434041e019085/lingvo/core/gshard_layers.py) / `edd1f5dce1c0` |
| FFN/MoE | [ST-MoE: Designing Stable and Transferable Sparse Expert Models](https://arxiv.org/abs/2202.08906) · Barret Zoph, Irwan Bello, Sameer Kumar, Nan Du, Yanping Huang, Jeff Dean, Noam Shazeer, William Fedus | 2022 · Preprint | Reported ST-MoE-32B yields strong SuperGLUE results (91.2) compared with contemporary dense/sparse work. Whole-recipe score is not isolated z-loss benefit. | Prioritize load, entropy, drop auditing with the simple router. Do not add z-loss during first screen. | [原文索引](https://arxiv.org/pdf/2202.08906) / [作者材料](https://raw.githubusercontent.com/google/flaxformer/399ea3a85e9807ada653fd0de1a9de627eb0acde/flaxformer/architectures/moe/routing.py) / `399ea3a85e98` |
| FFN/MoE | [Mixtral of Experts](https://arxiv.org/abs/2401.04088) · Albert Q. Jiang, Alexandre Sablayrolles, Antoine Roux, Arthur Mensch, Blanche Savary et al. | 2024 · Technical report | Reports Llama 2 70B comparisons on English, maths and coding across Table 2, with Mixtral matching or exceeding many benchmarks. | Supports tracking active versus total. D20000 screen uses four small late-block experts. | [原文索引](https://arxiv.org/pdf/2401.04088) / [作者材料](https://raw.githubusercontent.com/mistralai/mistral-inference/9eaeb91c17450e09021b6065a1d5cc69876507c8/README.md) / `9eaeb91c1745` |
| Normalization/Residual | [NormFormer: Improved Transformer Pretraining with Extra Normalization](https://arxiv.org/abs/2110.09456) · Sam Shleifer, Jason Weston, Myle Ott | 2021 · Preprint | Paper’s 1.3B language model reaches equal perplexity 24% faster or improves perplexity by 0.27 at matched compute. | Track gradient profiles and full generation, rather than inferring structural gains from NLL. | [原文索引](https://arxiv.org/pdf/2110.09456) / [作者材料](https://raw.githubusercontent.com/facebookresearch/fairseq/3d262bb25690e4eb2e7d3c1309b1e9c406ca4b99/fairseq/modules/transformer_layer.py) / `3d262bb25690` |
| Normalization/Residual | [DeepNet: Scaling Transformers to 1,000 Layers](https://arxiv.org/abs/2203.00555) · Hongyu Wang, Shuming Ma, Li Dong, Shaohan Huang, Dongdong Zhang, Furu Wei | 2024 · IEEE TPAMI 2024 | 200-layer 3.2B multilingual model reports +5 BLEU over the cited 48-layer 12B baseline. Separate experiment trains 1,000 layers. | No standalone training at depth 8 per branch. Compare equations with residual scaling and branch-only norms. | [原文索引](https://arxiv.org/pdf/2203.00555) / [作者材料](https://raw.githubusercontent.com/microsoft/torchscale/4d1e0e82e5adf86dd424f1463192635b73fc8efc/torchscale/architecture/decoder.py) / `4d1e0e82e5ad` |
| Normalization/Residual | [ReZero is All You Need: Fast Convergence at Large Depth](https://arxiv.org/abs/2003.04887) · Thomas Bachlechner, Bodhisattwa Prasad Majumder, Huanru Henry Mao, Garrison W. Cottrell, Julian McAuley | 2021 · UAI 2021 | Enwiki8 experiments report reaching a fixed loss about 56% faster for a 12-layer ReZero model than their baseline. | Mechanism overlap with existing zero-initialized adapters. Study distinct vector LayerScale intervention. | [原文索引](https://arxiv.org/pdf/2003.04887) / [作者材料](https://raw.githubusercontent.com/majumderb/rezero/e2c94a825c5564217e8cf4d75a28d59cab1d7029/README.md) / `e2c94a825c55` |
| Normalization/Residual | [Going Deeper with Image Transformers](https://arxiv.org/abs/2103.17239) · Hugo Touvron, Matthieu Cord, Alexandre Sablayrolles, Gabriel Synnaeve, Hervé Jégou | 2021 · ICCV 2021 | CaiT family reaches 86.5% ImageNet top-1 in the reported complete image recipe, which also changes the class-attention stage. | Compare channel-selective reweighting with scalar gate recipes and gradient-driven stability claims. | [原文索引](https://arxiv.org/pdf/2103.17239) / [作者材料](https://raw.githubusercontent.com/facebookresearch/deit/7e160fe43f0252d17191b71cbb5826254114ea5b/cait_models.py) / `7e160fe43f02` |
| Normalization/Residual | [CogView: Mastering Text-to-Image Generation via Transformers](https://arxiv.org/abs/2105.13290) · Ming Ding et al. | 2021 · NeurIPS 2021 | Toy 64-layer Fig. 4 demonstrates overflow suppression with the combined recipe. Table 1 FID with blur radius 2 is 13.9 vs cited DALL-E 45.5, with different reranking. | Only sandwich normalization is transferred, with initially neutral blend. No image or reranking component. | [原文索引](https://proceedings.neurips.cc/paper/2021/file/a4d92e2cd541fca87e4620aba658316d-Paper.pdf) / [作者材料](https://raw.githubusercontent.com/THUDM/CogView/189a12bbe87227d3d127fa74abe968dd795cad39/mpu/sparse_transformer.py) / `189a12bbe872` |
| Normalization/Residual | [2 OLMo 2 Furious](https://arxiv.org/abs/2501.00656) · OLMo Team, Pete Walsh, Luca Soldaini, Dirk Groeneveld, Kyle Lo et al. | 2025 · Technical report | Report compares complete OLMo 2 releases with OLMo 1/openness baselines on downstream and training stability suites. No isolated transfer effect for SLICES. | Independent corroboration for norm placement analysis. No duplicate composite arm. | [原文索引](https://arxiv.org/pdf/2501.00656) / [作者材料](https://raw.githubusercontent.com/allenai/OLMo-core/29ab5b92b94322dbd6e28e7d39af5068b89a23dc/README.md) / `29ab5b92b943` |
| Position | [Contextual Position Encoding: Learning to Count What's Important](https://arxiv.org/abs/2405.18719) · Olga Golovneva, Tianlu Wang, Jason Weston, Sainbayar Sukhbaatar | 2024 · Preprint (2024); ICLR 2025 submission, acceptance unverified | Table 2 OOD Flip-Flop error 4.9% vs RoPE 20.3%, both sparse/dense OOD Selective Copy 0% vs RoPE 100%. Language-model and code perplexity are separate. | Neutral softmax-logit blend in the last block. Distinguish from P67 changing serialization and P18 explicit graph bias. | [原文索引](https://arxiv.org/html/2405.18719v2) / [作者材料](https://arxiv.org/html/2405.18719v2#A2) |
| Position | [Functional Interpolation for Relative Positions Improves Long Context Transformers](https://arxiv.org/abs/2310.04418) · Shanda Li, Chong You, Guru Guruganesh, Joshua Ainslie, Santiago Ontanon, Manzil Zaheer et al. | 2024 · ICLR 2024 | Section 4 reports PPL 21.24 at length 8192, 2.28 lower than the strongest cited Kerple baseline. | Compare actual 415-token endpoint references. Gains at 8K do not determine distant references in this setup. | [原文索引](https://arxiv.org/pdf/2310.04418) / [作者材料](https://raw.githubusercontent.com/google-research/google-research/215d34f3e54ac2151a866002fdbe6243a6a04631/README.md) / `215d34f3e54a` |
| Position | [Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation](https://arxiv.org/abs/2108.12409) · Ofir Press, Noah A. Smith, Mike Lewis | 2022 · ICLR 2022 | 1.3B model trained at 1024 matches reference perplexity at 2048 with 11% less training time and memory under the authors' comparison. | Low-cost control for whether a simple recency bias is as useful as contextual positions. | [原文索引](https://arxiv.org/pdf/2108.12409) / [作者材料](https://raw.githubusercontent.com/ofirpress/attention_with_linear_biases/4b92f28a005ead2567abe2359f633e73e08f3833/README.md) / `4b92f28a005e` |
| Position | [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864) · Jianlin Su, Yu Lu, Shengfeng Pan, Ahmed Murtadha, Bo Wen, Yunfeng Liu | 2024 · Neurocomputing 2024 | Table 1 WMT14 En–De BLEU 27.3→27.5 for the RoFormer substitution. Table 2 presents separate downstream benchmark results. | Tests whether adding phase information to the final blocks helps endpoint references. | [原文索引](https://arxiv.org/pdf/2104.09864) / [作者材料](https://raw.githubusercontent.com/ZhuiyiTechnology/roformer/dfc678ad506fc527ba17ead8db23cbe4d947a9b4/README.md) / `dfc678ad506f` |
| Position | [Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer](https://arxiv.org/abs/1910.10683) · Colin Raffel, Noam Shazeer, Adam Roberts, Katherine Lee, Sharan Narang et al. | 2020 · JMLR 2020 | Transfer study compares architecture/objective choices and reports broad benchmark results of the aggregate T5 recipe. It does not isolate our small relative-bias adaptation. | Evaluated technically, parked because coarse absolute distance duplicates the main axis of FIRE and ALiBi. | [原文索引](https://arxiv.org/pdf/1910.10683) / [作者材料](https://raw.githubusercontent.com/google-research/text-to-text-transfer-transformer/42909aa15d1fbd16c69333aa474a00ae8ed9fde4/README.md) / `42909aa15d1f` |
| Position | [The Impact of Positional Encoding on Length Generalization in Transformers](https://arxiv.org/abs/2305.19466) · Amirhossein Kazemnejad, Inkit Padhi, Karthikeyan Natesan Ramamurthy, Payel Das, Siva Reddy | 2023 · NeurIPS 2023 | NoPE generalizes well on several decoder algorithmic tasks in Table 3. Long-context behavior depends on task and learned attention. | No direct run. Evaluate as a from-scratch comparison only after demonstrating a need beyond 415 tokens. | [原文索引](https://arxiv.org/pdf/2305.19466) / [作者材料](https://raw.githubusercontent.com/McGill-NLP/length-generalization/ffae2f105fca54d0c1b727279576cae94473aa52/README.md) / `ffae2f105fca` |
| Position | [YaRN: Efficient Context Window Extension of Large Language Models](https://arxiv.org/abs/2309.00071) · Bowen Peng, Jeffrey Quesnelle, Honglu Fan, Enrico Shippole | 2024 · ICLR 2024 | Paper presents 128K context extension for Llama 2 with limited continued training and evaluates perplexity/retrieval at long contexts. | MatterGPT 415-token preregistration contains no long-window intervention. | [原文索引](https://arxiv.org/pdf/2309.00071) / [作者材料](https://raw.githubusercontent.com/jquesnelle/yarn/995db5b575e75230b3384d658f8b944c9662f775/README.md) / `995db5b575e7` |
| Dynamic Depth | [Mixture-of-Depths: Dynamically Allocating Compute in Transformer-Based Language Models](https://arxiv.org/abs/2404.02258) · David Raposo, Sam Ritter, Blake Richards, Timothy Lillicrap, Peter Conway Humphreys, Adam Santoro | 2024 · Preprint | The paper reports comparable language-model quality at reduced FLOPs and single-step sampling up to 50% faster in its best settings. | Record load, cache legality, actual latency and role selection. | [原文索引](https://arxiv.org/pdf/2404.02258) / 代码未核查 |
| Dynamic Depth | [Block-Recurrent Transformers](https://arxiv.org/abs/2203.07852) · DeLesley Hutchins, Imanol Schlag, Yuhuai Wu, Ethan Dyer, Behnam Neyshabur | 2022 · NeurIPS 2022 | Section 4/Table 1 reports performance above Transformer-XL at less than half its training step time for the specified comparison. | Reference for scope surrounding P57 and the proposed shared-depth arm. No direct same-configuration reuse. | [原文索引](https://arxiv.org/pdf/2203.07852) / [作者材料](https://raw.githubusercontent.com/google-research/meliad/cc1aef50bdcda007e7ea15be9b9a89b95996d17a/README.md) / `cc1aef50bdcd` |
| Dynamic Depth | [DeeBERT: Dynamic Early Exiting for Accelerating BERT Inference](https://arxiv.org/abs/2004.12993) · Ji Xin, Raphael Tang, Jaejun Lee, Yaoliang Yu, Jimmy Lin | 2020 · ACL 2020 | Table 1 compares entropy exits to full BERT/RoBERTa GLUE. Reported inference savings reach roughly 40% for some configurations. | No decoder transplant until KV and distribution-equivalence contract are addressed. | [原文索引](https://arxiv.org/pdf/2004.12993) / [作者材料](https://raw.githubusercontent.com/castorini/DeeBERT/563eac1c23dc274eceaf4309cae110012f6b7bb1/README.md) / `563eac1c23dc` |
| Dynamic Depth | [Confident Adaptive Language Modeling](https://arxiv.org/abs/2207.07061) · Tal Schuster, Adam Fisch, Jai Gupta, Mostafa Dehghani, Dara Bahri, Vinh Q. Tran, Yi Tay, Donald Metzler | 2022 · NeurIPS 2022 | Authors report up to around 3× estimated compute saving in T5 decoding for selected metrics with calibrated performance. | No direct run. Distinguish from P58 request-level allocation and P33 distribution-preserving speculative decoding. | [原文索引](https://arxiv.org/pdf/2207.07061) / [作者材料](https://raw.githubusercontent.com/google-research/t5x/2045b332cf19887885a74ef1bd6b2adb2a7ca634/t5x/contrib/calm/README.md) / `2045b332cf19` |
| Dynamic Depth | [DynaBERT: Dynamic BERT with Adaptive Width and Depth](https://arxiv.org/abs/2004.04037) · Lu Hou, Zhiqi Huang, Lifeng Shang, Xin Jiang, Xiao Chen, Qun Liu | 2020 · NeurIPS 2020 | Table 1 BERTBASE RTE 71.1, 0.75-width and 0.75-depth variant 73.3, 0.25-width and 0.5-depth 63.2. | No direct run. A separate identity-preserving cache retrofit is needed. | [原文索引](https://papers.nips.cc/paper/2020/file/6f5216f8d89b086c18298e043bfe48ed-Paper.pdf) / [作者材料](https://raw.githubusercontent.com/huawei-noah/Pretrained-Language-Model/0598f02d7fc4eaa7b4cbc1e9d7ab18bc875c24f9/DynaBERT/README.md) / `0598f02d7fc4` |
| Dynamic Depth | [FastBERT: A Self-distilling BERT with Adaptive Inference Time](https://arxiv.org/abs/2004.02178) · Weijie Liu, Peng Zhou, Zhe Zhao, Zhiruo Wang, Haotang Deng, Qi Ju | 2020 · ACL 2020 | Table 2 reports different accuracy/FLOP trade-offs on six Chinese text classification datasets. Advertised 2–11× range is tied to chosen confidence settings. | Included as closest early-exit baseline. No direct arm. | [原文索引](https://arxiv.org/pdf/2004.02178) / [作者材料](https://raw.githubusercontent.com/autoliuweijie/FastBERT/859632f67eb97b1624b26c8f8766972153e6382b/README.md) / `859632f67eb9` |
| Legacy depth | [Universal Transformers](https://arxiv.org/abs/1807.03819) · Mostafa Dehghani, Stephan Gouws, Oriol Vinyals, Jakob Uszkoreit, Łukasz Kaiser | 2019 · ICLR 2019 | At comparable parameter counts Table 7 gives WMT14 En–De Base 28.9 BLEU vs Transformer Base 28.0. This experiment does not enable ACT. | Distinct from P86 cross-layer averaging. Report decoder latency cost and role-level performance. | [原文索引](https://openreview.net/pdf?id=HyzdRiR9Y7) / [作者材料](https://raw.githubusercontent.com/tensorflow/tensor2tensor/bafdc1b67730430d38d6ab802cbd51f9d053ba2e/tensor2tensor/models/research/universal_transformer.py) / `bafdc1b67730` |
| Legacy depth | [Adaptive Computation Time for Recurrent Neural Networks](https://arxiv.org/abs/1603.08983) · Alex Graves | 2016 · Preprint | Synthetic and language experiments show adaptive step usage for inputs of varying difficulty. Source is the recurrent precursor to UT, outside the citation date criterion. | No independent arm. Candidate requires evidence beyond CausalMoD and RecurrentDepth. | [原文索引](https://arxiv.org/pdf/1603.08983) / 代码未核查 |
| Embedding/Output | [ALBERT: A Lite BERT for Self-Supervised Learning of Language Representations](https://arxiv.org/abs/1909.11942) · Zhenzhong Lan, Mingda Chen, Sebastian Goodman, Kevin Gimpel, Piyush Sharma, Radu Soricut | 2020 · ICLR 2020 | Report compares similar ALBERT-large and BERT-large configurations: roughly 18× fewer parameters, about 1.7× training speed. | Only embedding factorization enters P90. A 183-word vocabulary bounds overall savings. | [原文索引](https://arxiv.org/pdf/1909.11942) / [作者材料](https://raw.githubusercontent.com/google-research/albert/b772393d3dae115b493258ce8e37c17b2cc62100/modeling.py) / `b772393d3dae` |
| Embedding/Output | [DeFINE: Deep Factorized Input Token Embeddings for Neural Sequence Modeling](https://arxiv.org/abs/1911.12385) · Sachin Mehta, Rik Koncel-Kedziorski, Mohammad Rastegari, Hannaneh Hajishirzi | 2020 · ICLR 2020 | Reported reductions in perplexity 6–20% across selected baselines. Transformer-XL on WikiText-103 roughly halves parameters with small performance difference. | Park a full grouping stack until a significant embedding bottleneck is measured. | [原文索引](https://arxiv.org/pdf/1911.12385) / 代码未核查 |
| Embedding/Output | [Scaling Laws with Vocabulary: Larger Models Deserve Larger Vocabularies](https://arxiv.org/abs/2407.13623) · Chaofan Tao, Qian Liu, Longxu Dou, Niklas Muennighoff, Zhongwei Wan, Ping Luo, Min Lin, Ngai Wong | 2024 · NeurIPS 2024 | Abstract and Table 5 context compare a cited setting where 32K→43K vocabulary moves ARC-Challenge 29.1→32.0 at 2.3e21 FLOPs. | Negative fit under 183-token lock. Motivation only for measuring actual module share. | [原文索引](https://proceedings.neurips.cc/paper_files/paper/2024/file/cf5a019ae9c11b4be88213ce3f85d85c-Paper-Conference.pdf) / [作者材料](https://raw.githubusercontent.com/sail-sg/scaling-with-vocab/6701cc202af8b075a46eef8e9d263b3f2ebe012c/README.md) / `6701cc202af8` |
| Attention | [Depth-Attention: Cross-Layer Value Mixing for Language Models](https://arxiv.org/abs/2606.05014) · Zeng, Boyi, Hao, Yiqin, Wang, Zitong, Song, Shixiang | 2026 · Preprint | 作者 Qwen3 型实验对 vanilla 最多 +2.3 准确率点；报告算术 FLOPs 增量低于 0.01% | P86 actual run. Head mixing differs from mixing values along layer depth. | [原文索引](https://arxiv.org/abs/2606.05014) / [作者材料](https://github.com/LUMIA-Group/Depth-Attention) / `9d7496963c78` |
| Normalization/Residual | [M3Former: Fine-Grained Cross-Layer Mixing for Transformers](https://arxiv.org/abs/2611.02436) · Han, Jiasong, Chai, Yunkai, Zhu, Tong, Zhang, Hengyu | 2026 · Preprint | 作者匹配 1.19–1.34 倍宽 Transformer，低配置额外参数 1.4% 和 FLOPs 1.8% | P86 actual run. Learned cross-layer mixing does not repeat a shared block as P90 does. | [原文索引](https://arxiv.org/abs/2611.02436) / [作者材料](https://github.com/Kingchet10/m3former) / `7f4a76499266` |
| Normalization/Residual | [DeepCrossAttention: Supercharging Transformer Residual Connections](https://arxiv.org/abs/2502.06785) · Heddes, Mike, Javanmard, Adel, Axiotis, Kyriakos, Fu, Gang | 2025 · ICML 2025 | 作者同质量最高 3× 时间效率，示例 +0.2% 参数；预训练迁移继续训练改善 0.19 PPL | P86 actual run. Reuse depth connections as history, no default re-run. | [原文索引](https://arxiv.org/abs/2502.06785) / 代码未核查 |
| Normalization/Residual | [mHC: Manifold-Constrained Hyper-Connections](https://arxiv.org/abs/2512.24880) · Xie, Zhenda, Wei, Yixuan, Cao, Huanqi, Zhao, Chenggang | 2026 · ICML 2026，PMLR 306 | 作者在多尺寸扩展验证稳定性；27B 的系统效率另列 | P86 trained and selected F0. P90 single-stream branch normalization does not add doubly stochastic multi-stream mixing. | [原文索引](https://arxiv.org/abs/2512.24880) / [作者材料](https://github.com/deepseek-ai/TileKernels/tree/main/tile_kernels/mhc) / `370fc7fcc09a` |
| Other architecture | [Hierarchical Residuals: A Minimalist Decoupling of Residual Width from Compute Width](https://arxiv.org/abs/2610.41711) · Wang, Ziteng, Lu, Jianqiao, Ma, Xinyu, Zhang, Jintao | 2026 · Preprint | 作者 1.30× 拟合 FLOPs 效率；OLMoE 训练 loss −0.0208 | P86 actual run, selected F0. No repeated search over residual width. | [原文索引](https://arxiv.org/abs/2610.41711) / 代码未核查 |
| Other architecture | [Virtual Width Networks](https://arxiv.org/abs/2511.11238) · Seed, Li, Baisheng, Wu, Banggu, Ma, Bole | 2025 · Preprint | 作者消融分析扩展残差宽度和多 Token 监督；精确增量按原论文配置解读 | P86 actual run. Virtual residual width differs from a small vocabulary factor. | [原文索引](https://arxiv.org/abs/2511.11238) / 代码未核查 |
| Other architecture | [Attention Residuals](https://arxiv.org/abs/2603.15031) · Kimi Team, Chen, Guangyu, Zhang, Yu, Su, Jianlin | 2026 · Preprint · Kimi Technical Report | 跨规模训练 loss 降低；作者记录深度缓存的激活及通信开销 | P86 actual run, selected F0. No trainable depth-wide history in P90. | [原文索引](https://arxiv.org/abs/2603.15031) / [作者材料](https://github.com/MoonshotAI/Attention-Residuals) / `85e22310fe5e` |
| Attention | [SATFormer: Learning When to Use Early Value Residuals in Transformers](https://arxiv.org/abs/2605.03953) · Gunasekaran, Skye, Wright, Téa, Zhu, Rui-Jie, Eshraghian, Jason | 2026 · Preprint | 作者相对静态 value residual 检索约 +1.5 平均点；接近基准吞吐 | P86 then P87 actual runs. P87 STOP. No re-run. | [原文索引](https://arxiv.org/abs/2605.03953) / [作者材料](https://github.com/SkyeGunasekaran/SATFormer) / `b001648a5c21` |
| Attention | [Differential Transformer](https://arxiv.org/abs/2410.05258) · Ye, Tianzhu, Dong, Li, Xia, Yuqing, Sun, Yutao | 2025 · ICLR 2025 | 作者报道检索、长上下文和常识准确率提升，计算路径见 §2 和表格 | P86 actual run. P90 does not repeat subtractive paired attention. | [原文索引](https://arxiv.org/abs/2410.05258) / [作者材料](https://github.com/microsoft/unilm/tree/master/Diff-Transformer) / `31c5b904ca1b` |
| Normalization/Residual | [Transformers without Normalization](https://arxiv.org/abs/2503.10622) · Zhu, Jiachen, Chen, Xinlei, He, Kaiming, LeCun, Yann | 2025 · CVPR 2025 | 作者与 normalized models 比较达到近似或更优的多个任务指标 | P86 trained and selected F0. P90 branch LayerNorm does not replace all norms with tanh. | [原文索引](https://arxiv.org/abs/2503.10622) / [作者材料](https://github.com/jiachenzhu/DyT) / `aab5dde0bc1b` |
| Embedding/Output | [Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models](https://arxiv.org/abs/2601.07372) · Cheng, Xin, Tian, Rui, Zeng, Wangding, Dai, Damai | 2026 · Preprint | 作者报告常识检索与知识任务改善，含稀疏参数的系统吞吐开销 | P86 actual lookup-memory arm. P90 vocabulary factorization has no n-gram retrieval. | [原文索引](https://arxiv.org/abs/2601.07372) / [作者材料](https://github.com/deepseek-ai/Engram) / `fb7f84a21f91` |
| Normalization/Residual | [Hyper-Connections](https://arxiv.org/abs/2409.19606) · Zhu, Defa, Huang, Hongzhi, Huang, Zihao, Zeng, Yutao | 2025 · ICLR 2025 | 论文报告减少深度退化；额外参数与 residual stream 比例区分 | P86 actual run. Per-branch LayerScale uses fixed stream count. | [原文索引](https://arxiv.org/abs/2409.19606) / 代码未核查 |
| Attention | [Mega: Moving Average Equipped Gated Attention](https://arxiv.org/abs/2209.10655) · Ma, Xuezhe, Zhou, Chunting, Kong, Xiang, He, Junxian | 2023 · ICLR 2023 | 作者在长序列语言建模和其他任务对标准 attention 比较 | P86/P87 implemented its EMA subset. P90 attention variants have no recurrence over token order. | [原文索引](https://arxiv.org/abs/2209.10655) / [作者材料](https://github.com/facebookresearch/mega) |
| Normalization/Residual | [DenseFormer: Enhancing Information Flow in Transformers via Depth Weighted Averaging](https://arxiv.org/abs/2402.02622) · Pagliardini, Matteo, Mohtashami, Amirkeivan, Fleuret, Francois, Jaggi, Martin | 2024 · NeurIPS 2024 | 原作报告固定参数规模更低 perplexity，增加至多少量 DWA 系数 | P85 trained and selected F0. No re-training. | [原文索引](https://arxiv.org/abs/2402.02622) / [作者材料](https://github.com/epfml/DenseFormer) |
| Attention | [Gated Attention for Large Language Models: Non-linearity, Sparsity, and Attention-Sink-Free](https://arxiv.org/abs/2505.06708) · Qiu, Zihan, Wang, Zekun, Zheng, Bo, Huang, Zeyu | 2025 · NeurIPS 2025 | 作者报告 1.7B 28L/400B tokens PPL 7.499→7.404 | P85 actual run and STOP. Per-head output gating differs from QK normalization and head mixing. | [原文索引](https://arxiv.org/abs/2505.06708) / [作者材料](https://github.com/qiuzh20/gated_attention) |
| Dynamic Depth | [LayerSkip: Enabling Early Exit Inference and Self-Speculative Decoding](https://arxiv.org/abs/2404.16710) · Elhoushi, Mostafa, Shrivastava, Akshat, Liskovich, Diana, Hosmer, Basil | 2024 · ACL 2024 | 作者报告早退／验证加速，额外 head 无需单设 | Separate self-speculation concept. Compare with P33 and P58 before extending. | [原文索引](https://arxiv.org/abs/2404.16710) / [作者材料](https://github.com/facebookresearch/LayerSkip) |

## 逐篇数学、成本与迁移边界

### QKNorm · Query-Key Normalization for Transformers

机制：L2-normalize each q and k, then learn a softmax logit scale instead of using the fixed square-root scale.

成本：No repeated model call. Row normalization and learned scales add small costs per head.

迁移与限制：Low-resource translation runs are trained for that task. A global initial scale cannot exactly reconstruct heterogeneous input q/k norms.

去重：See P90 candidate deduplication. No earlier identical P90 implementation identified.

原文证据：[archived full text](../sources/QKNorm.txt)，SHA256 `ffc3b132bfd538e114a4b621869565088ab2ee2659b153fbb265eae05aa9a319`。
实现证据等级：versioned module body。 [QKNorm/layers.py](https://raw.githubusercontent.com/CyndxAI/QKNorm/c628cb5d21f1475ba95db779a175748ff9efe940/QKNorm/layers.py)，核查行 [8, 9, 10, 11, 12, 13, 16, 38]。 [c628cb5d21f1475ba95db779a175748ff9efe940](https://github.com/CyndxAI/QKNorm/commit/c628cb5d21f1475ba95db779a175748ff9efe940)。

### TalkingHeads · Talking-Heads Attention

机制：Linearly mix dot products over the head axis before softmax, then mix attention weights over heads before multiplying V.

成本：Table 1 at length 512, 1.611→1.629 billion multiplies per layer and 0.15→0.18 s/step for that pair.

迁移与限制：Initialize both mix matrices as identities for the transplant. A custom path can lose fused attention kernel efficiency.

去重：P85 GatedAttention does output gating and P86 DCA mixes across layers. Neither mixes head weights on both sides of softmax.

原文证据：[archived full text](../sources/TalkingHeads.txt)，SHA256 `3b268c82e42e22e701796afa50576ccb336d5ee00f37b7ff7d1a06d0e082611c`。
实现证据等级：versioned module/config。 [e6798a2610a2c2f4c4cd236d8214422cb1ecc00a](https://github.com/tensorflow/mesh/commit/e6798a2610a2c2f4c4cd236d8214422cb1ecc00a)。

### Sigmoid · Theory, Analysis, and Best Practices for Sigmoid Self-Attention

机制：Replace row softmax with elementwise sigmoid, with length-dependent negative bias to control the unnormalized sum.

成本：Kernel speed with their specialized implementation is not the model speed or quality gain.

迁移与限制：A new interpolation preserves initial logits. Per-prefix length bias is required for causal streaming equivalence.

去重：See P90 candidate deduplication. No earlier identical P90 implementation identified.

原文证据：[archived full text](../sources/Sigmoid.txt)，SHA256 `e633f95aeeb44390f9ca93ff9044cc58ca1a932cc3282d6c14a0b8b2c67acda7`。
实现证据等级：repository documentation only。 [76a8d3ad9ac8c074de92cbe3791768924e7ebd86](https://github.com/apple/ml-sigmoid-attention/commit/76a8d3ad9ac8c074de92cbe3791768924e7ebd86)。

### GQA · GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints

机制：Keep query heads distinct but assign each to a shared K/V group. Uptrain from mean-pooled key and value weights.

成本：Fewer KV groups reduce cache width. Attention queries still use all heads.

迁移与限制：Explicit uptraining study exists. Averaging inherited heads is generally not equivalent.

去重：See P90 candidate deduplication. No earlier identical P90 implementation identified.

原文证据：[archived full text](../sources/GQA.txt)，SHA256 `31d69f2840d4d878d3835bf88032e4f802575065c1a40df46d80633ce24b3ef8`。
实现证据等级：versioned module body。 [flaxformer/components/attention/dense_attention.py](https://raw.githubusercontent.com/google/flaxformer/399ea3a85e9807ada653fd0de1a9de627eb0acde/flaxformer/components/attention/dense_attention.py)，核查行 [44, 83, 88, 96, 100, 102, 107, 116]。 [399ea3a85e9807ada653fd0de1a9de627eb0acde](https://github.com/google/flaxformer/commit/399ea3a85e9807ada653fd0de1a9de627eb0acde)。

### FlashAttention · FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness

机制：Tiled exact softmax uses block-wise max and normalizer accumulation to avoid materializing the whole attention matrix in HBM.

成本：Removes many memory transfers, without reducing the mathematical pairwise attention complexity.

迁移与限制：Exact attention kernel changes rounding and backend dispatch. No modeling contribution from wrapping already-dispatched fused SDPA.

去重：See P90 candidate deduplication. No earlier identical P90 implementation identified.

原文证据：[archived full text](../sources/FlashAttention.txt)，SHA256 `0365b1679f889938293997a2347d27374d0b031dd2f51044e8eae6c06e75cb91`。
实现证据等级：repository documentation only。 [4b6dee0c070a169a770f2ee3ebc18f2f2a9ed558](https://github.com/Dao-AILab/flash-attention/commit/4b6dee0c070a169a770f2ee3ebc18f2f2a9ed558)。

### Qwen3 · Qwen3 Technical Report

机制：Dense and MoE families use grouped attention alongside Q/K normalization and modern gated FFNs in a larger training recipe.

成本：Family spans 0.6B to 235B total parameters, with 22B active on the largest MoE.

迁移与限制：Released models are examples of end-to-end designs at vastly larger scale. No MatterGPT transplant result.

去重：See P90 candidate deduplication. No earlier identical P90 implementation identified.

原文证据：[archived full text](../sources/Qwen3.txt)，SHA256 `aef88421880fe6b489f1e3ee93c7efc11d64428d1bccf5319086e8815e6f4a4f`。
实现证据等级：repository documentation only。 [7a2f61ffc7a20d47efcd2bf97f6f2bf52729042e](https://github.com/QwenLM/Qwen3/commit/7a2f61ffc7a20d47efcd2bf97f6f2bf52729042e)。

### GLU · GLU Variants Improve Transformer

机制：FFN(x) = W_o[activation(W_g x) ⊙ W_u x], with hidden width reduced to account for three rather than two maps.

成本：Parameter- and compute-matched T5 segment filling after 524,288 updates.

迁移与限制：Training study, not a GELU-checkpoint replacement. P90 blends a new branch and keeps the old one.

去重：P86 xIELU, SquaredReLU and DyT change pointwise operations. Multiplicative independent projections are distinct.

原文证据：[archived full text](../sources/GLU.txt)，SHA256 `a47751d1322ad73b9e352bf468623ed43b57b9980e9936ead876d59d7df0d4fe`。
实现证据等级：versioned module/config。 [42909aa15d1fbd16c69333aa474a00ae8ed9fde4](https://github.com/google-research/text-to-text-transfer-transformer/commit/42909aa15d1fbd16c69333aa474a00ae8ed9fde4)。

### Switch · Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity

机制：Top-1 token router with batch-level expert balancing and finite expert capacity. Each accepted token activates one FFN.

成本：Thousands of large sparse expert parameters need not be active on each token. Cross-device routing and capacity can dominate.

迁移与限制：Authors train sparse variants and transfer downstream. Original overflow behavior requires assumptions about batch/token competition.

去重：See P90 candidate deduplication. No earlier identical P90 implementation identified.

原文证据：[archived full text](../sources/Switch.txt)，SHA256 `c9a6bde26a2287b4834487cd630220f311ff85e660ef40d4d62aee0f4aa8a0bf`。
实现证据等级：versioned module body。 [flaxformer/architectures/moe/routing.py](https://raw.githubusercontent.com/google/flaxformer/399ea3a85e9807ada653fd0de1a9de627eb0acde/flaxformer/architectures/moe/routing.py)，核查行 [67, 70, 235, 236, 248, 256, 286, 328]。 [399ea3a85e9807ada653fd0de1a9de627eb0acde](https://github.com/google/flaxformer/commit/399ea3a85e9807ada653fd0de1a9de627eb0acde)。

### DeepSeekMoE · DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models

机制：Split each expert into fine-grained experts and reserve shared experts alongside weighted top-k routed experts.

成本：Equal-cost comparisons train several source models. Shared + routed experts add parameters with bounded per-token activated count.

迁移与限制：Original scale and expert counts cannot be transferred as evidence. Setup is migrated from a dense checkpoint here.

去重：See P90 candidate deduplication. No earlier identical P90 implementation identified.

原文证据：[archived full text](../sources/DeepSeekMoE.txt)，SHA256 `c557c189ed995695377a6b4281e8e7d1c05473a39bf344a50083a8f3a87b3aa5`。
实现证据等级：repository documentation only。 [66edeee5a4f75cbd76e0316229ad101805a90e01](https://github.com/deepseek-ai/DeepSeek-MoE/commit/66edeee5a4f75cbd76e0316229ad101805a90e01)。

### ExpertChoice · Mixture-of-Experts with Expert Choice Routing

机制：For each expert compute top-k positions across a routing group of tokens, allowing variable per-token experts while holding slots fixed.

成本：Static expert work, variable per-token work and dispatch.

迁移与限制：Competition among positions in the same sequence can read the future. Required causal redesign changes the method.

去重：See P90 candidate deduplication. No earlier identical P90 implementation identified.

原文证据：[archived full text](../sources/ExpertChoice.txt)，SHA256 `ffdd9f46b40ea8499ed9e48a5a1fae6f2c47c950e04c1ff9ad18d97412815b0f`。
实现证据等级：versioned module/config。 [399ea3a85e9807ada653fd0de1a9de627eb0acde](https://github.com/google/flaxformer/commit/399ea3a85e9807ada653fd0de1a9de627eb0acde)。

### SoftMoE · From Sparse to Soft Mixtures of Experts

机制：Softmax across tokens dispatches weighted mixtures to expert slots. Softmax across slots combines each expert-slot output for token i.

成本：Slots bound processed input count, with dense token-slot mixing.

迁移与限制：Bidirectional input windows mix future text tokens into current decoder tokens. No direct causal checkpoint equivalent.

去重：See P90 candidate deduplication. No earlier identical P90 implementation identified.

原文证据：[archived full text](../sources/SoftMoE.txt)，SHA256 `916fb6c4e413926d366ee6332252033cbc43e7fb9c9f93afb1e9e8c300e52133`。
实现证据等级：repository documentation only。 [64801f1b3b367b3611cc27a3d45cc22870a36fb3](https://github.com/google-research/vision_transformer/commit/64801f1b3b367b3611cc27a3d45cc22870a36fb3)。

### GShard · GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding

机制：Top-2 FFN gating with capacity limits and partitioned parallel execution.

成本：At scale sparse active compute and all-to-all routing differ from total parameter counts.

迁移与限制：Source is a pretraining system, not a plug-in for a dense 51M decoder.

去重：See P90 candidate deduplication. No earlier identical P90 implementation identified.

原文证据：[archived full text](../sources/GShard.txt)，SHA256 `b17a8c5abb63d1b5675afed659151a1c70d98bc519f7b8c10cce53942430be07`。
实现证据等级：versioned module/config。 [edd1f5dce1c0c19adf5ccf6b07c434041e019085](https://github.com/tensorflow/lingvo/commit/edd1f5dce1c0c19adf5ccf6b07c434041e019085)。

### STMoE · ST-MoE: Designing Stable and Transferable Sparse Expert Models

机制：Add router z-loss E[(log∑exp r)^2] to discourage extreme logits and inspect transfer after sparse pretraining.

成本：269B total, approximately 32B active parameters for the named model.

迁移与限制：Sparsity can change fine-tuning sensitivity, especially on small supervised datasets.

去重：See P90 candidate deduplication. No earlier identical P90 implementation identified.

原文证据：[archived full text](../sources/STMoE.txt)，SHA256 `5bb471a8244d09854b37aac4363e194d73e2f35bef1f1b90f30540c621473d58`。
实现证据等级：versioned module/config。 [399ea3a85e9807ada653fd0de1a9de627eb0acde](https://github.com/google/flaxformer/commit/399ea3a85e9807ada653fd0de1a9de627eb0acde)。

### Mixtral · Mixtral of Experts

机制：Each token passes through two of eight FFN experts, with normalized learned routing weights.

成本：46.7B total, 12.9B active parameters per token for Mixtral 8x7B.

迁移与限制：Released model not matched control for this decoder. Costs vary by batch, work distribution and kernel.

去重：See P90 candidate deduplication. No earlier identical P90 implementation identified.

原文证据：[archived full text](../sources/Mixtral.txt)，SHA256 `a45819e606106b4d97cdb414a72b8ad0a4e3d52af57dd572d84db6a2e3a18d6f`。
实现证据等级：repository documentation only。 [9eaeb91c17450e09021b6065a1d5cc69876507c8](https://github.com/mistralai/mistral-inference/commit/9eaeb91c17450e09021b6065a1d5cc69876507c8)。

### NormFormer · NormFormer: Improved Transformer Pretraining with Extra Normalization

机制：Learn attention-head scales and add normalization after attention and after the initial FFN projection.

成本：Authors report ~0.4% parameter overhead at their scale. Norms may still increase kernel costs.

迁移与限制：Pretraining result, largely motivated by gradients across deep layers. Neutralized late-module migration changes the scope.

去重：See P90 candidate deduplication. No earlier identical P90 implementation identified.

原文证据：[archived full text](../sources/NormFormer.txt)，SHA256 `6afb6b9044fb6af01d7187bf36404334a8b7f55f9a4c102cc6e7e31e9d0ae19f`。
实现证据等级：versioned module body。 [fairseq/modules/transformer_layer.py](https://raw.githubusercontent.com/facebookresearch/fairseq/3d262bb25690e4eb2e7d3c1309b1e9c406ca4b99/fairseq/modules/transformer_layer.py)，核查行 [279, 284, 287, 312]。 [3d262bb25690e4eb2e7d3c1309b1e9c406ca4b99](https://github.com/facebookresearch/fairseq/commit/3d262bb25690e4eb2e7d3c1309b1e9c406ca4b99)。

### DeepNorm · DeepNet: Scaling Transformers to 1,000 Layers

机制：Post-residual normalization LN(αx+F(x)) and depth-dependent gain β on selected initialized weights.

成本：Stable gradients for extreme depth are the target. Depth/parameter changes co-occur in headline translation numbers.

迁移与限制：Rewriting inherited residual gains and weight norms breaks a fixed checkpoint.

去重：See P90 candidate deduplication. No earlier identical P90 implementation identified.

原文证据：[archived full text](../sources/DeepNorm.txt)，SHA256 `bfd5696bf2b02a648d37eb48569f09275611f80de9d1003741a61a5f64dc3b71`。
实现证据等级：versioned module/config。 [4d1e0e82e5adf86dd424f1463192635b73fc8efc](https://github.com/microsoft/torchscale/commit/4d1e0e82e5adf86dd424f1463192635b73fc8efc)。

### ReZero · ReZero is All You Need: Fast Convergence at Large Depth

机制：Residual form x+αF(x) with trainable scalar gate α initially zero, preserving identity descent path at initialization.

成本：One additional scalar per residual block. Larger/deeper settings also examined.

迁移与限制：Zeroing inherited branch gates erases learned computations. A neutral new adapter shares the functional idea without reproducing wholesale initialization.

去重：P85/P86 use zero-blended added branches. This adaptation family does not warrant an independent ReZero headline.

原文证据：[archived full text](../sources/ReZero.txt)，SHA256 `d841df4cc4fccc5ad0c3e4d60a44a1ae2da13a7ab24c98d3bceb35fa1f936b4d`。
实现证据等级：repository documentation only。 [e2c94a825c5564217e8cf4d75a28d59cab1d7029](https://github.com/majumderb/rezero/commit/e2c94a825c5564217e8cf4d75a28d59cab1d7029)。

### LayerScale · Going Deeper with Image Transformers

机制：Multiply each residual-branch output by learnable per-channel λ initialized near zero in deep models.

成本：Extra coefficients O(d) per block. Whole CaiT cost reported separately in the paper.

迁移与限制：Optical domain and additional architecture changes weaken transfer evidence. Use λ=1 on inherited branch to preserve its function.

去重：See P90 candidate deduplication. No earlier identical P90 implementation identified.

原文证据：[archived full text](../sources/LayerScale.txt)，SHA256 `1cf7559e4c4fcaba54beda8342381bc71ee28bac640fc807863944172bb01b64`。
实现证据等级：versioned module body。 [cait_models.py](https://raw.githubusercontent.com/facebookresearch/deit/7e160fe43f0252d17191b71cbb5826254114ea5b/cait_models.py)，核查行 [70, 71, 79, 81, 143, 144, 147, 148]。 [7e160fe43f0252d17191b71cbb5826254114ea5b](https://github.com/facebookresearch/deit/commit/7e160fe43f0252d17191b71cbb5826254114ea5b)。

### CogView · CogView: Mastering Text-to-Image Generation via Transformers

机制：Add branch-end LayerNorm to a Pre-LN block. Separate PB-relax subtracts attention maxima using a scaled arithmetic path.

成本：Full 4B Chinese image-token model trained on 30M text/image pairs.

迁移与限制：Strictly separate the stability ablation from image generation and candidate reranking.

去重：See P90 candidate deduplication. No earlier identical P90 implementation identified.

原文证据：[published full text via browser, reviewer notes](../sources/CogView.txt)，SHA256 `2c63620cb579a9645361e627eff5ff5e924926650b30d36b8d8d360911a6c91c`。
实现证据等级：versioned module body。 [mpu/sparse_transformer.py](https://raw.githubusercontent.com/THUDM/CogView/189a12bbe87227d3d127fa74abe968dd795cad39/mpu/sparse_transformer.py)，核查行 [302, 304, 326, 337]。 [189a12bbe87227d3d127fa74abe968dd795cad39](https://github.com/THUDM/CogView/commit/189a12bbe87227d3d127fa74abe968dd795cad39)。

### OLMo2 · 2 OLMo 2 Furious

机制：Moves norms onto branch outputs and applies QK normalization alongside optimizer/recipe changes.

成本：Report covers 7B/13B model training and larger released family members.

迁移与限制：Both pure topology and data recipes differ. Checkpoint available but incompatible with original MatterGPT.

去重：See P90 candidate deduplication. No earlier identical P90 implementation identified.

原文证据：[archived full text](../sources/OLMo2.txt)，SHA256 `1ddb9ec6cb4c71b18ce0dad8d47c306b57744b1c29bd0cdf04f170967ac142fc`。
实现证据等级：repository documentation only。 [29ab5b92b94322dbd6e28e7d39af5068b89a23dc](https://github.com/allenai/OLMo-core/commit/29ab5b92b94322dbd6e28e7d39af5068b89a23dc)。

### CoPE · Contextual Position Encoding: Learning to Count What's Important

机制：For query i, accumulate learned sigmoid gates to obtain an effective continuous position for each past key. Interpolate neighboring position embeddings and add query-dependent scores.

成本：Requires query-specific positions over the pair matrix. Contextual information is more costly than adding a fixed distance slope.

迁移与限制：Original learned gate need not map to graph events. Recent genuine endpoint/reference state is only a test stratum.

去重：P18 graph relation bias and P67 serialization directly expose structural relationships. CoPE here learns content gates from the prefix.

原文证据：[archived full text](../sources/CoPE.txt)，SHA256 `0fd72c1180d767849b64ee064bdf9f717047e1cd07e4ea759e67de8a65937e46`。
实现证据等级：author's implementation in Appendix B。

### FIRE · Functional Interpolation for Relative Positions Improves Long Context Transformers

机制：Use a learned function of a log-transformed relative distance normalized by a thresholded query coordinate.

成本：Extra per-pair bias network. Long-context results apply to the authors' training/context setup.

迁移与限制：Scalar bias can start from zero while preserving inherited absolute embeddings. New model retains both paths.

去重：See P90 candidate deduplication. No earlier identical P90 implementation identified.

原文证据：[archived full text](../sources/FIRE.txt)，SHA256 `c16781847ecee39660444ea10d035d1a05b8d58eac41c0689a52ac7f7405f8b7`。
实现证据等级：repository documentation only。 [215d34f3e54ac2151a866002fdbe6243a6a04631](https://github.com/google-research/google-research/commit/215d34f3e54ac2151a866002fdbe6243a6a04631)。

### ALiBi · Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation

机制：Subtract head-specific fixed slope times causal token distance from attention logits.

成本：Bias has no new trainable table. Reported memory saving includes shorter author training sequence.

迁移与限制：Initial multiplier can be zero to preserve inherited position path. Matching may be poor for rare distant node references.

去重：See P90 candidate deduplication. No earlier identical P90 implementation identified.

原文证据：[archived full text](../sources/ALiBi.txt)，SHA256 `e1dcaab6e45a373b2fcda30a22c78e434eab55283f4169bcd1587cfec7f51a39`。
实现证据等级：repository documentation only。 [4b92f28a005ead2567abe2359f633e73e08f3833](https://github.com/ofirpress/attention_with_linear_biases/commit/4b92f28a005ead2567abe2359f633e73e08f3833)。

### RoPE · RoFormer: Enhanced Transformer with Rotary Position Embedding

机制：Rotate even/odd q/k coordinate pairs by position-dependent angles. Their dot product becomes a function of relative phase.

成本：Rotations use O(d) work per token/head and usually allow fused attention.

迁移与限制：Rotating inherited q/k with full frequency is not initially equivalent. Start with a zero relative rotation blend and retain absolute positions.

去重：See P90 candidate deduplication. No earlier identical P90 implementation identified.

原文证据：[archived full text](../sources/RoPE.txt)，SHA256 `0cefc3fdfeedd2465cd80a1573244259bf9b4dcafbfad3a48ee6a75ca0d4bd82`。
实现证据等级：repository documentation only。 [dfc678ad506fc527ba17ead8db23cbe4d947a9b4](https://github.com/ZhuiyiTechnology/roformer/commit/dfc678ad506fc527ba17ead8db23cbe4d947a9b4)。

### T5 · Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer

机制：Add learned attention biases indexed by clipped/log-bucketed relative position; whole paper trains an encoder-decoder text-to-text model.

成本：Bucket table cost is small. Full T5 family is much larger than P90.

迁移与限制：A zero table is initially neutral, but full T5 model and data are unsuitable for direct reproduction here.

去重：See P90 candidate deduplication. No earlier identical P90 implementation identified.

原文证据：[archived full text](../sources/T5.txt)，SHA256 `95d6705eb50539eced906aba9e1c719fa804b4981caed4ac2f56dde48e3100ee`。
实现证据等级：repository documentation only。 [42909aa15d1fbd16c69333aa474a00ae8ed9fde4](https://github.com/google-research/text-to-text-transfer-transformer/commit/42909aa15d1fbd16c69333aa474a00ae8ed9fde4)。

### NoPE · The Impact of Positional Encoding on Length Generalization in Transformers

机制：Causal attention can learn position structure from excluded future positions without explicit position embeddings.

成本：No explicit position table. Synthetic training grids large enough for comparisons.

迁移与限制：Removing a learned absolute table can shift the inherited distribution. The paper does not show equivalence under deletion from a pretrained model.

去重：See P90 candidate deduplication. No earlier identical P90 implementation identified.

原文证据：[archived full text](../sources/NoPE.txt)，SHA256 `e5145259522fbae1668567663fca6d004bba7fee84031ec29a3ea2c7f0e9986a`。
实现证据等级：repository documentation only。 [ffae2f105fca54d0c1b727279576cae94473aa52](https://github.com/McGill-NLP/length-generalization/commit/ffae2f105fca54d0c1b727279576cae94473aa52)。

### YaRN · YaRN: Efficient Context Window Extension of Large Language Models

机制：Dimension-specific blend of RoPE interpolation and extrapolation plus attention temperature correction.

成本：The paper reports up to 10× fewer training tokens and 2.5× fewer steps than cited extension approaches under its own context setting.

迁移与限制：Requires a RoPE checkpoint and long-context data. Cannot fairly claim equivalent gain with the native learned position table.

去重：See P90 candidate deduplication. No earlier identical P90 implementation identified.

原文证据：[archived full text](../sources/YaRN.txt)，SHA256 `17d86cd8ad92c1761bb38c9812a9cb994d0e3089ed72712a024e93e2dfea56ad`。
实现证据等级：repository documentation only。 [995db5b575e75230b3384d658f8b944c9662f775](https://github.com/jquesnelle/yarn/commit/995db5b575e75230b3384d658f8b944c9662f775)。

### MoD · Mixture-of-Depths: Dynamically Allocating Compute in Transformer-Based Language Models

机制：Sequence-wide top-k router spends block attention/FFN only on selected tokens, with a static capacity. Separate routing mechanism is needed for causal sampling.

成本：FLOPs are bounded by k in the source. Default P90 attention remains dense and only selected FFN work is reduced.

迁移与限制：Original training top-k membership can depend on later tokens. Causal threshold transplant changes the mechanism and has no source speed guarantee.

去重：P58 request allocation does not train a per-token causal block skip. Preserve P58 decision.

原文证据：[archived full text](../sources/MoD.txt)，SHA256 `3dbd133ee3db4309c83d2f2cbabdee89c5d4b37abe1561a372fc073d75843fb3`。
实现证据等级：not verified。

### BlockRecurrent · Block-Recurrent Transformers

机制：Use a persistent memory and bidirectional attention between memory and representations inside chunk processing while preserving autoregressive outputs.

成本：Chunked state is distinct from per-token extra layers. Authors report same compute as the short sliding-window control.

迁移与限制：Depends on long contexts and recurrent memory initialization. Changing the state interface is a large checkpoint transplant.

去重：See P90 candidate deduplication. No earlier identical P90 implementation identified.

原文证据：[archived full text](../sources/BlockRecurrent.txt)，SHA256 `397cb9770cc2d8cabb8eddc5a86f7bed225e23b7d70e4f54ceab590e1059c35b`。
实现证据等级：repository documentation only。 [cc1aef50bdcda007e7ea15be9b9a89b95996d17a](https://github.com/google-research/meliad/commit/cc1aef50bdcda007e7ea15be9b9a89b95996d17a)。

### DeeBERT · DeeBERT: Dynamic Early Exiting for Accelerating BERT Inference

机制：Add intermediate classification heads and halt when output entropy is below a threshold.

成本：Existing dense model then incurs auxiliary training and classifier evaluations.

迁移与限制：Classification exit does not need to maintain deeper KV state for future generation.

去重：See P90 candidate deduplication. No earlier identical P90 implementation identified.

原文证据：[archived full text](../sources/DeeBERT.txt)，SHA256 `3ea7688ffda9f631ce6ac8859a3fc9b44e78154030aaa562c2be1f9a97763ebe`。
实现证据等级：repository documentation only。 [563eac1c23dc274eceaf4309cae110012f6b7bb1](https://github.com/castorini/DeeBERT/commit/563eac1c23dc274eceaf4309cae110012f6b7bb1)。

### CALM · Confident Adaptive Language Modeling

机制：Use thresholded confidence for decoder-layer exits and calibrate against the full model on a separate set. Propagate surrogate hidden states for KV.

成本：Speed claim depends on measured versus estimated implementation. Additional calibration and confidence evaluation enter end-to-end cost.

迁移与限制：Pretrained T5 examples do not imply consistent preservation of C2 legal mass or exact MatterGPT probabilities.

去重：P33 exact speculative decoding and P58 request-level allocation are different cost axes. Any implementation must compare to these.

原文证据：[archived full text](../sources/CALM.txt)，SHA256 `be7b3e9ca2da6aaa7277dbdd72c7396ae922aafacf8d7e003bef0252838654c2`。
实现证据等级：versioned module/config。 [2045b332cf19887885a74ef1bd6b2adb2a7ca634](https://github.com/google-research/t5x/commit/2045b332cf19887885a74ef1bd6b2adb2a7ca634)。

### DynaBERT · DynaBERT: Dynamic BERT with Adaptive Width and Depth

机制：Train nested subnetworks with width/depth multipliers via rewiring and teacher-distilled hidden/output objectives.

成本：Both efficiency and quality are task specific. Training all subnetworks costs extra.

迁移与限制：Published adaptation from BERT assumes classification, distillation and token/head ordering different from MatterGPT.

去重：See P90 candidate deduplication. No earlier identical P90 implementation identified.

原文证据：[archived full text](../sources/DynaBERT.txt)，SHA256 `b9c82f80f6811c09b6f7b1080f93bcc7dda66062c636b100d61a8b0ded2bdf2f`。
实现证据等级：versioned module/config。 [0598f02d7fc4eaa7b4cbc1e9d7ab18bc875c24f9](https://github.com/huawei-noah/Pretrained-Language-Model/commit/0598f02d7fc4eaa7b4cbc1e9d7ab18bc875c24f9)。

### FastBERT · FastBERT: A Self-distilling BERT with Adaptive Inference Time

机制：Add student classifiers trained to match a full model. During inference use classifier uncertainty to exit early.

成本：Distillation overhead is amortized only when repeated inference saves enough work.

迁移与限制：Not suited to causal autoregressive caching without design changes.

去重：See P90 candidate deduplication. No earlier identical P90 implementation identified.

原文证据：[archived full text](../sources/FastBERT.txt)，SHA256 `665ac42677a4f869656473f69cb9494692f8be542b7a56ba7cd01c41241b8d32`。
实现证据等级：repository documentation only。 [859632f67eb97b1624b26c8f8766972153e6382b](https://github.com/autoliuweijie/FastBERT/commit/859632f67eb97b1624b26c8f8766972153e6382b)。

### Universal · Universal Transformers

机制：Repeat shared attention/transition with depth signal, optionally using a per-position ponder/halting gate.

成本：Shared weights save parameter copies, but iterations add compute and runtime state.

迁移与限制：Uses an encoder-decoder. P90 only recurs in the last block, with neutral initial gain and independent KV for the repeated pass.

去重：See P90 candidate deduplication. No earlier identical P90 implementation identified.

原文证据：[published full text via browser, reviewer notes](../sources/Universal.txt)，SHA256 `072a201742445372e7a9dfc0afe5c8bc9b5dfb254ca98a37b75d731d617c9c88`。
实现证据等级：versioned module body。 [tensor2tensor/models/research/universal_transformer.py](https://raw.githubusercontent.com/tensorflow/tensor2tensor/bafdc1b67730430d38d6ab802cbd51f9d053ba2e/tensor2tensor/models/research/universal_transformer.py)，核查行 [20, 22, 43, 209, 212, 213, 216, 219]。 [bafdc1b67730430d38d6ab802cbd51f9d053ba2e](https://github.com/tensorflow/tensor2tensor/commit/bafdc1b67730430d38d6ab802cbd51f9d053ba2e)。

### ACT · Adaptive Computation Time for Recurrent Neural Networks

机制：Accumulate learned halting probabilities to define a stopping time and weighted recurrent output. Optimize expected ponder cost.

成本：Compute depends on halting distribution. Ponder cost and runtime parallelism differ.

迁移与限制：Original is an RNN, not transferable to the retained eight-layer KV implementation as is.

去重：See P90 candidate deduplication. No earlier identical P90 implementation identified.

原文证据：[archived full text](../sources/ACT.txt)，SHA256 `be7151940d27e0f52ffa5334a9c8d87c20dad03a4d391152ad2715ea0728a854`。
实现证据等级：not verified。

### ALBERT · ALBERT: A Lite BERT for Self-Supervised Learning of Language Representations

机制：Factor vocabulary lookup into E then map width H, and optionally share parameters across depth. Authors also modify sentence order objective.

成本：Whole-model savings include layer sharing, not all from factorized embeddings.

迁移与限制：Truncated SVD yields a controlled approximation to the initial input table; fitting the old model is not exact.

去重：See P90 candidate deduplication. No earlier identical P90 implementation identified.

原文证据：[archived full text](../sources/ALBERT.txt)，SHA256 `5dd7a2cae11db2760da5a4dc3e51cbdd3f2dcd71e36e35c727ec5577f117a903`。
实现证据等级：versioned module body。 [modeling.py](https://raw.githubusercontent.com/google-research/albert/b772393d3dae115b493258ce8e37c17b2cc62100/modeling.py)，核查行 [44, 62, 88, 202, 279, 288, 482, 492]。 [b772393d3dae115b493258ce8e37c17b2cc62100](https://github.com/google-research/albert/commit/b772393d3dae115b493258ce8e37c17b2cc62100)。

### DeFINE · DeFINE: Deep Factorized Input Token Embeddings for Neural Sequence Modeling

机制：Compress input/outputs using hierarchical group transforms with skip connections replacing high-dimensional lookup/readout.

成本：Vocabulary size determines potential savings. Hierarchical projection introduces compute.

迁移与限制：FactorEmb is an SVD control and lacks the original hierarchical group transformation.

去重：See P90 candidate deduplication. No earlier identical P90 implementation identified.

原文证据：[archived full text](../sources/DeFINE.txt)，SHA256 `9feb0b13ff1aef6f16896d3ff73dfb82553099cac2270af791e0f24e3781b7c6`。
实现证据等级：not verified。

### VocabScale · Scaling Laws with Vocabulary: Larger Models Deserve Larger Vocabularies

机制：IsoFLOP, derivative and parametric fits relate optimal vocabulary parameters to non-vocabulary parameters sublinearly.

成本：Pretraining for varying vocabulary sizes requires retokenization and new embeddings, with character-normalized comparison.

迁移与限制：No fixed-tokenizer transplant. Original data regime is tens of thousands of language tokens.

去重：See P90 candidate deduplication. No earlier identical P90 implementation identified.

原文证据：[archived full text](../sources/VocabScale.txt)，SHA256 `f7511b9f131f98012f0d77fc32c711a5a8295bb8988e24bf8dd017db245e46a5`。
实现证据等级：repository documentation only。 [6701cc202af8b075a46eef8e9d263b3f2ebe012c](https://github.com/sail-sg/scaling-with-vocab/commit/6701cc202af8b075a46eef8e9d263b3f2ebe012c)。

### DepthAttention · Depth-Attention: Cross-Layer Value Mixing for Language Models

机制：Q_l 对同位置各层 K 做深度 softmax，再混合 V；稀疏 stride=L/2

成本：0.36–3B 预训练

迁移与限制：替换原 V cache；P86 零混合系数与原文零新增参数有别

去重：P86 actual run. Head mixing differs from mixing values along layer depth.

原文证据：[P86 archived primary full text, SHA rechecked](../../P86_large_scale_transformer_innovation_search/sources/DepthAttention_html.text)，SHA256 `093112ff9273e46e4e3087273dd8d5fa7ef42a99cc3b90e7264ac15ee23bb62e`。
实现证据等级：P86 archived official repository identity。 [9d7496963c780ab8c15cf03f7b8424d4d54bcca3](https://github.com/LUMIA-Group/Depth-Attention/commit/9d7496963c780ab8c15cf03f7b8424d4d54bcca3)。

### M3Former · M3Former: Fine-Grained Cross-Layer Mixing for Transformers

机制：Q/K/V/residual 的角色×通道组×层签名混合，令 W2=0、先验取最近层

成本：100M–1.4B dense、最高 4.6B MoE 预训练

迁移与限制：复制旧 LN 至 K/V，使用 8 组，评估端点信息分发

去重：P86 actual run. Learned cross-layer mixing does not repeat a shared block as P90 does.

原文证据：[P86 archived primary full text, SHA rechecked](../../P86_large_scale_transformer_innovation_search/sources/M3Former_html.text)，SHA256 `0f1ad4b97ddf5623c0a5983fe314de38e20ee5a5cc4ec4813eb0d1642508bb7f`。
实现证据等级：P86 archived official repository identity。 [7f4a764992669029087103cda72c5dc8a4081171](https://github.com/Kingchet10/m3former/commit/7f4a764992669029087103cda72c5dc8a4081171)。

### DCA · DeepCrossAttention: Supercharging Transformer Residual Connections

机制：每个 Q/K/V 读 GRN-v3，逐通道静态权重加随 Token 的 ReLU 深度系数

成本：论文比较多种 Transformer 深宽配置

迁移与限制：基础残差求和在零动态权重下保持，可减少输出来读的层；与 M3 的分组机制区分

去重：P86 actual run. Reuse depth connections as history, no default re-run.

原文证据：[P86 archived primary full text, SHA rechecked](../../P86_large_scale_transformer_innovation_search/sources/DCA_html.text)，SHA256 `d0bce5061265531fb3463990561e2f48a892a497db1c18480448f1a3a17662fe`。
实现证据等级：author repository link only or unavailable。

### mHC · mHC: Manifold-Constrained Hyper-Connections

机制：多流残差 Hres=Sinkhorn(logits)，归一化读取，门控写入

成本：PMLR 版本及 arXiv，表示规模见原实验表

迁移与限制：双流复制与 2×2 双随机闭式解进行迁移；未复刻作者融合分布式内核

去重：P86 trained and selected F0. P90 single-stream branch normalization does not add doubly stochastic multi-stream mixing.

原文证据：[P86 archived primary full text, SHA rechecked](../../P86_large_scale_transformer_innovation_search/sources/mHC_html.text)，SHA256 `82bad2406f1e88a51fcc78078f4bcc655fb41dd2c86b57df80da7e123ffb890c`。
实现证据等级：P86 archived official repository identity。 [370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18](https://github.com/deepseek-ai/TileKernels/tree/main/tile_kernels/mhc/commit/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18)。

### HiRes · Hierarchical Residuals: A Minimalist Decoupling of Residual Width from Compute Width

机制：块内普通残差，外为更宽的读写和 PostNorm

成本：OLMoE 1B/7B，500B Token

迁移与限制：每四层一次宽状态读写，PostNorm 逐步参与；实际额外计算会测量

去重：P86 actual run, selected F0. No repeated search over residual width.

原文证据：[P86 archived primary full text, SHA rechecked](../../P86_large_scale_transformer_innovation_search/sources/HiRes.pdf)，SHA256 `c1e37c90d1eb762511e344deaa8e56f479dd76d5de72e3552d59ff68bd6ccaa8`。
实现证据等级：author repository link only or unavailable。

### VWN · Virtual Width Networks

机制：过宽 embeddings+Generalized HC，A/B 矩阵将同维分片映到窄计算状态

成本：多个豆包类/通用 LLM 预训练规模，见 §4

迁移与限制：使用静态 GHC 作为单机制，半宽第三流，身份读写．把原文 MTP 组合剥离

去重：P86 actual run. Virtual residual width differs from a small vocabulary factor.

原文证据：[P86 archived primary full text, SHA rechecked](../../P86_large_scale_transformer_innovation_search/sources/VWN_html.text)，SHA256 `c22a7fee98a3650f8669fa6527d131096e44fad3b498e9d85f5e259c23de7a27`。
实现证据等级：author repository link only or unavailable。

### AttnRes · Attention Residuals

机制：每个子层以学习查询在深度 residual deltas 上 softmax，键 RMSNorm；Block 版汇总

成本：48B total/3B active，1.4T Token 预训练

迁移与限制：在本试验浅网络用 Full；sum 保持尺度后恒等初始化

去重：P86 actual run, selected F0. No trainable depth-wide history in P90.

原文证据：[P86 archived primary full text, SHA rechecked](../../P86_large_scale_transformer_innovation_search/sources/AttnRes.pdf)，SHA256 `444673994328f7be8aee9d96fb240596b6f254f06ebaa53a2673413a244198c9`。
实现证据等级：P86 archived official repository identity。 [85e22310fe5ee860b4a023de312d791de8a5a5e6](https://github.com/MoonshotAI/Attention-Residuals/commit/85e22310fe5ee860b4a023de312d791de8a5a5e6)。

### SATFormer · SATFormer: Learning When to Use Early Value Residuals in Transformers

机制：由每 token、每 KV head 的 ReLU(zW) 选择加到当前的早层 V

成本：130M–1.3B 预训练

迁移与限制：不同于历史 ResFormer 的固定标量；零初始用零处右导数，报告梯度合同

去重：P86 then P87 actual runs. P87 STOP. No re-run.

原文证据：[P86 archived primary full text, SHA rechecked](../../P86_large_scale_transformer_innovation_search/sources/SATFormer_html.text)，SHA256 `d9281f606d95e82bcc26629466934d0b10da07d09b6294ba1e1a15a712e14371`。
实现证据等级：P86 archived official repository identity。 [b001648a5c2190012094aeb260daff9c6efcd651](https://github.com/SkyeGunasekaran/SATFormer/commit/b001648a5c2190012094aeb260daff9c6efcd651)。

### Differential · Differential Transformer

机制：两 softmax 相减，指数参数化 λ，逐头归一化抑制噪声

成本：多尺寸 dense 预训练

迁移与限制：保持旧标准投影，加入可学习的差分分支并延后参与；额外 K cache

去重：P86 actual run. P90 does not repeat subtractive paired attention.

原文证据：[P86 archived primary full text, SHA rechecked](../../P86_large_scale_transformer_innovation_search/sources/Differential_html.text)，SHA256 `07b81c9a61b227d8ba9149bd467e282aba47eee41a43f05e13fa3dcc95d40f83`。
实现证据等级：P86 archived official repository identity。 [31c5b904ca1bf2afb4c234a6675c683a4e5fc7cd](https://github.com/microsoft/unilm/tree/master/Diff-Transformer/commit/31c5b904ca1bf2afb4c234a6675c683a4e5fc7cd)。

### DyT · Transformers without Normalization

机制：仿射 tanh(αx) 代替 norm；学习 α

成本：视觉、文本、扩散多设定

迁移与限制：各 block norm 先保持，允许偏离旧 LN；冻结终端 LN 口径

去重：P86 trained and selected F0. P90 branch LayerNorm does not replace all norms with tanh.

原文证据：[P86 archived primary full text, SHA rechecked](../../P86_large_scale_transformer_innovation_search/sources/DyT_html.text)，SHA256 `307c3545d60d22c1d6aadb825a3b9d060b46ff7846d12adf0f57a8258c4c5454`。
实现证据等级：P86 archived official repository identity。 [aab5dde0bc1bdd4410f687dad404c87b31808f90](https://github.com/jiachenzhu/DyT/commit/aab5dde0bc1bdd4410f687dad404c87b31808f90)。

### Engram · Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models

机制：多头不同素数的 n-gram hash embedding，query-key 门控、因果短卷积

成本：报告以 27B 级 MoE 及多规模预训练为主

迁移与限制：只用本词表，无引入外部结构标签，小表、两层、同分辨率；需查训练集匹配

去重：P86 actual lookup-memory arm. P90 vocabulary factorization has no n-gram retrieval.

原文证据：[P86 archived primary full text, SHA rechecked](../../P86_large_scale_transformer_innovation_search/sources/Engram_html.text)，SHA256 `3daaecb318d54d9cfb1926cf1751f258f9952c31b1ae89ae9b8b53d75d32f05d`。
实现证据等级：P86 archived official repository identity。 [fb7f84a21f91223715394a33a1dc24bbfb7f788e](https://github.com/deepseek-ai/Engram/commit/fb7f84a21f91223715394a33a1dc24bbfb7f788e)。

### HyperConnections · Hyper-Connections

机制：有符号多流读写和深度/宽度路由，不强制双随机

成本：含 OLMo 系列与 MoE 的预训练

迁移与限制：与 mHC 用相同流数、相同基本宽度，比较有无双随机限制

去重：P86 actual run. Per-branch LayerScale uses fixed stream count.

原文证据：[P86 archived primary full text, SHA rechecked](../../P86_large_scale_transformer_innovation_search/sources/HyperConnections_html.text)，SHA256 `0f4b1db20d0d0c00b1076235764d459a838ec37fe33032d6580d16a26c3f38bf`。
实现证据等级：author repository link only or unavailable。

### Mega · Mega: Moving Average Equipped Gated Attention

机制：移动平均与门控注意力，EMA 权重可解析展开

成本：语言/长程任务，模型规模按 Table 1–6

迁移与限制：只移植一项有限窗 EMA，保持 native SDPA，和 MBF 的自由滤波器区分

去重：P86/P87 implemented its EMA subset. P90 attention variants have no recurrence over token order.

原文证据：[P86 archived primary full text, SHA rechecked](../../P86_large_scale_transformer_innovation_search/sources/Mega_html.text)，SHA256 `157f766ec66ce32fc46f27ab6004c0acb22c7824ed5539f1d43b063f9284e6a4`。
实现证据等级：author repository link only or unavailable。

### DenseFormer · DenseFormer: Enhancing Information Flow in Transformers via Depth Weighted Averaging

机制：对从输入开始的 block 隐状态线性加权

成本：文献多尺度 decoder 预训练

迁移与限制：P85 已精确恒等迁移、Step0 选回，保留作去重

去重：P85 trained and selected F0. No re-training.

原文证据：[P86 archived primary full text, SHA rechecked](../../P86_large_scale_transformer_innovation_search/sources/DenseFormer_html.text)，SHA256 `c8565a05826fabc6933bf91ca755ae2a595f7560c30d5d671610f3b6d50d6e97`。
实现证据等级：author repository link only or unavailable。

### GatedAttention · Gated Attention for Large Language Models: Non-linearity, Sparsity, and Attention-Sink-Free

机制：Hidden→头维 sigmoid 乘 SDPA 输出

成本：1.7B dense、15A2B MoE

迁移与限制：历史 G1 elementwise C0/C2 反转，为本轮诊断支点

去重：P85 actual run and STOP. Per-head output gating differs from QK normalization and head mixing.

原文证据：[P86 archived primary full text, SHA rechecked](../../P86_large_scale_transformer_innovation_search/sources/GatedAttention_html.text)，SHA256 `8cc087e8b3ffde6167760a2092a09415e5cc14dafbc7717192f39e0cc42cb7ec`。
实现证据等级：author repository link only or unavailable。

### LayerSkip · LayerSkip: Enabling Early Exit Inference and Self-Speculative Decoding

机制：层丢弃、共享 LM head 的早退损失与 self speculation

成本：多个 Llama 型模型

迁移与限制：计算路径机制对照，正式 P86 不引入层早退和反事实选择

去重：Separate self-speculation concept. Compare with P33 and P58 before extending.

原文证据：[P86 archived primary full text, SHA rechecked](../../P86_large_scale_transformer_innovation_search/sources/LayerSkip_html.text)，SHA256 `006b7dc6c513a5b706e78dac1f4143794faf82a5d4b1a4681fe198732023506f`。
实现证据等级：author repository link only or unavailable。

