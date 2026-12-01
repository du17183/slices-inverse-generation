# P36 文献和机制边界

核查时间为 2026-11-23。本轮采用固定教师生成前缀上的离线自蒸馏。蒸馏对象是冻结策略经过 C2 掩码后的合法后验。结构闭合由真实的前缀相位、已覆盖集合与剩余窗口决定。

| 来源 | 核查结论与 P36 的区别 |
| --- | --- |
| Kim & Rush，ACL 2016 | 论文正式标题为 Sequence-Level Knowledge Distillation。Seq-KD 由 beam 最高分翻译序列做硬标签，Word-KD 使用词概率，Seq-Inter 按参考 BLEU 选序列。P36 K3 的 CE 属于 Seq-KD 的 SLICES 应用。K2 增加结构终点评价，用于分离只学成功样本的 RFT。读了作者原文与底层 seq2seq-attn 项目；未认证独立可复跑的原 Seq-KD release。[ACL 原文](https://aclanthology.org/D16-1139.pdf) · [作者代码](https://github.com/harvardnlp/seq2seq-attn) |
| Hinton 等，2015 | 温度软化 teacher/student 的类别分布，\(T^2\) 用于补偿温度改变的梯度尺度。P36 保持相同网络大小，变化在教师的采样策略及合法支持集。其主要目的为摊销 C2，而非减模型体积。[原文](https://arxiv.org/abs/1503.02531) |
| Agarwal 等，arXiv:2306.13649 / ICLR 2024 | 同一篇论文，GKD 是统一的广义框架，on-policy 部分使用当前学生自己的轨迹，算法 1 用 λ 在固定样本与学生样本间混合并允许不同散度。P36 K4 对应固定教师数据与前向 KL 的特例，额外定义教师为 C2 策略；未在学生轨迹在线查询教师。审阅 TRL 的 GKDTrainer 以核实参考实现的采样与散度选择。它是独立实现，未作为 P36 依赖。[论文 HTML](https://arxiv.org/html/2306.13649) · [DeepMind 发布](https://deepmind.google/research/publications/48050/) · [TRL 代码](https://github.com/huggingface/trl/blob/main/trl/experimental/gkd/gkd_trainer.py) |
| Gu 等，MiniLLM，arXiv:2306.08543 | v1 标题 Knowledge Distillation of Large Language Models，后续标题明确 On-Policy Distillation。MiniLLM 是另一篇论文，使用逆向 KL、学生生成及方差控制。作者 MiniLLM 开源目录可定位。本轮使用强制零概率的教师和全支持学生，直接逆向 KL 会发散。[v1](https://arxiv.org/abs/2306.08543v1) · [v6](https://arxiv.org/abs/2306.08543) · [作者代码](https://github.com/microsoft/LMOps/tree/main/minillm) |
| Policy Distillation | 用教师动作分布监督学生策略的范式早已有。P36 将动作定义为冻结词表中的下一词，随状态限制教师而学生推理仍为 C0。[Rusu 等](https://arxiv.org/abs/1511.06295) |
| Grammar-Constrained / Grammar-Aligned Decoding | Geng 等在推理时施加动态候选集合。Park 等指出逐步归一化 mask 一般不同于给整条轨迹全局条件化，ASAp 用未来可完成概率控制。P36 蒸馏冻结 C2 的局部掩码策略，不声称获得未约束分布给定全局合法性的精确条件分布。[Geng 等](https://aclanthology.org/2023.emnlp-main.674/) · [Park 等](https://arxiv.org/abs/2405.21047) |
| SKIM，arXiv:2611.07558v1 | 最接近的公开先例。面向语法约束的 LLM agent，角色划分后做剪枝和有效词集合上的 on-policy KL，部署仍使用结构约束。P36 部署目标是无外部 mask 的全词表学生，显式惩罚非法词总质量。不能把合法 mask 当蒸馏信号本身视为新贡献。[SKIM 正文](https://arxiv.org/html/2611.07558v1) |
| 语法归纳、程序/语义结构生成 | 本轮检索了约束 LM、teacher–student、grammar induction、program synthesis 和 semantic parsing。已核查的语义解析例子把理由蒸馏与推理时 trie 结合，程序生成中的文法或语义剪枝在解码时执行。P36 不估计文法；候选来自经过 P16/P30 验证的手工状态机。未核查所有程序合成及符号自蒸馏文献，不能声称首个。[语义解析一手论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC13454578/) · [ChopChop](https://doi.org/10.1145/3776708) · [Grammar Prompting](https://deepmind.google/research/publications/83400/) |

可能的技术贡献是保持 SLICES 词表与同初始化，在训练前缀上分解并测量合法词排序和非法质量，将 Soft KD 与等预算 RFT、Hard KD 和直接 C2 比较，同时以 C0 合理唯一吞吐检验能否省去约束。技术主张需要实体结构收益和预算证据。单有序列 KD 或前缀 KL 下降不足以成为第二个独立创新点。
