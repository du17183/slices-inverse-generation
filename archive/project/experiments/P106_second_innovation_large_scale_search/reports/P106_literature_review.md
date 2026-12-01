# P106 原始文献检索与机制比较

本次目录含 68 篇去重原始作品，10 个技术家族各至少 5 篇。直接访问 arXiv、ACL、PMLR、CVF、USENIX 和部分作者代码，日期为 2026-11-30。发表状态与官方代码只有可核对出处时才登记，未闭合写 UNKNOWN。各篇的检索定位区分正文方法、实验、消融和局限；检索到正文索引不等于读到相应章节，且主论文没有独立消融／局限节时保留缺口。文献中成本沿用机制量级，未转换为本机实测。

已发表作者实验与 MatterGPT 的自由生成证据分别记录。结果栏概括原任务；可迁移性或失败原因属于由数据和方法推断。尤其不能把 NLP 约束、更低 NLL、图片保真度或定理的可采样性替换为有效晶体和属性效果。

## 序列级优化

| 原始作品 | 数学目标与机制 | 原任务结果 | 迁移边界 |
|---|---|---|---|
| [Sequence Level Training with Recurrent Neural Networks](https://arxiv.org/abs/1511.06732) | MIXER 先 CE 后逐渐扩大用 REINFORCE 优化的后缀 | 在翻译、摘要、图像描述的任务指标上优于逐 Token 目标对照 | 信用分配噪声和训练成本较高；P32/P34 重叠 |
| [Minimum Risk Training for Neural Machine Translation](https://arxiv.org/abs/1512.02433) | 在采样候选集内按 p^α 归一化，最小化期望任务损失 | 翻译以 BLEU 等评估，部分目标与训练风险一致 | 候选支持与温度决定风险；P32 有直接对照 |
| [Self-critical Sequence Training for Image Captioning](https://arxiv.org/abs/1612.00563) | 序列强化学习以模型自身测试时解码输出的奖励作为基线 | MS COCO 描述的 CIDEr 提升 | 奖励过拟合与生成方差；结构任务奖励合同不同 |
| [High Quality Rather than High Model Probability: Minimum Bayes Risk Decoding with Neural Metrics](https://arxiv.org/abs/2111.09388) | 选使有限样本集合平均神经效用最大的候选 | 翻译人工/神经指标对比 MAP/MBR | 用同一代理选和评会夸大效益；P28 已研究 |
| [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347) | 限制策略概率比的 clip surrogate | 多种模拟控制任务与当时策略梯度对照 | 不是结构奖励来源；P34 预算与奖励警示 |
| [Scheduled Sampling for Sequence Prediction with Recurrent Neural Networks](https://arxiv.org/abs/1506.03099) | 训练时随日程从真前缀转向模型前缀 | 任务中测试时前缀分布改善的实验 | 混合前缀下的监督语义不总成立；P37/P103 |

## 偏好优化

| 原始作品 | 数学目标与机制 | 原任务结果 | 迁移边界 |
|---|---|---|---|
| [Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://arxiv.org/abs/2305.18290) | 用参考策略对数比和 sigmoid 对学习隐式奖励差 | 情感与对话等偏好对照中有竞争力 | 偏好因果有效性不由损失保证；P31 已做 |
| [A General Theoretical Paradigm to Understand Learning from Human Preferences](https://arxiv.org/abs/2310.12036) | ΨPO 理论；IPO 将参考比差拉向有限目标间隔 | 文中比较偏好目标的极限行为和小型示例 | 不能校正结构潜变量或配对偏差 |
| [KTO: Model Alignment as Prospect Theoretic Optimization](https://arxiv.org/abs/2402.01306) | 按 desirable/undesirable 损失与 KL 参考点构建前景价值 | 多语言模型对齐任务与 DPO 等比较 | 阈值导致的审查和标签错误继续存在 |
| [ORPO: Monolithic Preference Optimization without Reference Model](https://arxiv.org/abs/2403.07691) | NLL 与偏好赔率惩罚合并，去参考模型 | 指令对齐设置中报告提升 | 对频繁模板和长度的偏好不能直接归因 |
| [SimPO: Simple Preference Optimization with a Reference-Free Reward](https://arxiv.org/abs/2405.14734) | 长度归一化平均 logp 隐式奖励加固定 margin | 指令基准中与多种偏好优化比较 | 长度归一化可能偏好短 SLICES，影响覆盖 |
| [Diffusion Model Alignment Using Direct Preference Optimization](https://arxiv.org/abs/2311.12908) | 用扩散变分界构造基于偏好差的 DPO 形式 | 图像偏好数据与图像/文本对齐对比 | 自回归晶体不用扩散替代式；同域标签强约束 |

## 推理时搜索与计算

| 原始作品 | 数学目标与机制 | 原任务结果 | 迁移边界 |
|---|---|---|---|
| [Diverse Beam Search: Decoding Diverse Solutions from Neural Sequence Models](https://arxiv.org/abs/1610.02424) | 分组 beam 加跨组多样性罚项 | 覆盖及重排机会在文本任务提升 | 不保持随机采样概率；P32/69 直接重叠 |
| [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192) | 先用草稿采样，再分段验收并从正残差纠正 | 大型语言模型的延迟降低 | 小模型、约束与 GPU 形状可能吞掉收益；P33 |
| [Self-Consistency Improves Chain of Thought Reasoning in Language Models](https://arxiv.org/abs/2203.11171) | 多条推理路径，对答案进行边际化/投票 | 算术与常识任务改善 | 相同答案可投票，唯一晶体不应按出现次数奖励 |
| [Tree of Thoughts: Deliberate Problem Solving with Large Language Models](https://arxiv.org/abs/2305.10601) | 对部分推理节点评分后进行广度/深度搜索 | 24 点等搜索任务有效 | 晶体前缀价值缺失；等时独立采样是必要对照 |
| [Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters](https://arxiv.org/abs/2408.03314) | 按查询难度分配计算，比较搜索与生成修订 | 数学任务按难度出现收益分层 | 无可信前缀价值不能照搬；P58 |
| [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180) | 分页 KV、块共享、连续请求调度 | 长短请求混合服务场景提高吞吐 | 长度415下不是速度保证；单纯行压缩不构成独立创新 |
| [Orca: A Distributed Serving System for Transformer-Based Generative Models](https://www.usenix.org/conference/osdi22/presentation/yu) | 迭代级调度与选择性批处理 | 持续接收不同序列进度的服务吞吐实验 | 通用迭代级调度先例。P106 必须区分 C2 迁移及新算法 |

## 验证器与能量引导

| 原始作品 | 数学目标与机制 | 原任务结果 | 迁移边界 |
|---|---|---|---|
| [Plug and Play Language Models: A Simple Approach to Controlled Text Generation](https://arxiv.org/abs/1912.02164) | 属性判别梯度扰动隐藏状态并抑制基础分布漂移 | 文本情感和话题控制 | 缺独立标签，P28 指标与成本警示 |
| [FUDGE: Controlled Text Generation With Future Discriminators](https://arxiv.org/abs/2104.05218) | p(token∣prefix) × p(属性∣续写前缀)，条件贝叶斯重权 | 多种文本控制属性的判别结果 | 前缀截断、校准要求；P28 已直接做 |
| [Contrastive Decoding: Open-ended Text Generation as Optimization](https://arxiv.org/abs/2210.15097) | 可行 token 集内最大化专家与弱模型 logp 差 | 开放式文本质量与退化对照 | 弱模型为何提供有益差异在晶体中没有证据 |
| [Training Verifiers to Solve Math Word Problems](https://arxiv.org/abs/2110.14168) | 训练结果验证器从多条生成中选候选 | 数学题结果监督可提高解题率 | 对晶体缺等可信外部真值；重抽基线 |
| [Let's Verify Step by Step](https://arxiv.org/abs/2305.20050) | 对过程步骤标注，学习步骤验证并完成候选重排 | 数学推理过程监督有优势 | P103 未有可识别的前缀因果标签；不能从终点反推 |
| [DExperts: Decoding-Time Controlled Text Generation with Experts and Anti-Experts](https://arxiv.org/abs/2105.03023) | 主模型 + α(专家−反专家)的 logit 集成 | 文本情感与毒性控制 | 不能将 P0 与 ALIGNN 的相关误差视为可抵消 |

## 条件与多目标

| 原始作品 | 数学目标与机制 | 原任务结果 | 迁移边界 |
|---|---|---|---|
| [Classifier-Free Diffusion Guidance](https://arxiv.org/abs/2207.12598) | 条件与无条件 score 线性组合 | 图像的保真度/覆盖权衡 | 原文是扩散，MatterGPT 的自回归版本 P29 已试 |
| [Diffusion Models Beat GANs on Image Synthesis](https://arxiv.org/abs/2105.05233) | 用有噪分类器梯度引导扩散 | 图像 FID 等与 GAN 对照 | 序列离散约束和形成能条件不直接可导 |
| [Gradient Surgery for Multi-Task Learning](https://arxiv.org/abs/2001.06782) | 当任务梯度内积为负时投影移除冲突分量 | 多任务监督及强化学习基准 | 先确认真实冲突与结构/属性标签；P48/P76 |
| [Multi-Task Learning as Multi-Objective Optimization](https://arxiv.org/abs/1810.04650) | 以梯度凸组合最小范数找 Pareto 驻点 | 多任务分类/视觉比较 | 语言、重构、代理三者的尺度不能随意并列 |
| [Multi-Task Learning as a Bargaining Game](https://arxiv.org/abs/2202.01017) | 以任务收益的谈判解确定聚合梯度 | 多任务学习基准 | 更复杂聚合不等价于目标值响应；P97 范围 |
| [Stay on topic with Classifier-Free Guidance](https://arxiv.org/abs/2306.17806) | 将 conditional/unconditional 组合用于自回归 LM | 多语言生成/指令控制对照 | P29 已覆盖核心，电压图合法性仍由 C2 |

## 训练动态与优化

| 原始作品 | 数学目标与机制 | 原任务结果 | 迁移边界 |
|---|---|---|---|
| [Sharpness-Aware Minimization for Efficiently Improving Generalization](https://arxiv.org/abs/2010.01412) | minimize max_{‖ε‖≤ρ} L(θ+ε) | 视觉泛化和噪声稳健性 | 参数邻域平坦不蕴含结构新颖；P77/P82 |
| [ASAM: Adaptive Sharpness-Aware Minimization for Scale-Invariant Learning of Deep Neural Networks](https://arxiv.org/abs/2102.11600) | 以参数相对尺度定义 SAM 扰动 | 通常改进分类泛化 | 训练 Token/时间公平性必须同时对照 |
| [Averaging Weights Leads to Wider Optima and Better Generalization](https://arxiv.org/abs/1803.05407) | 对后期 SGD 权重取均值 | 分类精度/广泛更平坦的解 | 历史后期退化可能贯穿被平均区间 |
| [Model soups: averaging weights of multiple fine-tuned models improves accuracy without increasing inference time](https://arxiv.org/abs/2203.05482) | 在同初始化微调模型间进行 uniform/greedy 权重平均 | 图像迁移等同推理预算可改善泛化 | P78 早停须为对照；目标/测试不可复用作选汤 |
| [Symbolic Discovery of Optimization Algorithms](https://arxiv.org/abs/2302.06675) | 搜索得到 Lion 符号动量更新 | 图像与文本任务中展示训练效率变化 | 简单换优化器不满足独立性 |
| [Sophia: A Scalable Stochastic Second-order Optimizer for Language Model Pre-training](https://arxiv.org/abs/2305.14342) | 对角曲率估计及逐坐标 clip 更新 | 语言模型训练效率对照 | 短预算/小模型是否可摊销未知 |
| [Overcoming catastrophic forgetting in neural networks](https://arxiv.org/abs/1612.00796) | 用 Fisher 加权的参数距离保留旧任务 | 持续学习缓解遗忘 | 保留参数不等价于保留自由生成；P64/P77 |

## 潜变量与分层生成

| 原始作品 | 数学目标与机制 | 原任务结果 | 迁移边界 |
|---|---|---|---|
| [Neural Discrete Representation Learning](https://arxiv.org/abs/1711.00937) | 量化连续编码，学习离散码本与先验 | 图像/语音的可用离散码 | 周期拓扑的身份是否保留需要独立检查 |
| [Autoregressive Image Generation using Residual Quantization](https://arxiv.org/abs/2203.01941) | 逐级量化残差，按位置建模码栈 | 图像质量与序列压缩对照 | 离散码可归并不同晶体，不能默认可逆 |
| [Crystal Diffusion Variational Autoencoder for Periodic Material Generation](https://arxiv.org/abs/2110.06197) | 周期结构潜变量用于条件扩散晶体解码 | 材料结构重建与生成基准 | 改变后端也是变量，P68/59 接近 |
| [MEGABYTE: Predicting Million-byte Sequences with Multiscale Transformers](https://arxiv.org/abs/2305.07185) | 全局 patch Transformer 与局部字节预测分工 | 支持极长字节序列 | 长度415潜在收益小；结构事件方法 P43/P44 |
| [Jukebox: A Generative Model for Music](https://arxiv.org/abs/2005.00341) | 多尺度 VQ 压缩音频后自回归生成多层码 | 长音频和歌词条件样例 | 拓扑、合法性和几何不能共享音频评测 |
| [Taming Transformers for High-Resolution Image Synthesis](https://arxiv.org/abs/2012.09841) | 感知损失训练量化码，再以 Transformer 预测码 | 高分辨图像合成对照 | 感知距离在晶体拓扑上无直接意义 |

## 替代序列架构

| 原始作品 | 数学目标与机制 | 原任务结果 | 迁移边界 |
|---|---|---|---|
| [Mamba: Linear-Time Sequence Modeling with Selective State Spaces](https://arxiv.org/abs/2312.00752) | 输入依赖选择性 SSM 与并行 scan | 长序列吞吐和建模实证 | 固定415短序列上需对比已有 KV，P56/57 |
| [Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality](https://arxiv.org/abs/2405.21060) | 利用结构化状态空间对偶优化序列核 | 语言模型与系统吞吐对照 | 不能把纸面复杂度换算成当前后端速度 |
| [Retentive Network: A Successor to Transformer for Large Language Models](https://arxiv.org/abs/2307.08621) | 可并行、递归与分块的 retention | 长序列与同类模型效率比较 | 远端引用精确读取能力未获支持 |
| [RWKV: Reinventing RNNs for the Transformer Era](https://arxiv.org/abs/2305.13048) | 并行训练、递归推理的 TimeMix/ChannelMix | 语言建模与效率验证 | 跨位置周期引用需要独立测试 |
| [Transformer-XL: Attentive Language Models Beyond a Fixed-Length Context](https://arxiv.org/abs/1901.02860) | 跨 segment 复用缓存隐状态与相对位置 | 远程语言依赖与 perplexity | 本项目一般一晶体一窗口，跨段可用性未证实 |
| [Compressive Transformers for Long-Range Sequence Modelling](https://arxiv.org/abs/1911.05507) | 压缩旧记忆并以辅助目标保持信息 | 长文语言任务 | 压缩可能丢失精确节点身份；P57 |
| [Universal Transformers](https://arxiv.org/abs/1807.03819) | 迭代共享参数的 Transformer 并可动态停算 | 算法任务及翻译实验 | 迭代开销与收益需要等算力 |
| [Adaptive Computation Time for Recurrent Neural Networks](https://arxiv.org/abs/1603.08983) | 以可学习停止质量与 ponder cost 分配递归步 | 算法任务和字符语言实验 | P58/P90 类重叠 |
| [Mixture-of-Depths: Dynamically allocating compute in transformer-based language models](https://arxiv.org/abs/2404.02258) | 按固定容量路由 token 跳过部分 block | 报告匹配预算下的语言建模收益 | 短晶体行与 P58/P90 已探索；无属性监督 |

## 结构化预测与约束

| 原始作品 | 数学目标与机制 | 原任务结果 | 迁移边界 |
|---|---|---|---|
| [PICARD: Parsing Incrementally for Constrained Auto-Regressive Decoding from Language Models](https://arxiv.org/abs/2109.05093) | 每步通过增量解析拒绝非法 token | SQL 有效性与执行匹配改善 | 与 C2 是同一家族先例，不作为新法 |
| [OptNet: Differentiable Optimization as a Layer in Neural Networks](https://arxiv.org/abs/1703.00443) | 隐式微分的二次规划层 | 若干受约束的学习问题 | 连续松弛不能验证整数周期图合法性 |
| [Differentiable Convex Optimization Layers](https://arxiv.org/abs/1910.12430) | 将参数化凸规划拆成仿射–求解–仿射 | 多种可导优化应用案例 | 结构重构不是已验证的凸目标 |
| [Lexically Constrained Decoding for Sequence Generation Using Grid Beam Search](https://arxiv.org/abs/1704.07138) | 网格 beam 通过状态跟踪必须出现的词 | 受控机器翻译任务满足指定词汇 | 域内 C2/PGCD 近邻；仅合法性变化 |
| [Grammar-Constrained Decoding for Structured NLP Tasks without Finetuning](https://arxiv.org/abs/2305.13971) | 按输入构造语法并屏蔽不可延展 token | 结构 NLP 任务可用 | 先验语法规则不是几何或属性标签 |
| [Practical graph isomorphism, II](https://arxiv.org/abs/1301.1493) | 分区细化和搜索求图规范标号 | 有色图同构工具性能 | 电压 switching 和 GL(3,Z) 需额外精确证书；P10/P103 |
| [Structured Prediction Energy Networks](https://proceedings.mlr.press/v48/belanger16.html) | 全局输出能量含局部与共享结构项，在松弛标签空间中迭代优化 | 多标签基准展示表达力和预测速度取舍 | 不能直接提供周期晶体的可验证目标 |
| [Grammar-Aligned Decoding](https://arxiv.org/abs/2405.21047v4) | 以未来可完成概率重权、借先前样本逐步估计；ASAp | 代码生成和结构 NLP 的条件概率语义与样本似然比较 | 整体条件分布与 C2 逐步 mask 不同；无可验证几何质量收益 |

## 课程与数据中心方法

| 原始作品 | 数学目标与机制 | 原任务结果 | 迁移边界 |
|---|---|---|---|
| [Online Batch Selection for Faster Training of Neural Networks](https://arxiv.org/abs/1511.06343) | 按损失排行提高困难例的采样概率 | 视觉任务更快优化 | 硬例也可能是噪声或不可辨识；P25 |
| [Not All Samples Are Created Equal: Deep Learning with Importance Sampling](https://arxiv.org/abs/1803.00942) | 按梯度代理采样并用重要性权重校正 | 视觉训练提速和梯度方差证据 | 不保证改变期望目标下的自由生成 |
| [Deduplicating Training Data Makes Language Models Better](https://arxiv.org/abs/2107.06499) | 去除近重复样本及公共长子串 | 语言模型复读及泄漏减少 | E1去重不足以证明E3无泄漏；P65/P104 |
| [Data Selection for Language Models via Importance Resampling](https://arxiv.org/abs/2302.03169) | 用目标域与数据池简化特征密度比重抽 | 数据选择提升语言微调或预训练效果 | 参考库外区域标签覆盖未知 |
| [DoReMi: Optimizing Data Mixtures Speeds Up Language Model Pretraining](https://arxiv.org/abs/2305.10429) | 小模型用 excess-loss 分组鲁棒优化推断语料混合 | 训练数据混合优化语言评测 | P81/P82 的规模差不是材料分组的因果证据 |
| [DataComp-LM: In search of the next generation of training sets for language models](https://arxiv.org/abs/2406.11794) | 固定训练/评测骨干基准比较数据过滤 | 证明数据管道影响语言模型表现 | 晶体应按结构等价分组；禁止按代理好坏事后过滤 |
| [Competence-based Curriculum Learning for Neural Machine Translation](https://aclanthology.org/N19-1119/) | 随模型 competence 扩张难度分位可见训练集 | 翻译学习效率与对照性能 | 最难或最易序列不是最终结构质量标签；P22/P30 |

复核列表见 [文献逐条登记](P106_literature_catalog.csv) 和 [原始来源清单](../manifests/P106_literature_manifest.csv)。
