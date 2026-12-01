# P40 连续条件表示文献核验

访问日期 2026-11-23（Asia/Shanghai）。【已直接核查】链接为论文或作者发布页；未确认的权重与原版代码原样标记。未下载权重。

优先复核五个实现 DiT 的 AdaLN、Prefix-Tuning、FiLM、HierG2G 的分层图解码、BLT 的局部–全局事件接口。评分和 P41 放行分开。

【由数据推断】P40 输入已经有效，深层没有观测到条件消失。只试能测量条件路由增量的局部调制，比较参数量相当的静态适配器。FiLM 在残差特征上调制，AdaLN 调整归一化后的比例与平移，Prefix-Tuning 改变各层注入的注意力 K/V。三者应独立消融，不能视作三条论文创新。

FiLM 计算 h'=γ(c)⊙h+β(c)。DiT 在每个块用条件输出归一化统计后的尺度和平移，并零初始化残差门。MatterGPT 现有 LayerNorm 是静态参数，P17 的条件记忆与门控是另外的注意力支路。可在冻结预归一化归约后加动态增量，保持原权重函数在初值精确复现。单标量 z-score 的等价仿射已经 CPU 验证，单做归一化没有独立贡献。

β-VAE/FactorVAE 关注潜空间归纳偏置；强迫属性与结构独立会直接破坏可观察关联。Conditional VAE 的目标是 E_q log p(S|z,c)−β KL(q(z|S,c)∥p(z|c))，分别记录 KL、有效潜维、oracle 与 prior 的结构读出，以及失败和多样性。InfoGAN 启发条件互信息下界；在本任务可用等容量分类器或条件置换估计组成/晶系/长度/来源/结构分组后的增量。现有重复配方极少，不能把无条件 MI 或事件条件 CE 写成受控结构信息。本阶段只算证据、没有训练。Flow Matching 仅适合确立低维计划后再比较，模型每次多步调用成本须计入。

## FiLM: Visual Reasoning with a General Conditioning Layer · AAAI 2018

Perez, Strub, de Vries, Dumoulin, Courville。CLEVR; question encoder controls affine feature maps in visual blocks。 [论文](https://arxiv.org/abs/1709.07871) · [作者代码](https://github.com/ethanjperez/film)

训练代码 Yes; CLEVR training in author repository。预训练权重 未核查。

【由数据推断】迁移方法为仅接冻结属性流 FFN 边界，复用 affine 实现。拟新增 condition_film.py; train_adapter.py; decode_kv.py。训练及单机约束为不重训主干；单 H20 小规模。差异为共享经标准化的连续输入，保持给定 SLICES 条件分布的因果解码。

## Scalable Diffusion Models with Transformers · ICCV 2023

Peebles, Xie。图像潜扩散；DiT Transformer 中 adaLN-Zero。 [论文](https://arxiv.org/abs/2212.09748) · [作者代码](https://github.com/facebookresearch/DiT)

训练代码 Yes; models.py and train.py。预训练权重 官方仓库列出 DiT-XL/2 256/512。

【由数据推断】迁移方法为复用零起点、尺度与偏置，不引入扩散时间或额外门控。拟新增 condition_adaln.py; train_adapter.py; decode_kv.py。训练及单机约束为只训约 105K 参数；单 H20。差异为P40 针对连续值在 next-token 中的作用，且保留原 pre-LN 和 C2。

## Prefix-Tuning: Optimizing Continuous Prompts for Generation · ACL 2021

Li, Liang。带冻结语言主干的表格到文本与摘要，可训练前缀 K/V。 [论文](https://aclanthology.org/2021.acl-long.353/) · [作者代码](https://github.com/XiangLi1999/PrefixTuning)

训练代码 Yes; GPT-2/BART task scripts and prefix loading。预训练权重 作者仓库存在加载接口，公开任务权重未核查。

【由数据推断】迁移方法为把固定输入改成每层两槽条件 K/V，保持真实序列位置。拟新增 condition_kv_prefix.py; train_adapter.py; decode_kv.py。训练及单机约束为冻结主干，单卡小模块。差异为每样本连续标量决定前缀，主方法仍为 Prefix-Tuning 的迁移。

## Learning Structured Output Representation using Deep Conditional Generative Models · NeurIPS 2015

Sohn, Lee, Yan。结构化视觉输出；条件识别模型、条件先验和生成解码器。 [论文](https://papers.nips.cc/paper/2015/hash/8d55a249e6baa5c06772297520da2051-Abstract.html) · 未核查原作者官方 GitHub；作者入口 https://sites.google.com/site/kihyuksml/

训练代码 原始同版训练代码未核查。预训练权重 未核查。

【由数据推断】迁移方法为用轻型 SLICES 后验和条件先验，保持局部自回归。拟新增 cvae_encoder.py; prior.py; train_elbo.py。训练及单机约束为训练新后验/先验/适配器；需过小样本坍缩门。差异为需用 prior 实际采样验证，避免 oracle 后验作弊。

## InfoGAN: Interpretable Representation Learning by Information Maximizing Generative Adversarial Nets · NeurIPS 2016

Chen, Duan, Houthooft, Schulman, Sutskever, Abbeel。GAN 中用变分下界约束可识别的潜代码。 [论文](https://arxiv.org/abs/1606.03657) · [作者代码](https://github.com/openai/InfoGAN)

训练代码 Yes; author implementation and run scripts。预训练权重 未核查。

【由数据推断】迁移方法为仅借可验证的信息下界，结构重复组内比较，去掉 GAN。拟新增 conditional_probe.py; train_info_loss.py。训练及单机约束为诊断可仅 CPU，训练项目前不放行。差异为控制配方和序列长，禁止把属性和结构强制独立。

## Disentangling by Factorising · ICML 2018

Kim, Mnih。以聚合后验总相关性控制潜向量耦合，图像无监督。 [论文](https://proceedings.mlr.press/v80/kim18b.html) · 原论文官方 GitHub 未核查；后续基准 https://github.com/google-research/disentanglement_lib

训练代码 后续基准有实现，原论文训练代码未核查。预训练权重 未核查。

【由数据推断】迁移方法为只对结构残差作诊断，排除全局物性独立假设。拟新增 latent_probe.py; train_factor.py。训练及单机约束为需训练潜模型和辅助判别器，1,847 组风险高。差异为先识别化学混杂，统计独立目标需特定条件。

## Flow Matching for Generative Modeling · ICLR 2023

Lipman, Chen, Ben-Hamu, Nickel, Le。条件概率路径匹配训练速度场，连续像素/潜空间。 [论文](https://arxiv.org/abs/2210.02747) · [作者代码](https://github.com/facebookresearch/flow_matching)

训练代码 Yes; 官方 continuous/discrete library and examples。预训练权重 论文版本公开权重未核查。

【由数据推断】迁移方法为在低维条件计划上训练流，现有 AR 作下游。拟新增 plan_flow.py; train_flow.py; roundtrip_plan.py。训练及单机约束为新训速度头；H20 可原型，样本与多次先验调用不佳。差异为不能直接以连续速度替代离散 SLICES 概率。

## LoRA: Low-Rank Adaptation of Large Language Models · ICLR 2022

Hu, Shen, Wallis, Allen-Zhu, Li, Wang, Wang, Chen。低秩静态增量训练，冻结主模型。 [论文](https://arxiv.org/abs/2106.09685) · [作者代码](https://github.com/microsoft/LoRA)

训练代码 Yes; loralib and example training。预训练权重 官方列语言任务适配器，SLICES 权重无。

【由数据推断】迁移方法为匹配参数、优化及训练 Token 的静态对照。拟新增 condition_controls.py; train_adapter.py。训练及单机约束为单卡小模块，仅对照。差异为隔离继续训练容量和条件依赖。
