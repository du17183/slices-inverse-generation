# P49｜论文与源代码核查

核查日期 2026-11-24。目标是区别并行未来头、逐深度条件预测、推理草稿和 SLICES 专用结构贡献。

| 工作与出处 | 原机制、对照与资产 | P49 关系 |
|---|---|---|
| Gloeckle、Idrissi、Rozière、Lopez-Paz、Synnaeve，ICML 2024 | 共享主干并行预测距离 1 到 n 的真值，分别交叉熵。对照通过调整主干/头深度匹配参数和计算，分头顺序反传减小显存。作者释出一阶和四阶权重；原训练流水线未核实。 [论文 §2](https://proceedings.mlr.press/v235/gloeckle24a.html) · [作者权重](https://huggingface.co/facebook/multi-token-prediction) | P45 按单未来块、共享 unembedding 的特例适配。目标位置在同一 prefix 下，没有先看真实前词。 |
| DeepSeek-AI，DeepSeek-V3 技术报告，2024/2025 | 深度 k 接上一深度的状态和真实 t+k token embedding，经各自 RMSNorm、拼接投影、因果块和共享读出，预测 t+k+1。实验深度 D=1。主模型和 MTP 权重公开，公开原厂仓库的标准 inference 分支源码中未核实原训练入口。 [报告 §2.2](https://arxiv.org/html/2412.19437v2#S2.SS2) · [官方仓库](https://github.com/deepseek-ai/DeepSeek-V3) · [训练权重说明](https://huggingface.co/deepseek-ai/DeepSeek-V3) | 直接机制先例。复用数学与因果顺序。本地继续使用 MatterGPT SDPA、GELU/残差和本地权重。 |
| Cai 等，Medusa，ICML 2024 | 多个独立 token draft heads，树形验证；仓库有 head/联合训练及可下载草稿权重。 [论文](https://arxiv.org/abs/2401.10774) · [官方实现](https://github.com/FasterDecoding/Medusa) | 与 P45 同属独立未来头。本轮 H2 在训练后关闭，采样目标是结构产出。 |
| Zankner 等，Hydra，COLM 2024 | draft heads 显式看之前的草稿 token，Hydra++ 有训练入口、Vicuna 系列权重。 [论文](https://arxiv.org/abs/2402.05109) · [官方实现与训练命令](https://github.com/zankner/Hydra#training) | 有直接的顺序依赖先例，但用于草稿命中和吞吐。P49 的真实前词在训练中改写主干监督。 |
| Li、Wei、Zhang、Zhang，EAGLE-3，NeurIPS 2025 | 多层特征融合、训练时模拟自回归草稿、直接 token 预测。训练代码和草稿权重公开。 [论文](https://arxiv.org/abs/2503.01840) · [官方训练与权重](https://github.com/SafeAILab/EAGLE) | 草稿误差传播与 H1-only 的生成训练验证是不同任务。 |
| Aynetdinov、Akbik，ACL 2025 | 预训练中调节活跃未来预测头数及顺序。论文正文和附录已核查，独立可加载权重与训练仓库未核实。 [论文 §2.2](https://aclanthology.org/2025.acl-long.1243/) | 接近 P48 的阶段调度问题。P49 固定 K=2 和权重，变更辅助输入。 |
| Samragh、Kundu、Harrison、Nishu、Naik、Koch、Farajtabar，2025 预印本 | 掩码未来位置、门控 LoRA、轻量采样器和一致性项。独立训练仓库、权重和正式发表状态未核实。 [论文](https://arxiv.org/abs/2507.11851) | 联合未来预测与候选选择有先例。P49 一步真值条件，部署只留 H1。 |
| Zuhri、Fuadi、Aji，ICML 2026 | 只建模未来词的出现先后，作者提供训练分支。完整实验权重未核实。 [论文](https://proceedings.mlr.press/v306/zuhri26a.html) · [代码](https://github.com/zaydzuhri/token-order-prediction) · [训练源码](https://github.com/zaydzuhri/flame/tree/token-order-prediction) | 包含标准与 DeepSeek 类监督的比较语境。P49 保持逐目标交叉熵。 |
| Mahajan、Goyal、Idrissi、Pezeshki、Mitliagkas、Lopez-Paz、Ahuja，ICLR 2026 | 以手工或学习的未来摘要作辅助目标，改变后续监督单位。完整复现资产未核实。 [论文](https://openreview.net/pdf?id=aeYIFVn4vb) | 事件级监督的相关先例。当前实验严格使用词元目标。 |
| Cui、Shi、He、Pan、Liu 等，AdaMTP，2026 预印本 | 以熵边界按 token 选择可预测深度，掩蔽跨段监督。训练资产及正式发表状态未核实。 [论文](https://arxiv.org/abs/2608.00434) | 对照 P47/EA1 的目标掩蔽语境。P49 固定 H2 标签与位置，仅改变教师输入。 |
| Chen、Wang、Deng、Liu、Chen、Zhang、Wang、Xiao，MatterGPT，2024 预印本 | SLICES 条件自回归模型，代码及本任务使用的经过历史鉴定的权重可得。 [论文](https://arxiv.org/abs/2408.07608) · [作者代码](https://github.com/xiaohang007/SLICES/tree/main/MatterGPT) | 核查固体逆向设计的直接底座。SMILES 方向检索到的 cMolGPT 等使用普通精确单步监督，不能当成 SLICES Sequential MTP 已有验证。 [cMolGPT 方法](https://pmc.ncbi.nlm.nih.gov/articles/PMC10254772/) |

## 源码级交叉验证

1. [DeepSeek 官方 `inference/model.py` 的 `Transformer`](https://github.com/deepseek-ai/DeepSeek-V3/blob/main/inference/model.py#L686) 实现发布模型的主推理路径。不能把该文件当成训练版 MTP 来源，也不把外部 PR 当作所发布实现。原厂训练的实际 dropout、张量并行规约和精确初始化路径未独立认证。
2. [Megatron-LM `multi_token_prediction.py`](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/transformer/multi_token_prediction.py) 的 `roll_tensor`、目标 loss mask 与移位 `input_ids` 实现分离了“读到的前词”和“预测的后一词”。第 1748–1811 行附近处理移位输入/掩码，第 1283–1338 行附近移动标签和监督掩码。其训练实现作为交叉参考，P49 不引入并行框架。
3. [vLLM `deepseek_mtp.py` 的 `DeepSeekMultiTokenPredictorLayer.forward`](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/deepseek_mtp.py#L99) 有 `enorm`、`hnorm`、`eh_proj`、`mtp_block`、残差和共享读取层。该代码核实推理架构，真正的训练 target 依据技术报告与 Megatron。拼接顺序可以用投影列置换等价，P49 是重新初始化的局部实现。
4. [Hydra](https://github.com/zankner/Hydra)、[Medusa](https://github.com/FasterDecoding/Medusa)、[EAGLE](https://github.com/SafeAILab/EAGLE)、[TOP 训练分支](https://github.com/zaydzuhri/flame/tree/token-order-prediction) 的公开入口用于核实代码、复现资产及区分预测依赖。没有从这些仓库引入权重或新依赖。

以上近邻排除把 teacher-conditioned MTP 称为首次提出。证据最多支持新任务的迁移，以及经强对照确认的结构依赖效果。未来真正的事件机制留待本轮结构与生成证据支持后另行研究。
