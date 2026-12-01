# 文献与机制复现

| 方法 | 机制与本轮关系 |
|---|---|
| WiSE-FT | 作者源码 src/wise_ft.py 的 `_merge` 在 fishers 缺省时对同名参数做 (1−α)θ₀+αθFT。源码另有 Fisher 分支。P64 使用前一分支的机制，以 FP32 lerp 实现同一仿射式，直接继承 SLICES 生成器。原论文同时比较 ImageNet 域内性能及分布偏移，P64 比较固定条件的代理命中与结构产出。 |
| L2-SP | 微调目标包含 λ‖θ−θ₀‖²。普通 L2 权重衰减将参数推向零，L2-SP 的中心是预训练参数。两者作用于优化轨迹。插值发生在训练后，通常和较早的梯度路径不同。 |
| 预训练数据注入 | 在继续训练时混入预训练数据以抑制遗忘，并研究混合比例的尺度规律。当前无法认证完整历史预训练库，P64 复用权重与既有验证序列。 |
| Learning without Forgetting / KL | 用旧任务预测约束学习后的输出。P64 的固定前缀 KL 是诊断量。 |
| Fisher merging | 按参数置信度加权；本文标准 WiSE-FT 保持标量线性权重。 |
| Task Arithmetic | 以差向量修改模型，单一向量的缩放包含 P64 的全局融合。 |
| AdaMerging | 已有按层自适应模型合并，利用未标记任务样本的熵调整系数。P64 只考虑两个实际参数功能组，结论依赖模块恢复和范数匹配实验。 |
| LoRA | 固定预训练权重，训练低秩增量。P64 无优化器更新，只基于已有的完整参数快照。 |

查阅日期 2026-11-26。WiSE-FT 的 CVF HTML 返回 403，使用同作者 arXiv v3 和公开源码核查机制。视觉模型权重及论文全量性能未重跑。

[WiSE-FT 论文](https://arxiv.org/abs/2109.01903v3) · [官方实现](https://github.com/mlfoundations/wise-ft/blob/master/src/wise_ft.py#L14-L18) · [L2-SP](https://proceedings.mlr.press/v80/li18a/li18a.pdf) · [Replay](https://machinelearning.apple.com/research/scaling-laws) · [LwF](https://arxiv.org/abs/1606.09282) · [Fisher merging](https://arxiv.org/abs/2111.09832) · [Task Arithmetic](https://arxiv.org/abs/2212.04089) · [AdaMerging](https://arxiv.org/abs/2310.02575) · [LoRA](https://arxiv.org/abs/2106.09685)
