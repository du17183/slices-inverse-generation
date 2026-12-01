# WiSE-FT 实现合同

θₐ=θ₀+α(θFT−θ₀)，每个共享 FP32 张量用 torch.lerp。α=0 和 1 返回对应端张量的精确副本。每个源 SHA、所有参数名称、形状、dtype、非浮点缓冲区和共享存储逐一校验。冻结结构无共享存储组，LM head 与输入 token embedding 未绑定。推理模块保持原模型。K2 的 `extra.0.*` 在严格包装器加载后剥离，主干与输出层完全复用。

融合模型可由生成任务中 `checkpoint`、`coeff`、`identity` 字段和封存的代码确定重建。快照未重新训练，公式本身没有推理额外前向。单次合并和加载计入持卡。基准的六个源模型各通过两个 FP32 logits 端点对照，最大差均为零。这里复现的是成熟算法核心机制。

[源码](../src/weights64.py) · [检查点](../manifests/checkpoints.json) · [冒烟](../metrics/benchmark.json)
