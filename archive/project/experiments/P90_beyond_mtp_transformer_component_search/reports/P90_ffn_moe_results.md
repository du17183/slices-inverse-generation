# FFN/MoE

| 方法 | CPU 合同 | 初始差 | 步 | ALIGNN% | 初判 | 本地机制 | 迁移边界 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SwiGLU | PASS | 0.00000 | 1500 | 55.00 | PREDICTION IMPROVEMENT ONLY | 双流两末层；独立值门初始化恒1，GELU→SiLU可学插值 | 宽度继承原FFN，非原论文等参数缩窄 |
| GEGLU | PASS | 0.00000 | 2000 | 48.33 | PREDICTION IMPROVEMENT ONLY | 双流两末层；GELU独立值门初始化恒1 | 宽度未按2/3缩减，单独记参数 |
| SwitchMoE | PASS | 0.00000 | 1500 | 52.67 | PREDICTION IMPROVEMENT ONLY | 两个末块各4专家；top1、无跨token容量丢弃、直通概率权重、原FFN逐专家复制 | 路由无论文的固定容量；DenseExperts对照总参相同 |
| FineSharedMoE | PASS | 0.00000 | 2000 | 52.33 | PREDICTION IMPROVEMENT ONLY | 一个共享FFN切片加两个分组top1；每组两路；保持激活宽度和原起点 | 分组而非全局top2；两个末块 |
| DenseExperts | PASS | 0.00000 | 1500 | 56.33 | CONTROL | 与Switch总参一致，四FFN连续softmax加权全部激活 | 计算上限对照，不能等激活算量 |

| 方法 | 验证 Token准确% | 远端点准确% | 低频准确% | C2 合法质量 | Attention 实测摘要 | 路由观测层 | 原始诊断 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MLE | 70.944 | 68.761 | 62.609 | 0.9986 | {} | 0 | MLE.json |
| SwiGLU | 71.097 | 68.970 | 62.609 | 0.9987 | {} | 0 | SwiGLU.json |
| GEGLU | 72.299 | 70.404 | 65.217 | 0.9989 | {} | 0 | GEGLU.json |
| SwitchMoE | 71.013 | 68.527 | 62.261 | 0.9987 | {} | 2 | SwitchMoE.json |
| FineSharedMoE | 72.008 | 69.413 | 65.391 | 0.9988 | {} | 2 | FineSharedMoE.json |
| DenseExperts | 70.854 | 68.605 | 62.783 | 0.9986 | {} | 0 | DenseExperts.json |

按标签组对齐的激活、Q/K 范数、Sink、位置段、可见角色的专家利用率和实际训练梯度保存在逐臂回执。未度量字段不填估算。

[机制回执](../manifests/P90_mechanism_manifest.json) · [逐臂诊断](../manifests/diagnostics/) · [更新日志](../training/)
