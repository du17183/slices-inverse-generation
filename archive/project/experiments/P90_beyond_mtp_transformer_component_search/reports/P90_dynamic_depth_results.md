# Dynamic Depth

| 方法 | CPU 合同 | 初始差 | 步 | ALIGNN% | 初判 | 本地机制 | 迁移边界 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CausalMoD | PASS | 2.95070 | 1500 | 48.33 | STOP | 每个流第6/8块按当前前缀门决定参加，未选择跳过QKV/FFN并不做有效键 | 阈值非序列topk；缓存与部分attention仍密集；非函数保持 |
| RecurrentDepth | PASS | 0.00000 | 1500 | 49.00 | STOP | 末块权重共享重复一次，独立递归槽缓存，第二次残差从零进入 | 较浅的固定递归对照；原UT与ACT广义版本不在此复刻 |

| 方法 | 验证 Token准确% | 远端点准确% | 低频准确% | C2 合法质量 | Attention 实测摘要 | 路由观测层 | 原始诊断 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MLE | 70.944 | 68.761 | 62.609 | 0.9986 | {} | 0 | MLE.json |
| CausalMoD | 70.298 | 68.214 | 63.130 | 0.9986 | {} | 4 | CausalMoD.json |
| RecurrentDepth | 70.849 | 67.901 | 63.304 | 0.9981 | {} | 0 | RecurrentDepth.json |

按标签组对齐的激活、Q/K 范数、Sink、位置段、可见角色的专家利用率和实际训练梯度保存在逐臂回执。未度量字段不填估算。

[机制回执](../manifests/P90_mechanism_manifest.json) · [逐臂诊断](../manifests/diagnostics/) · [更新日志](../training/)
