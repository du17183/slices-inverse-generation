# Normalization/Residual

| 方法 | CPU 合同 | 初始差 | 步 | ALIGNN% | 初判 | 本地机制 | 迁移边界 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| NormFormer | PASS | 0.00000 | 1500 | 53.67 | PREDICTION IMPROVEMENT ONLY | 逐头scaling、注意力后LN及FFN中间激活LN，单位或零混合迁移 | 归一化作用点参照原文，迁移使用新增混合标量 |
| SandwichLN | PASS | 0.00000 | 2000 | 54.00 | PREDICTION IMPROVEMENT ONLY | 注意力与FFN末端同时加LN，原Pre-LN保持，identity blend | 无NormFormer的头缩放与中间隐藏LN |
| LayerScale | PASS | 0.00000 | 1500 | 54.33 | STOP | 逐通道注意力与FFN残差缩放，单位初始化 | 迁移沿用原深度，非视觉深网的小尺度初始化 |

| 方法 | 验证 Token准确% | 远端点准确% | 低频准确% | C2 合法质量 | Attention 实测摘要 | 路由观测层 | 原始诊断 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MLE | 70.944 | 68.761 | 62.609 | 0.9986 | {"entropy": 3.147929470986128, "condition_mass": 0.03456578403711319, "normalized_head_similarity": 0.5539024854078889} | 0 | MLE.json |
| NormFormer | 71.055 | 68.814 | 62.783 | 0.9986 | {"entropy": 3.147551614791155, "condition_mass": 0.03451325974310748, "normalized_head_similarity": 0.5548171405680478} | 0 | NormFormer.json |
| SandwichLN | 72.135 | 69.648 | 65.217 | 0.9988 | {"entropy": 3.148377824574709, "condition_mass": 0.03459557192400098, "normalized_head_similarity": 0.5524880425073206} | 0 | SandwichLN.json |
| LayerScale | 70.949 | 68.892 | 62.609 | 0.9986 | {"entropy": 3.147661428898573, "condition_mass": 0.03454931761370972, "normalized_head_similarity": 0.5538696702569723} | 0 | LayerScale.json |

按标签组对齐的激活、Q/K 范数、Sink、位置段、可见角色的专家利用率和实际训练梯度保存在逐臂回执。未度量字段不填估算。

[机制回执](../manifests/P90_mechanism_manifest.json) · [逐臂诊断](../manifests/diagnostics/) · [更新日志](../training/)
