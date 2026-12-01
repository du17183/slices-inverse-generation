# Attention

| 方法 | CPU 合同 | 初始差 | 步 | ALIGNN% | 初判 | 本地机制 | 迁移边界 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| QKNormLate | PASS | 0.00000 | 1500 | 44.67 | PREDICTION IMPROVEMENT ONLY | 两流每流末两层逐头 L2 与正温度，零混合起点 | P90 全 16 层已测试，本轮隔离是否晚层才有用 |
| TalkPostLate | PASS | 0.00000 | 2000 | 49.00 | PREDICTION IMPROVEMENT ONLY | 两流末两层只含 softmax 后可训练混合，单位起点 | 删去 P90 softmax 前混合，预注册为后混合单独贡献 |

| 方法 | 验证 Token准确% | 远端点准确% | 低频准确% | C2 合法质量 | Attention 实测摘要 | 路由观测层 | 原始诊断 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MLE | 70.663 | 66.240 | 63.951 | 0.9959 | {"entropy": 3.1491076722741127, "condition_mass": 0.03470500765251927, "normalized_head_similarity": 0.5598766556940973} | 0 | MLE.json |
| QKNormLate | 70.658 | 66.215 | 63.951 | 0.9960 | {"entropy": 3.147412706166506, "condition_mass": 0.034690634231083095, "normalized_head_similarity": 0.5595433069393039} | 0 | QKNormLate.json |
| TalkPostLate | 71.617 | 67.971 | 63.605 | 0.9950 | {"entropy": 3.1306242123246193, "condition_mass": 0.034464956348529086, "normalized_head_similarity": 0.5543573996983469} | 0 | TalkPostLate.json |

按标签组对齐的激活、Q/K 范数、Sink、位置段、可见角色的专家利用率和实际训练梯度保存在逐臂回执。未度量字段不填估算。

[机制回执](../manifests/P91_mechanism_manifest.json) · [逐臂诊断](../manifests/diagnostics/) · [更新日志](../training/)
