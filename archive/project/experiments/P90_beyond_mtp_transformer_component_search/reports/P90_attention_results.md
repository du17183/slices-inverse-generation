# Attention

| 方法 | CPU 合同 | 初始差 | 步 | ALIGNN% | 初判 | 本地机制 | 迁移边界 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| QKNorm | PASS | 0.00000 | 1500 | 52.67 | PREDICTION IMPROVEMENT ONLY | 逐头 L2 Q/K 与正可学温度；以冻结点积路径为初始化，归一化分支从零混合 | 完整原生转换在混合系数为1时；首门必须检验温度能学习 |
| TalkingHeads | PASS | 0.00000 | 2000 | 41.33 | PREDICTION IMPROVEMENT ONLY | 双流两末层，softmax前后各有8×8独立头混合，单位初始化 | 固定8头；显式矩阵实现影响内核 |
| Sigmoid | PASS | 0.00000 | 1500 | 53.33 | STOP | 双流两末层，因果长度log偏置的sigmoid分支，从原softmax输出平滑注入 | 迁移混合版本，未用论文FlashSigmoid |

| 方法 | 验证 Token准确% | 远端点准确% | 低频准确% | C2 合法质量 | Attention 实测摘要 | 路由观测层 | 原始诊断 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MLE | 70.944 | 68.761 | 62.609 | 0.9986 | {"entropy": 3.147929470986128, "condition_mass": 0.03456578403711319, "normalized_head_similarity": 0.5539024854078889} | 0 | MLE.json |
| QKNorm | 70.960 | 68.892 | 62.435 | 0.9986 | {"entropy": 3.143106795847416, "condition_mass": 0.03451836603926495, "normalized_head_similarity": 0.5529222432523966} | 0 | QKNorm.json |
| TalkingHeads | 72.272 | 70.091 | 66.087 | 0.9986 | {"entropy": 3.154908638447523, "condition_mass": 0.034150991064962, "normalized_head_similarity": 0.5582000217400491} | 0 | TalkingHeads.json |
| Sigmoid | 71.055 | 68.996 | 64.000 | 0.9984 | {"entropy": 3.1564570404589176, "condition_mass": 0.034173082472989336, "normalized_head_similarity": 0.5610672631300986} | 0 | Sigmoid.json |

按标签组对齐的激活、Q/K 范数、Sink、位置段、可见角色的专家利用率和实际训练梯度保存在逐臂回执。未度量字段不填估算。

[机制回执](../manifests/P90_mechanism_manifest.json) · [逐臂诊断](../manifests/diagnostics/) · [更新日志](../training/)
