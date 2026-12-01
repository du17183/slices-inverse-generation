# Embedding/Output

| 方法 | CPU 合同 | 初始差 | 步 | ALIGNN% | 初判 | 本地机制 | 迁移边界 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FactorEmb | PASS | 5.96477 | 1500 | 48.33 | STOP | 原183×512 token表截断SVD至rank64，替代为代码表加线性矩阵 | 非函数保持；只改输入，不迁移ALBERT预训练 |
| TieHead | PASS | 0.00000 | 1500 | 50.33 | STOP | 无偏置输出从冻结 untied 路径逐步混合输入词表权重 | 局部部分绑定，保留原矩阵参数 |

| 方法 | 验证 Token准确% | 远端点准确% | 低频准确% | C2 合法质量 | Attention 实测摘要 | 路由观测层 | 原始诊断 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MLE | 70.944 | 68.761 | 62.609 | 0.9986 | {} | 0 | MLE.json |
| FactorEmb | 70.330 | 67.797 | 60.696 | 0.9983 | {} | 0 | FactorEmb.json |
| TieHead | 70.886 | 68.709 | 62.609 | 0.9987 | {} | 0 | TieHead.json |

按标签组对齐的激活、Q/K 范数、Sink、位置段、可见角色的专家利用率和实际训练梯度保存在逐臂回执。未度量字段不填估算。

[机制回执](../manifests/P90_mechanism_manifest.json) · [逐臂诊断](../manifests/diagnostics/) · [更新日志](../training/)
