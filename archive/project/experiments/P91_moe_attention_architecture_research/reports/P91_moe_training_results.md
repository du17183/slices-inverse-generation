# FFN/MoE

| 方法 | CPU 合同 | 初始差 | 步 | ALIGNN% | 初判 | 本地机制 | 迁移边界 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| DenseExperts | PASS | 0.00000 | 1500 | 46.00 | CONTROL | P90 相同函数与专家容量，Seed 9101 同队列重测 | 每修改层四个专家全激活 |
| DenseWide | PASS | 0.00000 | 2000 | 48.00 | CONTROL | 4x FFN 更宽的隐层，固定混合，输出零和扰动 保持函数 | 和 DenseExperts 参数差 7168，略低约 0.0112% |
| SwitchMass | PASS | 0.00000 | 2000 | 47.33 | PREDICTION IMPROVEMENT ONLY | 实际 top-1 概率对固定迁移概率取比，四专家，逐 token 独立 | 未实现跨样本竞争容量；比率限幅，固定路由计算单计 |
| SharedResidual | PASS | 0.00000 | 2000 | 45.33 | PREDICTION IMPROVEMENT ONLY | 共享非条件半宽，四个候选半宽路由专家每 token 取一 | 与 P90 两组 quarter-expert 不同；同时改变分割与共享，需要部件干预 |
| CausalSoft | PASS | 0.00000 | 1500 | 43.00 | PREDICTION IMPROVEMENT ONLY | 每专家一个按因果前缀累积的槽，使用原 FFN 为起点学习软混合 | 原 SoftMoE 必须读整段；因果适配附加计算与状态 |

| 方法 | 验证 Token准确% | 远端点准确% | 低频准确% | C2 合法质量 | Attention 实测摘要 | 路由观测层 | 原始诊断 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MLE | 70.663 | 66.240 | 63.951 | 0.9959 | {} | 0 | MLE.json |
| DenseExperts | 70.721 | 66.316 | 63.432 | 0.9958 | {} | 0 | DenseExperts.json |
| DenseWide | 71.754 | 67.369 | 62.912 | 0.9965 | {} | 0 | DenseWide.json |
| SwitchMass | 71.812 | 67.218 | 63.432 | 0.9959 | {} | 2 | SwitchMass.json |
| SharedResidual | 71.806 | 67.444 | 63.432 | 0.9968 | {} | 2 | SharedResidual.json |
| CausalSoft | 70.684 | 66.316 | 63.778 | 0.9958 | {} | 2 | CausalSoft.json |

按标签组对齐的激活、Q/K 范数、Sink、位置段、可见角色的专家利用率和实际训练梯度保存在逐臂回执。未度量字段不填估算。

[机制回执](../manifests/P91_mechanism_manifest.json) · [逐臂诊断](../manifests/diagnostics/) · [更新日志](../training/)
