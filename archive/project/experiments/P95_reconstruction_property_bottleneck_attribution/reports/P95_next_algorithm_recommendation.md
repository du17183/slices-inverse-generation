# P96 候选准入 · 仅后端工程方向

| 方向 | 定位证据 | 独立机制条件 | 计划资源 | 决策 |
| --- | --- | --- | --- | --- |
| Reconstruction-Aware Generation | 冻结样本失败标签含 194 个可复现的旧矩阵错误 | 只有修复后跨后端/独立几何一致的失败可用作监督 | 本轮 0 GPU·h，后续训练未估定 | HOLD |
| Property-Conditioned Transformer | 已有条件注入及 P82 干预正向；P93 仅固定目标 | 可观测因果瓶颈及独立评价链缺失 | 本轮 0 GPU·h，不申请 | INCONCLUSIVE |
| Structure-Property Joint Representation | PRA 沿用条件投影，完整融合 logits/Hidden 缺失 | 现有记录无法隔离联合表示收益 | 本轮 0 GPU·h，不申请 | HOLD |
| Backend Engineering | 断连尺寸错误同签名，缺基返回值被后续使用 | 按分量求解与参数族合同，显式检查返回值；工程正确性 | 0 GPU·h，建议首次 48 历史输入×2，6 CPU worker | GO 只准备单独工程验证 |
| 新结构化 Transformer 搜索 | PRA 结构收益真实，后端混杂与真实属性未闭合 | 保留 C2/K2 统一工具，先隔离评价基线 | 0 GPU·h，未放行新队列 | HOLD |

【由数据推断】只推荐 Backend Engineering。重构感知训练需要由后端谱系之外的可靠标签，条件 Transformer 需要同前缀逐层证据与多目标自由生成的独立模式。在补齐这些前置前，当前证据无法给出改变架构能提高生成质量的可检验单独预测。先修确定性错误，再测条件生成，不自动开启实验。

[后端工程门](P95_reconstruction_backend_recommendation.md)
