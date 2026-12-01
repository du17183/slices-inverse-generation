# P33｜与通用约束投机解码的边界

| 组件 | 已有先例 | P33 增量 |
|---|---|---|
| 多位置验证与正部残差修正 | Leviathan、Chen 及 vLLM 标准 sampler | 应用于冻结的 C2 局部分布，修正公式沿用 |
| 逐位置动态合法 mask | XGrammar 草稿链与树遍历，vLLM 结构化 mask | 复用 C2 在每个已观测前缀计算节点引用和闭合预算 |
| 分支状态和回滚 | XGrammar fork/rollback、投机引擎的 KV 提交 | 双流 MatterGPT 与 SLICES 状态的专用适配，完成实际回滚审计 |
| N-gram / lookup | 通用引擎已有 prompt lookup | 使用 SLICES 真实训练集频数与短前缀表，和通用 n-gram 属同一机制 |
| 结构条件 Draft | 基于状态或特征的草稿机制已有 EAGLE 等先例 | D1 用覆盖率、边计数、部分端点与元素分桶，未见超过同一 D0 草稿 |
| 草稿深度动态选择 | SGLang 已按批规模与接受长度调节 | 本轮 K 固定。结构条件深度仍是未验证设想 |
| 精确目标条件 | 局部 grammar mask 投机与全局合法条件分布已被区分 | 明确只保持既定局部 C2 法则。未声称解决全局条件化 |

【由数据推断】增量节点端点、覆盖预算与原压缩状态本身来自 P30。要成为独立算法贡献，需要新增 SLICES 状态对提议或验证成本的改进，并在同一 C2、固定线程数及同样 EOS 口径下展示收益。本轮证据可支持工程实现和负结果。 [原方法及接口](P33_speculative_source_audit.md) · [P30 旧机制去重](../../P30_constrained_curriculum/reports/P30_decoding_novelty_analysis.md) · [全局合法法则的区别](https://arxiv.org/abs/2605.07698)
