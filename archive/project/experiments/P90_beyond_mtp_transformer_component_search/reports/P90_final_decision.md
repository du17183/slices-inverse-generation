# P90 第一阶段 · PILOT STOP

共 52 篇在窗口内核实正文，训练 19 个组件及 MLE/K2 两对照。正式 C2 6,900 个逻辑请求和 6,900 个实际请求。Seed 9001，持卡 **2.73053 GPU·h**。所有结论限于当前快照与形成能代理。FIRE 的正式 ALIGNN 为 55.33%，相对 MLE +2.33 [-1.17, +5.83] pp，相对 K2 +1.33 [-2.45, +4.88] pp。

- 原始模型现代工程项是因果 SDPA、增量 KV 和 Pre-LN。两独立 8 层流仍用传统有偏置多头、GELU 和学习式绝对位置。输入输出矩阵不绑定。参数、激活和来源见架构审计。
- Attention 的候选从 Q/K 温度、跨头混合到 sigmoid。位置组提供了远端点的固定留出准确率。MoE 路由利用率及可见 Token 角色表用于区分路由偏好和跨 Seed 专长。Normalization 的收敛、层间尺度和生成指标分别报告。动态深度以实际延迟、训练时钟和容量证据判定。Embedding/Output 保留真实词表规模、低频表现和迁移差异。
- 只提高 NLL 组为 QKNorm、TalkingHeads、SwiGLU、GEGLU、SwitchMoE、FineSharedMoE、NormFormer、SandwichLN、ALiBi、RoPE。C0/C2 用同请求首 100 条的独立口径，差上差见排名。合理率、唯一性、E2/E3、两代理与 K2 不合并成未经预写的总分。
- P90 第一阶段推荐 **无**。组件归因与 2×2 组合仍待独立复验。没有动用第二阶段额度。没有执行 FixedCoverage 与架构组合。
- 论文第二创新点尚未确认。若候选获得后续授权，应在三新 Seed 上先复验固定组件和对应强基线，再以结构引用、因果路由或可验证的层计算缺陷定义专用机制。

[23 项问答](P90_questions.md) · [解码对照](P90_C0_C2.md) · [持卡账本](P90_resource_receipt.md) · [架构](P90_original_mattergpt_architecture_audit.md) · [文献](P90_literature_catalog.md) · [正式结果](P90_generation_results.md) · [等预算](P90_equal_budget_results.md) · [排序](P90_candidate_ranking.md) · [组合](P90_combination_recommendation.md) · [完整 CSV](P90_experiment_summary.csv)。
