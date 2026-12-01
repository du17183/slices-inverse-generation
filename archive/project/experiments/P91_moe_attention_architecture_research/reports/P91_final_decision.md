# P91 第一阶段 · PILOT STOP

共 16 篇在窗口内核实正文，训练 7 个组件及 MLE/K2 两对照。正式 C2 3,300 个逻辑请求和 3,300 个实际请求。Seed 9101，持卡 **1.21194 GPU·h**。所有结论限于当前快照与形成能代理。TalkPostLate 的正式 ALIGNN 为 49.00%，相对 MLE +2.33 [-0.92, +5.08] pp，相对 K2 -7.67 [-11.80, -3.47] pp。

- 原始模型现代工程项是因果 SDPA、增量 KV 和 Pre-LN。两独立 8 层流仍用传统有偏置多头、GELU 和学习式绝对位置。输入输出矩阵不绑定。参数、激活和来源见架构审计。
- Attention 比较末层 Q/K 归一化和 softmax 后混合。MoE 将激活宽度、总参数和实测耗时分开。专家利用率与可见 Token 角色共同描述单 Seed 的分工。
- 只提高 NLL 组为 SwitchMass、SharedResidual、CausalSoft、QKNormLate、TalkPostLate。C0/C2 用同请求首 100 条的独立口径，差上差见排名。合理率、唯一性、E2/E3、两代理与 K2 不合并成未经预写的总分。
- P91 第一阶段推荐 **无**。组件归因与 2×2 组合仍待独立复验。没有动用第二阶段额度。没有执行 FixedCoverage 与架构组合。
- 论文第二创新点尚未确认。若筛选给出合格候选，按封存的后续阶段合同在三新 Seed 上先复验固定组件和对应强基线，再以结构引用、因果路由或可验证的层计算缺陷定义专用机制。

[20 项问答](P91_questions.md) · [解码对照](P91_C0_C2.md) · [持卡账本](P91_resource_receipt.md) · [架构](P91_mattergpt_architecture_audit.md) · [文献](P91_moe_literature_and_implementation.md) · [正式结果](P91_generation_results.md) · [等预算](P91_equal_budget_results.md) · [排序](P91_candidate_ranking.md) · [组合](P91_combination_preregister.md) · [完整 CSV](P91_experiment_summary.csv)。
