# 与历史 MTP 路线的机制边界

- P47 的约束感知 MTP 改动了辅助目标与 C0/C2 下训练约束的结合，当前 STOP。P88 的四个控制保留目标 CE、Aux Head 和有效标签总量，控制变量为每个未来跨度保留哪些真值标签。 [P47 裁决](../../P47_constraint_aware_mtp/reports/P47_decision.md)
- P49 的 Sequential MTP 改动未来预测的条件依赖和执行路径。P50 研究不同未来预测监督形式、梯度和等时预算。P88 的四个匹配控制使用统一的 AdaMTP 并行未来头。 [P49 实现](../../P49_sequential_mtp/reports/P49_architecture_implementation.md) · [P50 裁决](../../P50_mtp_future_supervision_research/reports/P50_final_decision.md)
- P53/P54 从前缀预测未来图关系的多重集，受可对齐真实前缀覆盖率约束。P88 仍预测原序列 Token，局部边事件只定义哪些原有标签被采样。在本地 SLICES 表示上分组，未要求规范化跨图表同构。 [P53 裁决](../../P53_periodic_graph_relation_prediction/reports/P53_decision.md) · [P54 裁决](../../P54_incremental_periodic_relation/reports/P54_decision.md)
- P55 控制角色与难度后缺乏支持高约束压力位置获得特异 H2 迁移的证据。P88 显式匹配跨度与目标角色，用自由生成检验掩码机制，不套用 P55 的约束压力变量。A6 仍与前缀分配思想相邻，是否具备实质增量取决于 A6 对 A5 等匹配比较。 [P55 裁决](../../P55_constraint_triggered_mtp/reports/P55_decision.md)
- P83 的标准 K2 等预算主终点相对 MLE 为 +0.33 pp，训练 Seed 级 95% CI [−28.46, +29.13]。P87 独立选步下 K2 是更强点估计对照。P88 将冻结 K2 作为有意义的基准，不修改历史裁决。 [P83 裁决](../../P83_k2_equal_budget_independent_validation/reports/P83_final_decision.md) · [P87 复验](../../P87_positive_transformer_candidate_replication/reports/P87_three_seed_results.md)
