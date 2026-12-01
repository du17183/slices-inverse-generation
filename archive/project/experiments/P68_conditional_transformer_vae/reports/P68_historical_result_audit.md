# 历史依据与本轮口径

| 冻结阶段 | 核对结果与对 P68 的影响 |
| --- | --- |
| P30 | C0 101/300、C2 244/300 合理结构。几何距离 0.4512→0.3508。P68 保留 C0 辅助和 C2 主要分析。[生成结果](../../P30_constrained_curriculum/reports/P30_C0_C2_generation_results.md) |
| P43 | 事件由声明、U/V 和平移组成，多 Token 预测和结构事件分开核查。复用事件解析器拆 Logit JS。[判定](../../P43_structured_sequence_research/reports/P43_decision.md) |
| P46／P48 | 固定 K2 和 W3 权重作为外部参考，P68 不训练这两臂。[P46](../../P46_mtp_k2_replication/reports/P46_decision.md) · [P48](../../P48_mtp_auxiliary_task_optimization/reports/P48_decision.md) |
| P63／P64 | Frozen 和 Frozen T1.08 是强生成参考。P63 文件报告 EML 复验与对部署基准的差距，P64 关注微调退化。旧队列与 P68 不做配对混算。[P63](../../P63_eml_multiseed_mechanism_attribution/reports/P63_final_decision.md) · [P64](../../P64_distribution_preserving_finetuning/) |
| P65 | P0 队列绝对误差、组成捷径和参考库覆盖的限制；同组成结构需要自己做匹配。复用 1,903 已知监督集及其与外部 21,680 集的并集。[外部性能](../../P65_evaluation_reliability_audit/reports/P65_P0_holdout_performance.md) · [库定义](../../P65_evaluation_reliability_audit/reports/P65_novelty_definition_audit.md) |
| P66 | TLS 对 BFS 库外合理唯一请求差 2.47 pp，种子区间跨零，正式 STOP。[判定](../../P66_tls_multiseed_replication/reports/P66_final_decision.md) |
| P67 | 对简单 Degree 的节点引用代价无增益，图等价也未保证 CIF 几何等价。CPU 门 STOP，0 GPU·h。[判定](../../P67_node_reference_aware_serialization/reports/P67_final_decision.md) |

冻结数据范围沿用 P66，1,903 个已知监督结构包括 P68 可用的 1,847，不代表上游未知训练集的全覆盖。原序训练输入和周期等价的结构端点各自存证。数学诊断分别记录 STEP0 和 STEP2000，避免把 C2 筛选和已有预训练收益归因于潜变量。
