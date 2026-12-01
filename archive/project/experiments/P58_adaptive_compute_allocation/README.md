# P58 · 面向结构化生成的自适应计算分配

**STOP，P59 未放行。** compute-2 CPU 离线实验完成，**0 GPU·h**。历史能够支持固定生成池的 CPU 排队及 128 个 C2 Prefix 的两抽诊断。逐候选 GPU active-time 无记录，无法识别固定 GPU 时间下的闭环收益。

P56 的归档表全部核对。半数 CPU 重构预算下复杂排序比 FIFO 多 288 个，但相对简单排序只有 +1，旧 95% CI [−14,+18]。本轮留出 P46 C2 CPU 诊断 B5/B3 为 185/185。P39 按后缀位置计费 12/11，bootstrap 条件区间 [−3,+4] 个，按 CPU 重构服务计费 26/32。两者都不能外推 GPU 效率。

【已直接核查】24 项交付、4,024 条可追溯记录、320 个 CPU 诊断格子、P56 144 个复核格子。新数据、现有结构匹配测试、异常日志及 SHA 归档本目录。[结论](reports/P58_decision.md) · [固定预算主终点状态](data/main_comparisons.csv) · [输入 SHA256](manifests/inputs_and_feedback_sha256.csv) · [输出 SHA256](SHA256SUMS)

## 交付文件

- [P58_P56_budget_reaudit.md](reports/P58_P56_budget_reaudit.md)
- [P58_P59_execution_plan.md](reports/P58_P59_execution_plan.md)
- [P58_adaptive_allocation_candidates.md](reports/P58_adaptive_allocation_candidates.md)
- [P58_anytime_generation_analysis.md](reports/P58_anytime_generation_analysis.md)
- [P58_budget_policy_comparison.md](reports/P58_budget_policy_comparison.md)
- [P58_budget_quality_curves.md](reports/P58_budget_quality_curves.md)
- [P58_budget_replay_statistics.csv](reports/P58_budget_replay_statistics.csv)
- [P58_compute_budget_model.md](reports/P58_compute_budget_model.md)
- [P58_decision.md](reports/P58_decision.md)
- [P58_experiment_summary.csv](reports/P58_experiment_summary.csv)
- [P58_generation_trace_manifest.md](reports/P58_generation_trace_manifest.md)
- [P58_historical_mechanism_audit.md](reports/P58_historical_mechanism_audit.md)
- [P58_historical_replay.md](reports/P58_historical_replay.md)
- [P58_joint_budget_allocation.md](reports/P58_joint_budget_allocation.md)
- [P58_literature_audit.md](reports/P58_literature_audit.md)
- [P58_marginal_utility_definition.md](reports/P58_marginal_utility_definition.md)
- [P58_mechanism_novelty_matrix.md](reports/P58_mechanism_novelty_matrix.md)
- [P58_novelty_audit.md](reports/P58_novelty_audit.md)
- [P58_pipeline_cost_attribution.md](reports/P58_pipeline_cost_attribution.md)
- [P58_prefix_cost_coverage.md](reports/P58_prefix_cost_coverage.md)
- [P58_prefix_trace_audit.md](reports/P58_prefix_trace_audit.md)
- [P58_prefix_utility_prediction.md](reports/P58_prefix_utility_prediction.md)
- [P58_preregistered_analysis.md](reports/P58_preregistered_analysis.md)
- [P58_risk_prediction_analysis.md](reports/P58_risk_prediction_analysis.md)
