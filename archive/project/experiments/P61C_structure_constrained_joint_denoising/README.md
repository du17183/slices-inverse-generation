# P61-C 结构约束联合离散扩散

**STOP**。工程与单边精确采样通过。

【已直接核查】冻结六个对照臂各 500 条，实际每臂生成 480 条，完成重构评分 460 条。第 24 批已生成但尚无整批评分收据，第 25 批未发出。单独列出未计分项，不用未观察值替代结果。共同初始 C2 池完成 500 条，全部在线预算流在中断前已独立结算。main:A0:0465 日志打开后超过 337.4 秒仍未返回，随后终止本轮进程，避免继续持卡空等。冻结的后端样本计时值 90 秒，超时未使该样本及时返回，确切卡点未核查。

下表的预算新增已排除共同池并计入全部越界尝试的成本。

| 臂 | C2 回放通过 / 460 | 合理 / 460 | 固定 460 的新增 | 100% 预算纳入请求 | 100% 预算新增 | 100% 预算最终训练集外唯一 |
| --- | --- | --- | --- | --- | --- | --- |
| A0 | 458 | 451 | 345 | 320 | 245 | 642 |
| A1 | 375 | 365 | 268 | 300 | 176 | 573 |
| A2 | 406 | 395 | 297 | 260 | 176 | 573 |
| A3 | 443 | 431 | 332 | 260 | 197 | 594 |
| A4 | 458 | 444 | 344 | 260 | 208 | 605 |
| A5 | 452 | 439 | 340 | 200 | 157 | 554 |

累计持卡 0.454223 GPU·h，compute-2 GPU0。只做推理和 CPU 评价，未训练，也未执行 A6 全局补全。训练种子只有 42，未执行 DFT。

- [科学判定与完整 24 问](reports/P61C_decision.md)
- [实际在线预算及重抽敏感性](reports/P61C_equal_compute_comparison.md)
- [匹配资源上限下的产出图](figures/P61C_online_budget.pdf)
- [完整性清单](SHA256SUMS)

## 报告

- [P61C_P60_budget_reaudit.md](reports/P61C_P60_budget_reaudit.md)
- [P61C_P60_result_audit.md](reports/P61C_P60_result_audit.md)
- [P61C_constrained_diffusion_audit.md](reports/P61C_constrained_diffusion_audit.md)
- [P61C_constraint_hierarchy.md](reports/P61C_constraint_hierarchy.md)
- [P61C_constraint_inference_complexity.md](reports/P61C_constraint_inference_complexity.md)
- [P61C_constraint_overhead.md](reports/P61C_constraint_overhead.md)
- [P61C_correctness_tests.md](reports/P61C_correctness_tests.md)
- [P61C_decision.md](reports/P61C_decision.md)
- [P61C_dgrammar_audit.md](reports/P61C_dgrammar_audit.md)
- [P61C_diffusion_transition_audit.md](reports/P61C_diffusion_transition_audit.md)
- [P61C_diversity_analysis.md](reports/P61C_diversity_analysis.md)
- [P61C_equal_compute_comparison.md](reports/P61C_equal_compute_comparison.md)
- [P61C_experiment_matrix.md](reports/P61C_experiment_matrix.md)
- [P61C_experiment_summary.csv](reports/P61C_experiment_summary.csv)
- [P61C_failure_attribution.md](reports/P61C_failure_attribution.md)
- [P61C_generation_protocol.md](reports/P61C_generation_protocol.md)
- [P61C_generation_results.md](reports/P61C_generation_results.md)
- [P61C_information_isolation.md](reports/P61C_information_isolation.md)
- [P61C_joint_probability_formulation.md](reports/P61C_joint_probability_formulation.md)
- [P61C_joint_sampling_equivalence.md](reports/P61C_joint_sampling_equivalence.md)
- [P61C_legality_analysis.md](reports/P61C_legality_analysis.md)
- [P61C_mosaic_source_audit.md](reports/P61C_mosaic_source_audit.md)
- [P61C_novelty_analysis.md](reports/P61C_novelty_analysis.md)
- [P61C_novelty_boundary.md](reports/P61C_novelty_boundary.md)
- [P61C_preregistered_analysis.md](reports/P61C_preregistered_analysis.md)
- [P61C_property_analysis.md](reports/P61C_property_analysis.md)
- [P61C_quality_analysis.md](reports/P61C_quality_analysis.md)
- [P61C_repairable_error_analysis.md](reports/P61C_repairable_error_analysis.md)
- [P61C_scjd_implementation.md](reports/P61C_scjd_implementation.md)
