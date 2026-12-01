# P31 DPP 与重构偏好 DPO

**方向 A STOP，方向 B BLOCKED。** 固定候选 k-DPP 改善 Best-of-N 的独立几何指标，但没有胜过贪心与 k-Medoids。偏好数据 56 对未达 60 对，未训练、未生成，GPU 0 小时。

| 交付 | 路径 |
| --- | --- |
| 官方来源与数学 | [PoolDPP 源码审计](reports/P31_pooldpp_source_audit.md) · [核检查](reports/P31_dpp_kernel_analysis.md) |
| 候选、对照与多样性 | [候选池](reports/P31_candidate_pool_audit.md) · [固定池对照](reports/P31_dpp_selection_results.md) · [多样性](reports/P31_diversity_analysis.md) |
| 偏好标签与决策 | [历史普查](reports/P31_preference_data_audit.md) · [配对](reports/P31_winner_loser_analysis.md) · [DPO CPU 合同与 Pilot](reports/P31_dpo_pilot.md) · [C0/C2 未运行说明](reports/P31_C0_C2_comparison.md) |
| 资源与最终结论 | [成本](reports/P31_throughput_analysis.md) · [算法比较](reports/P31_algorithm_comparison.md) · [判定](reports/P31_decision.md) · [CSV](reports/P31_experiment_summary.csv) |
| 可复查证据 | [数据](data/) · [源码](src/) · [日志](logs/) · [总校验](SHA256SUMS) |

形成能仅用继承的 P0 代理。严格条件固定到模型、目标值和晶系。P14–P30 数据及规则只读使用，运行失败和数据隔离按逐行文件留档。未扩大样本门或联训清单。
