# P74 断连周期商图重构接口诊断

**145 个输入都通过原生图检查。142 个历史矩阵尺寸异常完全重现，另外 3 个现场先触发 GFN-FF 目标函数的负平方根。145 个图全部存在分量相对平移不可辨识。**

旧弧矩阵满秩，右端却按单分量预留多余行。数学上固定整体原点后还剩 3(k−1) 个分量平移自由度。145 个图仅保存带参数的组件族。34 个 EOS 后缀全部通过原生图，物理端点未经验证。compute-1 CPU，0 GPU·h，P71 至 P73 原档 SHA 全部核对。

- 表一 [145 图的矩阵与 142/3 对照](reports/P74_142_vs_3_analysis.md)
- 表二 [原后端合成接口对照](reports/P74_synthetic_periodic_graph_tests.md)
- 表三 [44 个原生周期图拒绝](reports/P74_44_graph_rejection_audit.md)
- 表四 [34 个 EOS 回放](reports/P74_34_trajectory_replay.md)
- 表五 [P75 算法准入](reports/P74_candidate_algorithm_ranking.md)

[最终裁决与 30 项回答](reports/P74_final_decision.md) · [组件族](reconstruction/component_coordinate_families.json) · [逐图矩阵索引](connectivity/disconnected_145.csv) · [主报告 CSV](reports/P74_experiment_summary.csv) · [SHA256](SHA256SUMS)
