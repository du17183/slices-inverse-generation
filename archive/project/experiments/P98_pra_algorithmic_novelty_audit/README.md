# P98 PRA 独立算法与结构收益审计

**CONDITIONAL GO，保留 L2 任务适配。独立第二创新点和 PRA-K2 最终模型不放行。** P96 严格复用了 P93 终点。PRA-MLE 相对 MLE 的合理唯一差为 **+3.47 pp**，三训练 Seed 95% CI **[+0.92,+6.02]**，库外为 **+4.00 pp**。PRA-K2 相对 K2 分别为 **+3.20 pp**、**+3.60 pp**。主要增量在原生图检查与可唯一重构之间。长距融合预测的净提升很小，不能据此归因。

## 交付导航

| 任务 | 文件 |
|---|---|
| 最终裁决和 20 问 | [决策](reports/P98_final_decision.md) |
| 源码、数学和数据流 | [源码](reports/P98_pra_algorithm_source_audit.md) · [公式](reports/P98_pra_algorithm_equations.md) · [时序数据流](reports/P98_pra_dataflow.md) |
| 23 篇原文与对照 | [相关工作](reports/P98_pointer_related_work.md) · [逐篇 CSV](reports/P98_reference_method_comparison.csv) · [机制差别](reports/P98_mechanism_novelty_comparison.md) |
| 三 Seed、漏斗和跨轮次 | [结构报告](reports/P98_three_seed_structural_benefit.md) · [结构 CSV](reports/P98_seed_level_results.csv) |
| Pointer 和节点身份 | [功能报告](reports/P98_pointer_functional_analysis.md) · [距离 CSV](reports/P98_pointer_distance_results.csv) · [候选 CSV](reports/P98_pointer_candidate_analysis.csv) |
| 历史推理代价 | [效率报告](reports/P98_compute_value_analysis.md) · [效率 CSV](reports/P98_compute_efficiency.csv) |
| 创新等级与论文证据 | [分级](reports/P98_algorithmic_novelty_assessment.md) · [证据矩阵](reports/P98_claim_evidence_matrix.md) · [论文措辞](reports/P98_thesis_contribution_claims.md) |
| P99 | [唯一候选及终止条件](reports/P98_next_algorithm_recommendation.md) |

## 复核与来源

- [输入 SHA256](manifests/input_sha256.csv) 区分历史封存匹配和无父级条目的留出验证集。验证集另外用各 Seed 的 identity 收据校验。P92/P93 的 15 个正式 Checkpoint 只读取原始字节计算 SHA。
- [原用户协议与统计配置 SHA](manifests/protocol.sha256) · [统计配置](manifests/analysis_config.json) · [原始代码索引与 Git 版本](manifests/source_index.md) · [环境与资源快照](manifests/resource_identity.txt) · [输出 SHA256](SHA256SUMS)。
- CPU 复算脚本为 [audit98.py](src/audit98.py) 和 [report_quantitative.py](src/report_quantitative.py)。使用项目现有 Python 解释器，加 `-B`，设 `CUDA_VISIBLE_DEVICES=` 及 `OPENBLAS_NUM_THREADS=1`。完整融合 logits、隐藏状态和 GPU kernel 独立耗时缺失，保留缺项。
