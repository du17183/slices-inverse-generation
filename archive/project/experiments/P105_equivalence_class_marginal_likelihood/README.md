# P105 · SLICES 等价类边际似然

**STOP，P106 未放行。** 同结构两视图的概率质量可依据完整 EOS 归档精确求和。REVA 的平均有限 log mass 三 Seed 均低于 MLE，配对差 −0.94764 nats，Seed 95% CI [−1.36538,−0.52991]。线性差更重尾、Seed 区间跨零。完整真实 E2 仍缺经认证的实用全支持提议。有限和与旧 P63 的已测梯度目标重合。

本轮档案恢复与数值实验在 compute-2 CPU 完成，GPU 0，未做模型前向、训练、生成、重构或属性推理。枚举包含 24 个真实结构的固定多重集候选和 6,960 个狭域 rank-3 合成序列。原有 P103/P104/P63 裁决冻结。

| 类别 | 交付 |
|---|---|
| 判定、五表和二十问 | [最终裁决](reports/P105_final_decision.md)、[下一阶段](reports/P105_next_stage_recommendation.md) |
| 严格定义与数学 | [概率事件](reports/P105_equivalence_class_definition.md)、[REVA 与 ECML](reports/P105_reva_vs_ecml_mathematics.md)、[变分推导](reports/P105_variational_ecml.md)、[学习梯度](reports/P105_ecml_optimization_analysis.md) |
| 真实历史复算 | [概率质量](reports/P105_finite_view_probability_mass.md)、[目标对照](reports/P105_reva_ecml_comparison.md)、[完整概率](reports/P105_view_probability_manifest.csv)、[逐 Seed](reports/P105_seed_level_results.csv) |
| 估计与预算 | [重要性推导](reports/P105_importance_sampling_analysis.md)、[估计器对比](reports/P105_estimator_comparison.md)、[完整模拟](reports/P105_importance_sampling_results.csv)、[ESS](reports/P105_ess_analysis.csv)、[预算](reports/P105_compute_feasibility.md) |
| 文献与算法重复 | [原文核查](reports/P105_ecml_related_work.md)、[38 篇目录](reports/P105_literature_catalog.csv)、[创新性](reports/P105_algorithmic_novelty_assessment.md) |
| 附件、身份与资源 | [CPU 协议](manifests/cpu_analysis_protocol.md)、[P104 权重和数据 SHA](manifests/P105_source_receipts.csv)、[训练合同副本](manifests/P104_training_contract_frozen_copy.json)、[真实视图证书](manifests/P105_test_equivalence_certificates.csv)、[CPU 账本](manifests/P105_CPU_resource_ledger.json)、[验收](manifests/P105_verification.json) |
| 完整性 | [SHA256SUMS](SHA256SUMS) |

主要可复算代码位于 src。概率恢复从冻结权重文件核验 SHA，只读取历史结果，不载入模型。CPU 算术和 mock 模拟入口为 src/run_cpu.sh，前缀计数为 src/run_compute.sh。
