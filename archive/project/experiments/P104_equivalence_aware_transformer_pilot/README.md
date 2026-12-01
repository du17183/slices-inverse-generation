# P104 · SLICES 等价表示感知训练

**STOP，P105 不放行。** 完成六个训练臂及 1,800 条正式请求。REVA 降低重排 NLL 和组内方差，但合理唯一率均差 −0.33 pp，Seed 95% CI [−3.32, +2.65]。实际持卡 0.24129 GPU·h。

P104 是由用户单列的等预算验证。P103 的 STOP 保持原记录，P104 在更窄的整边重排处理上做三 Seed 配对训练和生成。所有新权重与样本均在本目录。

| 交付 | 路径 |
|---|---|
| 用户协议与分析合同 | [用户原文](manifests/user_protocol.md)、[前置规则](manifests/P104_cpu_contract.md)、[裁决规则](manifests/P104_decision_rules.md) |
| 周期图和几何准入 | [视图审计](reports/P104_equivalence_admission.md)、[逐视图准入](manifests/P104_equivalence_admission.csv) |
| 无跨折已识别证据与历史已知曝光 | [数据与权重](reports/P104_data_leakage_and_weight_audit.md)、[结构身份](manifests/P104_structure_identity_manifest.csv) |
| 重排基线与方法 | [238 对 NLL](reports/P104_baseline_sensitivity_recheck.md)、[REVA](reports/P104_reva_algorithm_definition.md)、[Canonical](reports/P104_canonical_serialization.md)、[ECML](reports/P104_ecml_feasibility.md) |
| 等 Token 训练 / 正式生成 | [训练结果](reports/P104_training_results.md)、[训练输入](manifests/P104_training_manifest.csv)、[生成清单](manifests/P104_generation_manifest.csv) |
| 三 Seed 比较 | [表示敏感性](reports/P104_equivalence_invariance_results.md)、[正式逐 Seed](reports/P104_generation_results.md)、[置信区间](reports/P104_three_seed_statistics.md)、[算力](reports/P104_compute_efficiency.md) |
| 研究判定 | [五张表、二十问](reports/P104_final_decision.md)、[下一阶段](reports/P104_next_stage_recommendation.md) |
| 完整性 | [全目录 SHA256](SHA256SUMS)、[CPU 合同和 GPU 前置锁](manifests/P104_preflight.sha256)、[选择后权重清单](manifests/P104_selected_model_lock.sha256) |

P96 重构证据和 CIF 随 Request ID 存在 data/reconstruction/。1,800 个 Sample ID 可逐一关联生成块、重构、代理输出与合理性。分母按请求统一计数。
