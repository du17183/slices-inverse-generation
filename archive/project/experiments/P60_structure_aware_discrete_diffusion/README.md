# P60 SLICES 结构感知离散扩散

**STOP**。在 compute-2 物理 GPU0 完成单 Seed 训练、32 条工程冒烟、500×8 正式请求与真实 CIF 重构。累计 **0.104313 GPU·h**。所有未遮蔽位置均保持，图身份与三维新颖性分别验证。

- 491/500 完成联合掩码匹配，原始失败保留。
- B5−B4、B5−B6 的同 500 请求新颖唯一绝对差分别 -5、-11。
- 同预算部署池 B5/B1 新颖唯一 643/401，配对重抽计数区间 [133.0, 172.0]（原点差与重抽中心不同，详见报告）。
- 当前结论限固定模型、同一目标与预写预算，不替代跨 Seed 的算法收益验证。

[决定与 20 问](reports/P60_decision.md) · [配对等预算](reports/P60_equal_compute_comparison.md) · [逐臂汇总](reports/P60_experiment_summary.csv) · [原始结果](generation/) · [结构和失败](reconstruction/) · [指标](metrics/) · [哈希](SHA256SUMS)

## 交付物

- [P60_budget_floor_addendum.md](reports/P60_budget_floor_addendum.md)
- [P60_dataset_audit.md](reports/P60_dataset_audit.md)
- [P60_decision.md](reports/P60_decision.md)
- [P60_dependency_aware_remasking.md](reports/P60_dependency_aware_remasking.md)
- [P60_dependency_control_design.md](reports/P60_dependency_control_design.md)
- [P60_diffusion_c2_compatibility.md](reports/P60_diffusion_c2_compatibility.md)
- [P60_diffusion_convergence.md](reports/P60_diffusion_convergence.md)
- [P60_diffusion_objective.md](reports/P60_diffusion_objective.md)
- [P60_diversity_analysis.md](reports/P60_diversity_analysis.md)
- [P60_editing_correctness.md](reports/P60_editing_correctness.md)
- [P60_equal_compute_comparison.md](reports/P60_equal_compute_comparison.md)
- [P60_event_remasking_design.md](reports/P60_event_remasking_design.md)
- [P60_event_representation.md](reports/P60_event_representation.md)
- [P60_experiment_summary.csv](reports/P60_experiment_summary.csv)
- [P60_fixed_length_editing_contract.md](reports/P60_fixed_length_editing_contract.md)
- [P60_generation_protocol.md](reports/P60_generation_protocol.md)
- [P60_generation_results.md](reports/P60_generation_results.md)
- [P60_genmol_source_audit.md](reports/P60_genmol_source_audit.md)
- [P60_historical_mechanism_audit.md](reports/P60_historical_mechanism_audit.md)
- [P60_mdlm_implementation.md](reports/P60_mdlm_implementation.md)
- [P60_mdlm_source_audit.md](reports/P60_mdlm_source_audit.md)
- [P60_novelty_analysis.md](reports/P60_novelty_analysis.md)
- [P60_novelty_audit.md](reports/P60_novelty_audit.md)
- [P60_preregistered_analysis.md](reports/P60_preregistered_analysis.md)
- [P60_property_analysis.md](reports/P60_property_analysis.md)
- [P60_quality_analysis.md](reports/P60_quality_analysis.md)
- [P60_related_work_audit.md](reports/P60_related_work_audit.md)
- [P60_tokenizer_compatibility.md](reports/P60_tokenizer_compatibility.md)
- [P60_training_configuration.md](reports/P60_training_configuration.md)
- [P60_training_inference_cost.md](reports/P60_training_inference_cost.md)
- [P60_training_results.md](reports/P60_training_results.md)

## 完整性

[运行与文件核验](metrics/delivery_integrity.json) · [上游源码身份](manifests/official_commits.json) · [历史输入校验](manifests/operational_inputs.csv) · [首次计数差与修复](metrics/analysis_attempt_001/reconciliation.md)

SHA256SUMS 覆盖代码、输入收据、权重、Token、CIF、失败日志和报告。Git 内部数据、缓存及解释器字节码不纳入。训练与生成的入口及预算锁保存在 configs/。
