# P45｜MatterGPT 多词元预测与新架构筛选

标准 MTP **STOP**。EA1 已执行，相对标准 K=3 的判定为 STOP。 C2 M0 277/300 / M1 252/300 / M2 244/300 / M3 282/300 / M3K2 284/300 / M3F 279/300 / M4 276/300。GPU 实际累计 0.44286 GPU·h。只使用一个训练 Seed，C0 和 C2 分别统计。

- [最终判断及 15 问](reports/P45_decision.md)
- [完整生成和配对区间](reports/P45_C0_C2_generation_results.md) · [统计 CSV](reports/P45_experiment_summary.csv)
- [训练曲线](reports/P45_training_curves.md) · [预算](reports/P45_training_budget.md) · [CPU 实现证据](reports/P45_mtp_implementation_audit.md)
- [标准试点](reports/P45_mtp_pilot_results.md) · [EA1](reports/P45_event_aligned_mtp_design.md)
- [几何](reports/P45_diversity_analysis.md) · [吞吐](reports/P45_compute_efficiency.md)
- [18 项开源来源和排序](reports/P45_candidate_ranking.md) · [Mamba](reports/P45_mamba_hybrid_feasibility.md) · [潜变量](reports/P45_latent_generation_feasibility.md)
- [SHA256SUMS](SHA256SUMS) · [所有原始请求和权重](runs/)

封存预注册、确认配置和 CPU 测试在 config、data、src。runtime 临时目录单独保留，未列入归档校验表。
