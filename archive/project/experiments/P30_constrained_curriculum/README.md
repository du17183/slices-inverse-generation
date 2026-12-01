# P30 SLICES 约束解码与 EOS 课程

**A STOP。B STOP。** 三种子九个模型各 357 更新。A 与 B 各完成 1,800 个原始请求。所有历史权重、源码及评价规则只读复用。两张 H20 成功作业合计 0.31332 GPU·h，另有约 0.01595 GPU·h 的 P30-A 导入失败证据。实验后卡已释放。

| 交付 | 文件 |
| --- | --- |
| A 约束源码及相关工作 | [状态机与历史审计](reports/P30_C2_algorithm_audit.md) · [先例与创新边界](reports/P30_decoding_novelty_analysis.md) |
| A 产出与性能 | [六臂对照](reports/P30_constrained_decoding_comparison.md) · [Parser 微基准](reports/P30_incremental_parser_performance.md) · [GPU/CPU 吞吐](reports/P30_parallel_throughput.md) |
| B OOF 与训练 | [难度审计](reports/P30_eos_difficulty_audit.md) · [训练与公平预算](reports/P30_curriculum_training_results.md) · [EOS 曲线](reports/P30_eos_prediction_analysis.md) |
| B 生成与统计 | [C0/C2 逐组结果](reports/P30_C0_C2_generation_results.md) · [多样性](reports/P30_diversity_analysis.md) · [训练种子比较](reports/P30_seed_stability.md) |
| 综合 | [算法对比](reports/P30_algorithm_comparison.md) · [裁决](reports/P30_decision.md) · [机器 CSV](reports/P30_experiment_summary.csv) |
| 证据 | [A 的原始卷](../P30_constrained_decoding/) · [B 的批次清单](data/batch_manifest.json) · [B 的训练、生成及端点](curriculum/runs/) · [校验清单](SHA256SUMS) |

所有形成能数值均为固定代理评价。未扩展到 714 更新，未开始联合训练，未将 P14 开发语料冒充作者完整 Alex-20。
