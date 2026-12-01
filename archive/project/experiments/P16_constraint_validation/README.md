# SLICES P16 结构约束解码独立验证

**C2 INCONCLUSIVE，C3 RETAIN_C2_POLICY。** 共 1,800 请求。C2 合理结构 244/300 对 C0 101/300，固定权重配对差 +47.7 [+42.7, +52.7] pp。GPU 3、4 共 0.3180 GPU·h。

- [冻结条件与实现审计](reports/P16_constraint_implementation_audit.md)
- [独立验证及双分母](reports/P16_independent_validation.md)
- [五组组件消融和分层区间](reports/P16_component_ablation.md)
- [多样性、去重及吞吐](reports/P16_diversity_analysis.md)
- [放行判定与后续模型×解码对照](reports/P16_decision.md)
- [完整试验汇总 CSV](reports/P16_experiment_summary.csv)
- [Cross-Attention CPU 接口测试](reports/P16_cross_attention_interface_test.md)

[逐样本结果](data/P16逐样本结果.csv) · [配对区间全集](data/P16_paired_bootstrap.csv) · [独立重构](data/independent_reconstruction.json) · [原始采样、代理和结构](runs) · [SHA256 清单](SHA256SUMS)

P14 和 P15 为冻结只读资料。未启动训练、微调或更新。归档哈希排除本轮私有 `runtime/` 临时缓存。
