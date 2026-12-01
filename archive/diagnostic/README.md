# SLICES / MatterGPT 基线诊断

**PGPF 小规模验证 GO，RAPO 偏好训练 NO-GO。** compute-2 GPU0 已完成训练、冒烟及原始采样，并已释放本轮 GPU 进程。1000 条候选中 376 条通过两个官方原生图门，373 条从 CPU 官方解码器得到完整端点。主要损失发生在生成的周期图进入重建之前。

1. [最终报告](reports/final_baseline_diagnostic_report.md)
2. [算法准入](reports/P5_innovation_gate.md)
3. [训练最佳 checkpoint](results/baseline/formal_train/model/eform_bandgap.pt) · [训练报告](reports/P1_baseline_training.md)
4. [1000 条原始候选](results/baseline/generated_candidates.csv) · [原始 token JSON](results/baseline/generated_candidates.json) · [生成质量](reports/P2_generation_quality.md)
5. [按候选 ID 连接的全量解码账本](results/baseline/decode_results.csv) · [解码阶段](reports/P3_decode_diagnostics.md) · [拓扑](reports/P3_topology_preservation.md) · [复杂度](reports/P4_graph_complexity_analysis.md)
6. [复现入口](configs/reproduce.md) · [完整性校验表](FILES_SHA256SUMS)

此次从官方提交附带的小型训练/验证划分从头获得可重跑的诊断基线。完整 Alex-20、作者同版本权重以及独立测试集没有用于本次训练。重建和性质数据的精度边界见报告。
