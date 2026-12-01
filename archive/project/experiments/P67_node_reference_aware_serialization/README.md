# P67｜Node-Reference-aware Locality Serialization

**STOP，0 GPU·h。** 固定词表中，低引用次数节点先声明、高频节点后声明可达到真实 Token 平均引用距离的精确下界。2,323 个结构上，NRLS 与 Degree 的真实引用均值逐组相等。验证集两者均 65.3955 Token，P95 均 213，≥128 比例由 21.0874% 上升至 21.1338%。事件距离改善来自现有 TLS，严格基线的额外引用收益未达到 CPU 门槛。

图等价和原 C2 共 20,907/20,907 通过。真实 CIF 回环 230/238 双向匹配，6 组共同成功但不等价，2 组单侧重构失败。完整证据、失败日志及输入输出哈希均保存。历史 P66 STOP 沿用，P67 不进入 Pilot。

- [最终决定与 25 项回答](reports/P67_final_decision.md) · [CPU 门](reports/P67_cpu_gate_decision.md)
- [引用距离及事件距离表](reports/P67_cpu_algorithm_comparison.md) · [配对统计](reports/P67_reference_distance_results.md) · [理论推导](reports/P67_reference_distance_objective.md)
- [周期图合同](reports/P67_graph_equivalence_contract.md) · [Parser / C2](reports/P67_C2_compatibility.md) · [CIF 配对](reports/P67_cif_reconstruction_equivalence.md)
- [冻结计划](reports/P67_preregistered_analysis.md) · [计算成本](reports/P67_compute_efficiency.md) · [实验汇总 CSV](reports/P67_experiment_summary.csv) · [交付哈希](SHA256SUMS)
