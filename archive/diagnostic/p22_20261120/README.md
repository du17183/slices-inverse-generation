# SLICES P2.2｜周期图有界证书与邻居竞争

**证书方向待补校准，当前竞争实现未通过生成队列准入。** 固定 120 个输入最终为 **27 FOUND / 49 BOUNDED_CONFLICT / 30 UNKNOWN / 14 DEGENERATE**。B 初判 FOUND 26，C 添加一个 CIF 重建控制见证。原始 CIF 正控制为 19 FOUND、1 UNKNOWN。338 个阶段对象已检查局部邻居定义。生成队列六臂都为同样的 11/86 整图，竞争使控制组恢复改善但没有对生成带来整图增量。

- [最终报告与 11 项判定](reports/P22_final_research_decision.md)
- [A 原生 EconNN 数学和局部失配](reports/P22A_econn_neighbor_selection.md) · [候选 CSV](results/p22/local_neighbor_candidates.csv) · [方向权重诊断](results/p22/local_neighbor_competition.csv)
- [B 可行性与有界冲突](reports/P22B_periodic_feasibility_certificate.md) · [B 初判](results/p22/feasibility_status.csv) · [C 后状态](results/p22/feasibility_status_post_C.csv) · [CIF 证书](results/p22/feasibility_witnesses/) · [冲突证书](results/p22/conflict_certificates/)
- [C/D 多臂消融与算力匹配](reports/P22C_local_neighbor_competition.md) · [图恢复](results/p22/graph_recovery_metrics.csv) · [几何质量](results/p22/geometry_quality_metrics.csv)
- [运行入口与错误归档](configs/reproduce.md) · [校验回执](results/p22/verification.json) · [新增见证复核](logs/post_C_verify_CPU.log) · [历史 SHA 复核](logs/previous_archives_verify.log) · [完整交付 SHA256](FILES_SHA256SUMS)

compute-2 CPU。结果只按当前预注册域及 MLIP 护栏解释。
