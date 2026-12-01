# SLICES P2.3｜独立闭环证书与原生验收

**独立校准 PASS，当前双端验收生成恢复 FAIL。** C4 留出 20/20，验证 26/28，旧 A-CIF-02 原样图恢复为 FOUND。两个生成起点上五个方案均为 0/10，U3/U4 保护 20/20 个原始正确 CIF。证书路由少运行 67/106 次固定域续搜，墙钟收益不确定。暂不启动 Transformer 或联合建模。

- [最终判断和后续研究优先级](reports/P23_final_research_decision.md)
- [A 独立校准及有界冲突](reports/P23A_certificate_calibration.md) · [队列](results/p23/calibration_dataset.csv) · [验证](results/p23/certificate_validation.csv) · [留出](results/p23/heldout_test.csv) · [冲突证书](results/p23/conflict_certificates/)
- [B 双端原生验收](reports/P23B_native_threshold_update.md) · [候选追踪](results/p23/threshold_update_trace.csv) · [验收结果](results/p23/update_acceptance.csv) · [图恢复](results/p23/graph_recovery.csv) · [几何与 MLIP](results/p23/geometry_quality.csv)
- [C 路由与效率](reports/P23C_certificate_guided_reconstruction.md) · [路由台账](results/p23/routing_efficiency.csv) · [实际预算](reports/P23_compute_budget.md)
- [复现步骤](configs/reproduce.md) · [交付复核](results/p23/delivery_verification.json) · [历史 SHA](logs/previous_archives_verify.log) · [完整 SHA256](FILES_SHA256SUMS)

GPU 使用量 0。OAM-S/L 为 MLIP 单点，未做 DFT。
