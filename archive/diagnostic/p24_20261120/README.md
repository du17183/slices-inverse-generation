# SLICES P2.4｜分级闭环证书与局部小步

**C2 保留全部 C4 判定，固定域累计工时五轮均下降。本轮 G4 能修两条单边、去掉一条误纳，重点整图为 0/10。** 保留 C2 工程实现，停止当前小步方案的整图准入，联合实验和 Transformer 暂停。

- [最终决策与 12 项逐条回答](reports/P24_final_research_decision.md)
- [A 分级证书与时间](reports/P24A_tiered_certificate.md) · [逐样本实测](results/p24/tiered_certificate_metrics.csv) · [每级追踪](results/p24/certificate_stage_trace.csv) · [验证与留出](results/p24/certificate_validation.csv) · [冲突证明与见证](results/p24/certificate_witnesses/)
- [B/C 局部更新、误纳与配对对照](reports/P24B_local_edge_proposals.md) · [缺边](results/p24/missing_edges.csv) · [竞争邻居](results/p24/competing_neighbors.csv) · [候选](results/p24/local_proposal_trace.csv) · [接受](results/p24/accepted_updates.csv) · [拒绝](results/p24/rejected_updates.csv) · [最终结构指标](results/p24/final_graph_recovery.csv)
- [复现入口](configs/reproduce.md) · [联合门](results/p24/joint_gate.json) · [独立复核](results/p24/delivery_verification.json) · [历史 SHA](logs/previous_archives_verify.log) · [本轮 SHA256](FILES_SHA256SUMS)

全部实测使用 compute-2 CPU。GPU 使用量 0。NequIP 质量只按 MLIP 单点解释。
