# PGCD P4 周期成键维度分析

**STOP 秩条件生成。** 原始 2,379 条 SLICES 的样本秩全为 3。替换邻居规则后 103 条至少出现一次改秩，低秩样本稀少且未获得原生 SLI2Cry 重建阳性证据。413-token 压力用例从合成商图恢复，官方检查返回 True，实际解码在 Stage 1 前失败。探索性秩特征对两个目标性质未给出明确留出预测增益。本轮未访问 GPU 3/4。

- [技术报告](reports/P4_Technical_Report.md) · [数据源和规则审计](audit/source_audit.md) · [CPU 重建逐项表](reconstruction/reconstruction_results.csv)
- [统计报告](reports/P4_Statistical_Report.md) · [性质 PDF](property_analysis/figures/property_by_rank.pdf) · [组成 PDF](property_analysis/figures/composition_by_rank.pdf)
- [算法设计](reports/P4_Algorithm_Design.md) · [文献查重](literature/novelty_audit.md) · [最终决策](reports/P4_GO_STOP_Decision.md)
- [输入完整性](audit/hash_verification.json) · [所有保存证据 SHA256](FILES_SHA256SUMS)
