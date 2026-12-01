# P57-B 历史冻结对照

- P56 H5 采用原双流骨干和含语法地址的 SSM 残差。P57-A 的工程 GO 建立冻结关闭等价、节点读写、外推 404 Token 和回滚合同。未训练时的地址命中没有端点预测含义。 [P56 设计](../../../P56_innovation_discovery/reports/P56_hybrid_architecture_candidates.md) · [P57-A 结果](../../reports/P57A_decision.md)
- P46 标准 K=2 的三训练 Seed 工程通过并改善部分 C2 结果，联合门为 INCONCLUSIVE。本轮复用其 Seed42 第2,000步和等权两头原目标。 [P46 冻结判定](../../../P46_mtp_k2_replication/reports/P46_decision.md)
- P48 W3 是验证过来源的开发参考，相同祖先、数据顺序和监督曝光，独立于本轮训练。其辅助权重与 P46 不同，它单列外部生成和端点参考。 [P48 决策](../../../P48_mtp_auxiliary_task_optimization/reports/P48_decision.md)
- P30 的 C2 合法域和 P28 的首个 EOS 读出保持不动。C2 的历史有效结构收益伴随几何护栏失守，故本轮为两种解码保留各自分母、几何和全流水线开销。 [P30](../../../P30_constrained_curriculum/reports/P30_decision.md) · [P28 首 EOS](../../../P28_fudge_mbr/src/readout28.py)
- P35 的直接结构化输出头导致完整边 Top-1 −13.22pp，原 LM Head 是本轮控制的一部分。 [P35](../../../P35_factorized_structured_head/reports/P35_decision.md)

[P56/P57A 和历史模型输入哈希](../manifests/frozen.json)。
