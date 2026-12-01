# 论文创新去重

【由数据推断】本轮没有独立候选通过数学差异和自由生成验收两项门槛。可以作为算法失败诊断存档，也可以将可靠的 B2 接入用于工程吞吐报告。

| 对照 | 已核查重叠与区分 | 决策 |
|---|---|---|
| 普通增强一致性、R-Drop / UDA | 同组同支持时 SSDC 是用认证边序样本选择的标准一致性。两视图就是 JS，和不同常见 KL 权重可有数值差，不构成机制独立 | SSDC 只保留为数据与诊断协议 |
| Group DRO / TRPO / R3F 与 P106 C11 | 分组损失聚合、参考 KL 及其信赖域已有。P108 的不同历史匹配可以帮助诊断，无法从中推出先验门限或结构级收益 | PDTR 的原理属于旧 C11，证据 BLOCKED |
| P64、P77、P78 | 时间漂移、冻结参考与早停是直接相关基线。已有 NLL 降低伴随自由生成下降的情形 | 缺少分组超出普通早停或相同强度 KL 的证据 |
| P19 与冻结 C2 | P19 研究合法端点质量和归一化辅助损失。C2 约束推理下一 Token，本线约束训练预测分布。若只降低不合法 Token 质量，需要和合法质量普通损失比较 | 机制不同，端点立意仍有重叠 |
| K2 Parallel MTP | 辅助任务预测真实后续偏移 Token。SSDC 查询同一预测步在不同历史上的等价事件。若使用未来 Token 填组、再把损失当多步目标，会混淆两种效应 | 保留 K2 对照。组合暂缓 |
| P99 PRA / P101 NIAM | 合法端点质量、条件排名、门控及节点身份机制已有；共享组要求额外的角色/身份验证 | 缩小问题到静态诊断，不能把身份字段表述成新增网络机制 |
| P63 EML / P103 / P104 REVA / P105 ECML | 完整视图增强、全序列表示与有限边际这些问题已被研究。逐状态对齐是不同观测单位，现候选损失仍与标准增广一致性重合 | 使用相同视图、相同曝光的增广与 KL 控制分离效应 |
| B2 / ORCA | 连续批收益是可测工程贡献，注意力层和梯度没有新机制 | 单列部署性能，历史 P107 结论保留 |

来源：[P19](../../P19_legal_endpoint_loss/reports/P19_loss_derivation.md) · [P83](../../P83_k2_equal_budget_independent_validation/reports/P83_final_decision.md) · [P99](../../P99_legal_endpoint_probability_calibration/reports/P99_final_decision.md) · [P101](../../P101_niam_free_generation_validation/reports/P101_final_decision.md) · [P63](../../P63_eml_multiseed_mechanism_attribution/reports/P63_final_decision.md) · [P104](../../P104_equivalence_aware_transformer_pilot/reports/P104_final_decision.md) · [P105](../../P105_equivalence_class_marginal_likelihood/reports/P105_final_decision.md) · [文献去重](P108_related_work.md)。

