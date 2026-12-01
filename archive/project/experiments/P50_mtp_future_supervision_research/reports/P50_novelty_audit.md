# P50 创新性审计

|机制|本项目原有最接近对照|实质差异|P50 的可主张边界|
|---|---|---|---|
|TOP|P46 Parallel K=2，P45 EA1，P47 CA-MTP|监督对象是词表候选的首次出现排序。K=2 是固定偏移 token 分类，EA1 和 CA-MTP 改变目标位置或辅助监督权重。|作者的排序公式和投影来自 TOP。序列边界、独立晶体 padding 和条件槽调整是端口。无独立的 T5 结构算法。|
|MuToR|P46 Parallel K=2，P49 Sequential MTP，P48 W3|未来监督走同一个 Transformer 的训练 register 位置，利用隔离掩码和位置偏移。旧方法用额外层、按教师强制传递的真实 token 或权重变化。|训练 register 与掩码来自作者。R4 是固定偏移消融，R5 是作者随机范围移植，双路径、绝对位置与词表保持是接口适配。|
 
TOP 与 MuToR 都是训练阶段介入，推理使用原 H1，因此没有增加推理候选次数。二者允许报告端口实现、公开可复查数据与正负条件证据。候选获得单 Seed 正向估计也只够决定下一次独立确认。不同损失的原作者权重、位置类型和正则会与目标一同改变，P50 对照检验整个迁移方案。R4/R5 可直接检验同架构下偏移选择的影响。

证据：[P45](../../P45_advanced_sequence_architecture/reports/P45_experiment_summary.csv) · [P46](../../P46_mtp_k2_replication/reports/P46_decision.md) · [P47](../../P47_constraint_aware_mtp/reports/P47_decision.md) · [P48](../../P48_mtp_auxiliary_task_optimization/reports/P48_decision.md) · [P49](../../P49_sequential_mtp/reports/P49_decision.md) · [TOP](https://arxiv.org/html/2508.19228v2) · [MuToR](https://arxiv.org/html/2505.10518v1)

LightMTP-C 的余弦未来隐状态目标来自公开论文 §3。P50 移植使它与当前双条件主干集成，增加同位置控制以隔离时间索引；这两处提供受控验证设计，尚不能构成新的训练方法。相对于 Parallel K=2，LightMTP 使用连续特征预测而非未来词表分类。与 P36/P37 结构约束教师蒸馏的区别是监督只来自当前主干自己的隐藏状态，而非另一个输出策略/软词表。与 P20 多视图对比的区别是同一因果序列内的时间移位目标，且没有对比负样本。官方训练代码尚未核实，对复现性的外部评分扣一项。

[LightMTP](https://arxiv.org/html/2610.06031v1) · [本轮公式适配](../LightMTP/reports/P50_LightMTP_mathematics.md)
