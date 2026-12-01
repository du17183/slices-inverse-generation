# 历史证据与口径核对

【已直接核查】101/244 来自 P16，而 0.4512/0.3508 来自 P30-A。两组不能合成一个效应。P30-A 的 600 条完整原始请求和 330 个合理端点在本轮恢复。

| 口径 | C0 | C2 | 差值 C2−C0 | 说明 |
| --- | --- | --- | --- | --- |
| P16仅成功计数 | 101 | 244 | 143 | 300 请求/臂，先前队列 |
| P30-A合理 | 83 | 247 | 164 | 300 请求/臂，重新读出 |
| P30-A合理唯一 | 83 | 246 | 163 | 双向 StructureMatcher |
| P30-A复合距离 | 0.4512 | 0.3508 | -0.1004 | 原尺寸再现 |

P30-B 是课程训练的独立队列。P66 的 BFS/TLS、P68 的全局 CVAE 和 P69 的固定候选池均保留各自定义。P65 参考库分为监督 1,903 和外部 21,680。

[P16 原结果](../../P16_constraint_validation/reports/P16_independent_validation.md) · [P30-A 原结果](../../P30_constrained_curriculum/reports/P30_constrained_decoding_comparison.md) · [P30-B](../../P30_constrained_curriculum/reports/P30_C0_C2_generation_results.md)
