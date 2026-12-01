# P115 历史审计与复用

| 阶段 | 对本轮的证据 | 匹配结论 |
| --- | --- | --- |
| P111 | D4 原选择、P0 .35 质量过滤、MaxMin、回退、C2 候选池；独立 C0 边序支线 384 条 | C0 起自已完成边的前缀并比较边序，权重 `6c63a6ca5ca79043bb4ef16e9a5c6be8849dd4d18016fbe3450fb3cb2057bfa6`、目标、条件身份与本轮不同 |
| P112 | D4 过滤、相同首选、MaxMin、回退消融 | 曾用共享数值 rng 但含模型身份的请求 ID，跨模型实际 sampling tape 不一致。同池消融可用 |
| P113 | MLE 9301–9303 三个冻结 step 2000、统一 C2、匹配目标及 RNG | 正式 104 条件全部可复用，256 个 Pilot C2 和 2,496 个正式 C2 |
| P114 | C2+MLE 作为默认基础生成，最终仍支持 D4 | K2 的等更新候选池结果不进入本实验 |

【已核查】封存 P113 矩阵复算了 64 个 Pilot 和 624 个正式 MLE 选择区块，D2/D4 选中顺序、联合率和回退数与原档案匹配。历史 C0 支线与 P113 的任一 MLE 检查点、固定组成前缀及候选合同无法组成严格四组。本阶段只补两面板 C0。P113 的 104 条目标来自 P111 的测试排序，全部先前曾作评价，没有在 P115 中重挑或用于调整阈值。「独立」限于初始训练/开发排除后的目标；P115 的新增信息来自同目标匹配的 C0。

[锁定来源](../manifests/experiment_lock.json) · [P111 C0](../../P111_diversity_preserving_generation/reports/P111_C0_Confirmation.md) · [P112 消融](../../P112_algorithm_combination_reva_audit/reports/P112_D4_Combination_Results.md) · [P113 完整结果](../../P113_pra_k2_d4_triple_combination/README.md) · [P114 裁决](../../P114_c2_k2_incremental_benefit/reports/P114_GO_STOP_Decision.md)。
