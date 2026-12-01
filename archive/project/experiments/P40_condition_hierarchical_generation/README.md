# P40 MatterGPT 条件诊断与层次化生成

**CONDITIONAL GO，仅建议 P41 CPU 准入。** 冻结模型显著响应形成能输入。当前生成证据没有通过组成之外的结构增量门。两条新架构没有训练或生成，粗结构计划优先，条件 AdaLN 保留为待证备选。

| 项目 | 已直接核查的结果 |
|---|---|
| 冻结诊断 | 原生 seed42 和 P27 T0 seed42 各 64 个真实验证结构、8 种属性输入 |
| 条件反事实 | 原生 seed42、128 条成对请求 × 6 种输入 × C0/C2，共 1,536 |
| 教师强制 | 原生近目标−远目标 +.0820 [.0695,+.0952] nat/token |
| C2 极端目标跨端代理差 | P0 +1.2949 [1.1484,1.4319]，组成基线 P1 +1.4819，P0−P1 −.1870 [−.3010,−.0634] eV/atom；两端都合理 n=70 |
| 低维计划 | 节点桶 NLL 改善 .1302 nat，边密度 .2172 nat，等容量同族对照一致 |
| 实际资源 | 单张 H20 GPU3，270.141 s / 0.075039 GPU·h；CPU 24-worker 重构墙 421.98 s |
| 归档 | 35 个外部冻结输入 SHA 复查一致，16 个张量 NPZ，797 个合理端点有结构文件，20 个候选和 17 项文献 |

C2 的端点、闭合和几何折衷可作为论文的核心算法实验。P40 使用单训练 seed 的生成和代理模型，历史 C2 判定与三 seed 证据照原文。 [最终决策与 23 个问题](reports/P40_decision.md) · [P16](../P16_constraint_validation/reports/P16_decision.md) · [P30](../P30_constrained_curriculum/reports/P30_decision.md)

## 交付

- [条件路径与分层响应](reports/P40_condition_path_audit.md) · [反事实条件比较](reports/P40_counterfactual_condition_analysis.md) · [数据、混杂与计划](reports/P40_condition_data_audit.md) · [冻结诊断与耗时](reports/P40_frozen_model_diagnostic.md)
- [条件表示文献](reports/P40_conditional_representation_survey.md) · [层次化文献](reports/P40_hierarchical_generation_survey.md) · [历史去重](reports/P40_historical_failure_dedup.md)
- [20 个候选与前五](reports/P40_top_candidates.md) · [两条网络设计](reports/P40_architecture_proposals.md) · [预算](reports/P40_resource_estimation.md) · [P41 停止规则](reports/P40_P41_execution_plan.md) · [最终决策](reports/P40_decision.md)
- [逐实验单元 CSV](reports/P40_experiment_summary.csv) · [全部请求及状态](data/all_request_outcomes.csv) · [原始文件定位与 SHA](data/generation_gpu_receipt.json) · [重构端点定位](data/reconstruction_receipt.json)
- [逐层 NPZ SHA 与样本定位](data/teacher_probe_receipt.json) · [冻结输入和权重 SHA](data/frozen_inputs.json) · [预设规则](config/design.md) · [结构计划判据](config/analysis_thresholds.md)
- [归档核对](data/archive_verification.json) · [源码与分析](src/) · [SHA256SUMS](SHA256SUMS)

生成原始记录以每组 raw.json 保存，重构记录为 outcomes.json。表中失败值为空时保留 Sample ID 和原因；结构相对于相应组的 evaluation 子目录解析。十二组按各条件单独去重，合计唯一数没有跨条件相加后解释为全局去重。工作缓存 runtime 和 Python 字节码不在交付 SHA 文件清单内。已有 P14–P39 文件以冻结输入清单复核，两个 P41 候选仅有设计。
