# P65｜属性代理、新颖性与生成收益归因

**评价证据 INCONCLUSIVE。第二创新点优先申请 TLS 三训练 Seed 复验。** P65 完成 18,000 条封存请求的原始数据复核、23,583 个结构的参考库审计、冻结 P0 的 CPU 留出检验及 4,000 次重新配对去重。GPU 使用 0，新增 MatterGPT 前向、生成、训练、弛豫和 DFT 均为 0。新增 P0 CPU 单点 2,795。P64 与 P63 历史封存通过复核。

| 结论 | 数字与证据 |
| --- | --- |
| P0 确有结构响应 | 【已直接核查】项目 Val/Test MAE 0.18462/0.18608 eV/atom。外部重复组成队列 MAE 0.30661，组成基线 0.28481。外部同组成能差 >0.01 的 664 组排序正确率 95.69%，95% CI [94.22%, 97.08%]。>0.10 的可用对为 0。 |
| 代理命中未达到独立属性验证 | 【已直接核查】目标 −1.0、半宽 0.35 时，项目 Test precision/recall 70.31%/90.00%，外部为 54.61%/65.49%。【未核查】真实生成候选 DFT 标签与 P0 上游训练去重。 |
| 旧库覆盖本地谱系，扩展库改变量级 | 【已直接核查】旧库覆盖 1,903/1,903 个可核实 P64 监督结构，覆盖跨谱系 23,583 并集的 8.07%。完整公开预训练语料未知。 |
| Frozen T=1.08 是强推理对照 | 【已直接核查】C2 库外唯一 +2.60 pp，扩展库 +2.53 pp。旧库联合产出 −0.53 pp，代理命中 −1.53 pp，两者区间跨零。 |
| K2 代理命中收益存在归因缺口 | 【由数据推断】C2 代理命中 +7.80 pp，联合 +2.67 pp。精确组成匹配只覆盖约 8–9%，三 Seed 区间均跨零，尚无法证明结构级条件收益或定量组成归因。 |
| WiSE-FT 没有独立算法放行证据 | 【由数据推断】相对 Frozen，C2 旧库外 +0.87 pp、联合 +0.27 pp，低于历史 +3 pp 门槛。扩展库联合 −0.07 pp。相对高温与早停的结果没有 Pareto 支配。 |

## 报告索引

- [最终决策与全部 24 个问题](reports/P65_research_decision.md) · [下一阶段排序](reports/P65_next_research_ranking.md)
- [历史逐臂复核](reports/P65_historical_result_audit.md) · [指标口径与证据边界](reports/P65_evidence_boundary.md) · [36 格逐臂 CSV](reports/P65_experiment_summary.csv)
- [P0 架构](reports/P65_P0_architecture_audit.md) · [形成能溯源](reports/P65_formation_energy_provenance.md) · [留出性能](reports/P65_P0_holdout_performance.md) · [组成基线](reports/P65_composition_shortcut_analysis.md) · [同组成排序](reports/P65_same_composition_ranking.md) · [命中可靠性](reports/P65_proxy_target_hit_reliability.md)
- [参考库](reports/P65_reference_library_audit.md) · [训练暴露与覆盖](reports/P65_training_exposure_coverage.md) · [等价定义](reports/P65_novelty_definition_audit.md) · [新颖性重算](reports/P65_novelty_recalculation.md)
- [温度归因](reports/P65_temperature_effect_attribution.md) · [K2 组成偏好](reports/P65_K2_composition_bias.md) · [三目标条件响应](reports/P65_conditional_generation_audit.md) · [固定组成比较](reports/P65_composition_matched_analysis.md) · [WiSE-FT](reports/P65_wiseft_effect_audit.md)
- [配对重抽](reports/P65_statistical_reaudit.md) · [实际效应和开销](reports/P65_effect_size_analysis.md)

## 完整性与执行记录

- [用户任务原文](manifests/user_protocol.md) · [起始分析合同](manifests/audit_contract.md) · [输入 SHA](source_audit/input_files.csv) · [交付 SHA256SUMS](SHA256SUMS)
- [逐请求原始记录身份、端点及几何关系](statistics/cells) · [P64 读前](logs/p64_sha256_before.txt) · [P64 读后](logs/p64_sha256_after.txt) · [P63 复核](logs/p63_sha256_after.txt)
- [compute-2 CPU 环境记录](source_audit/cpu_execution.json) · [统计回归](logs/resample_regression.log) · [主机偏离记录](logs/reference_probe_host_deviation.txt)。早期参考库探针在 compute-1 CPU 执行，随后在指定 compute-2 独立复跑，两个产物逐字节一致。统计脚本初次折名、图探针 JSON 类型和端点 token 截断调整的记录全部保留在 logs，修订后的输出重跑再封存。
