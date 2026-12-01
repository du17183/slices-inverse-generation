# P106 MatterGPT 第二创新点算法搜索

**STOP。21 个候选中没有算法同时满足原创性、可靠监督与等预算自由生成要求。** 本轮 compute-2 CPU，实际 GPU 开销 **0 GPU·h**。无新训练、生成、模型前向、重构、代理推理或 DFT。

【已直接核查】P104 同口径 1,800 条请求中，正常 EOS 1,777，原生周期图通过 1,738，合格单一 CIF 1,558，单元内合理 E3 唯一 1,557，共同库外 1,508。ALIGNN/P0 联合产出为 781/378，同时命中 344。少掉的 180 个单一端点中有 160 个参数化族，保留为未知三维结构类别。90 批、74.7 万已执行行步中，理论有效行步 37.58 万；这项工作量不等于墙钟节省。

【由数据推断】最值得查证固定 C2 语义下的端到端计算，但普通活跃行已是公开方法。将 C05 行压缩、C07 证书分流、C11 分组漂移作为三个可反证设计，正式入选 0。C2 保留第一创新候选，K2 作强训练基线，PRA 作结构引用适配，P96 作后端证据。P16 的 INCONCLUSIVE 和其他历史裁决原样保留。

## 文件导航

| 交付项 | 入口 |
|---|---|
| 最终决策、25 问 | [最终裁决](reports/P106_final_decision.md) |
| 历史与停止路线 | [总览](reports/P106_historical_experiment_matrix.md)、[CSV](reports/P106_historical_experiment_matrix.csv)、[登记](reports/P106_stopped_research_registry.md) |
| 真实瓶颈与漏斗 | [瓶颈](reports/P106_mattergpt_bottleneck_analysis.md)、[漏斗](reports/P106_generation_funnel_analysis.md)、[逐格 CSV](reports/P106_generation_funnel_analysis.csv) |
| 68 篇文献与 21 个候选 | [文献](reports/P106_literature_review.md)、[文献 CSV](reports/P106_literature_catalog.csv)、[候选](reports/P106_algorithm_candidate_catalog.md) |
| 去重与排序 | [去重](reports/P106_novelty_deduplication.md)、[可行性](reports/P106_candidate_feasibility.md)、[综合分](reports/P106_candidate_ranking.md) |
| 三项证伪设计和预算 | [实验设计](reports/P106_top3_experiment_designs.md)、[成本](reports/P106_compute_budget.md)、[建议](reports/P106_next_stage_recommendation.md) |
| 证据与校验 | [历史来源 SHA](manifests/P106_historical_experiment_manifest.csv)、[CPU 账本](logs/cpu_resource_ledger.csv)、[验收 JSON](manifests/delivery_verification.json)、[SHA256SUMS](SHA256SUMS) |

P23 与 P84 的独立证据未核查齐全。文献条目保留原文与已找到的正文定位。发表状态、正式消融/局限或官方代码未查实时明确标记；不将索引命中当做完整逐页复核。P106 档案解析遇到的 JSON、分隔符和脚本语法错误保留在日志中，复算更正仅发生在 P106。证据以已有独立队列为单位。
