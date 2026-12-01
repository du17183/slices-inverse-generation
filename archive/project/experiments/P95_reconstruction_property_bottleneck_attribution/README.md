# P95 晶体重构与属性控制双瓶颈归因

**裁决：单列 CPU 重构后端工程验证。真实形成能控制仍为 INCONCLUSIVE。P96 未启动。**

- 【已直接核查】对齐 P92/P93 的 8,100 条历史请求。P93 有 199 条通过原生终止检查的断连图，无一写出 CIF。194 个矩阵异常均符合 P74 的尺寸签名。
- 【已直接核查】PRA-MLE 相对 MLE 多写出 54 个 CIF，PRA-K2 相对 K2 多写出 45 个。按固定后端漏斗分解，断连图减少分别计入 49 和 22 个。另一后端上的结构收益当前无法识别。
- 【已直接核查】封存 48 条历史 SLICES 并各回放两次。24 条历史成功输入的两份 CIF 均与历史 SHA 相同，24 条历史失败输入均复现终态。正式回放保留原 CPU 几何力计算，禁用独立的终态 OAM-L 能量评分。
- 【由数据推断】PRA 扩大库外结构池，ALIGNN 在该池内的条件命中率没有同步提高。P92/P93 对应端点缺独立 DFT 标签，属性控制幅度及模型内部归因仍待独立验证。
- 【已直接核查】实际 GPU 用量为 0 GPU·h。未调用 Transformer 训练或生成。环境级管理查询、初次中止和分批启动均保留日志。持久批墙钟和各样本 CPU 时间的口径见资源账本。

## 报告

| 内容 | 文件 |
| --- | --- |
| 最终裁决、6 张汇总表、20 个问题 | [最终报告](reports/P95_final_decision.md) |
| 请求身份与历史归档 | [证据链核验](reports/P95_data_integrity_audit.md) |
| 逐阶段生成和重构 | [漏斗分析](reports/P95_generation_funnel_analysis.md) |
| 断连矩阵、缺格基和 GFN-FF | [重构失败归因](reports/P95_reconstruction_failure_attribution.md) |
| 两次 CPU 回放和精度复核 | [配对重构回放](reports/P95_paired_reconstruction_replay.md) |
| 模型分布与后端兼容性 | [结构增益归因](reports/P95_model_vs_backend_attribution.md) |
| 属性分母、分布与代理分歧 | [属性条件分析](reports/P95_property_conditioning_attribution.md) |
| 模型条件注入和已有干预 | [内部条件路径](reports/P95_internal_condition_path_analysis.md) |
| 模型、评价、训练覆盖缺口 | [瓶颈边界](reports/P95_model_evaluator_data_bottleneck.md) |
| 可单独验证的 CPU 修复 | [后端工程门](reports/P95_reconstruction_backend_recommendation.md) |
| 候选方向和 P96 准入 | [下一步决策](reports/P95_next_algorithm_recommendation.md) |

## 数据和核验

- [8,100 条请求索引](reports/P95_unified_request_index.csv) · [逐级漏斗](reports/P95_recomputed_funnel.csv) · [错误目录](reports/P95_reconstruction_error_catalog.csv)
- [96 条回放明细](reports/P95_reconstruction_replay_results.csv) · [属性分布](reports/P95_property_distribution_results.csv) · [代理分歧](reports/P95_evaluator_disagreement.csv)
- [输入来源与 SHA256](reports/P95_evidence_provenance.csv) · [回放名单](manifests/replay_roster.json) · [CPU 账本](manifests/cpu_resource_ledger.json)
- [分析合同](manifests/analysis_protocol.md) · [回放能量边界](manifests/replay_energy_boundary.md) · [验收结果](manifests/verification.json) · [输出 SHA256SUMS](SHA256SUMS)

回放收据、弧矩阵和 CIF 在 `replay/`。初次启动中止证据在 `replay_preflight_interrupted/` 与 `logs/`。SHA 清单包括交付数据、回放证据、脚本和日志。运行时目录 `runtime/` 包含本次复制的已有模型缓存及临时文件，其模型身份列在输入来源表。
