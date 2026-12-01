# P15 MatterGPT 周期图失败与结构约束对照

**CONDITIONAL GO，建议独立确认结构收益。** P14 的 900 条请求已完整对账。396 条未覆盖失败均能在生成 token 中复核。其中 127 条声明了超出索引词表的节点，269 条的节点可寻址，但到 EOS 时仍有节点未被边引用。少量解析器宽松读入已在独立测试复现，与这 396 条失败的端点记录无冲突。训练与采样的因果分摊仍为 **INCONCLUSIVE**。

| 对照 | 全节点覆盖 | 图校验通过 | 合理三维结构 | 代理性质命中 |
| --- | ---: | ---: | ---: | ---: |
| C0 原采样 | 18/60 | 17/60 | 17/60 | 3/60 |
| C1 只拦未覆盖时的 EOS | 26/60 | 25/60 | 24/60 | 5/60 |
| C2 词法与覆盖预算 | 60/60 | 57/60 | 50/60 | 5/60 |
| C3 C2 加原生图终止检查 | 60/60 | 60/60 | 53/60 | 5/60 |

每种策略各含形成能、带隙及联合条件 20 条。代理命中以全请求为分母，联合请求须同时命中两项。C2 相对 C0 的合理结构率差为 +55.0 个百分点，固定 checkpoint 配对 95% CI [41.7, 66.7]。C3 为 +60.0 个百分点，[48.3, 71.7]。C1、C2、C3 都达到小样本扩大门。C1 是最简单的 EOS 消融，C2 是下一轮优先的实用强对照。C3 的生成时间较 C2 多约 26%，额外取得 3 条合理结构，代理命中数相同。所有约束臂均无死前缀。代理命中差的区间包含零。

## 报告

1. [未覆盖节点、900 样本对账及真实示例](reports/P15_uncovered_node_analysis.md)
2. [原生语法、校验机制和反例](reports/P15_slices_grammar_audit.md)
3. [九个 checkpoint 的 EOS、似然及采样诊断](reports/P15_sampling_diagnosis.md)
4. [八臂对照、每组结果、区间、失败和耗时](reports/P15_constraint_decoding_experiment.md)
5. [论文位置与后续决策](reports/P15_decision.md)
6. [逐 checkpoint 与汇总 CSV](reports/P15_experiment_summary.csv)

## 复核

原 checkpoint 的 140 条 P14 请求逐 token 完全复现。CPU 语法回放以 2,379 条开发序列和 324 条历史原生通过序列检验，零误剪。compute-1 GPU 3、4 作业合计 0.1087 GPU·h，退出后两卡均无计算进程。全部 480 条 pilot 请求及其终态已校验。P14 封存清单前后通过，后验记录为 5,715 文件。历史模型权重、生成输出和结论随原目录保存。

[冻结对照](configs/pilot.json) · [900 样本账本](data/P15_sample_ledger.jsonl) · [396 图证据](data/P15_uncovered_nodes.csv) · [真实生成与评价](runs) · [验收账本](logs/archive_verification.json) · [P14 后验校验](logs/p14_integrity_after.log) · [P15 SHA256](SHA256SUMS)

`runtime/` 保存临时工作目录和可复用缓存，归档 SHA 不含该目录。
