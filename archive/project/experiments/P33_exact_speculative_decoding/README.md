# P33｜SLICES 约束下的精确投机解码

**分布与回滚 PASS。Token 推理工程 CONDITIONAL GO。端到端放行和论文独立算法 STOP。**

- **精确性。** 36 个参考案例保存完整 p/q、logits 与合法集合。每个案例及每种 draft 各 20 万次单步抽样，并用 4 万条/臂验证可枚举完整序列。CPU/H20 的真实批量 verifier 都通过 314 位置的核对，GPU 概率 TV 最大 \(9.09\times10^{-7}\)，支持集差异 0。
- **草稿。** P27 训练组限定建表。D0 N-gram 的离线单步目标重叠 62.01%，D1 加周期图统计后为 58.92%。
- **GPU。** 批量 8 时 D0 K=2 达 1,125.6 Token/s，普通首 EOS 停止 C2 为 894.8。物理目标前向 457 对 702，每次前向提交 9.64 对 4.67 个 Token。两组提交 4,404 对 3,275 个 Token，固定请求数的解码墙钟约 3.91 对 3.66 秒。
- **端到端。** 各 48 请求，D0 得到 43 个合理唯一结构，普通 C2 得到 45 个。实际墙钟 21.22 对 19.09 秒，产出 121.60 对 141.47 个/分钟。单次小规模试点支持停止扩展，已有精确实现可归档为工程结果。
- **论文边界。** 已有 XGrammar 等实现逐位置 mask、草稿遍历和回滚。P33 适配了 SLICES 端点和覆盖状态。本次结构草稿和端到端速度均未提供可用的独立算法增量。

| 内容 | 交付 |
|---|---|
| 基线和原方法 | [C2 状态审计](reports/P33_c2_state_audit.md) · [原始方法审计](reports/P33_speculative_source_audit.md) |
| 算法与草稿 | [精确采样](reports/P33_exact_speculative_algorithm.md) · [草稿比较](reports/P33_draft_model_comparison.md) |
| 分布与事务 | [分布验证](reports/P33_distribution_equivalence.md) · [Parser/KV 回滚](reports/P33_parser_kv_rollback_audit.md) |
| 性能 | [在线接受](reports/P33_acceptance_rate_analysis.md) · [Token 吞吐](reports/P33_token_throughput.md) · [端到端吞吐](reports/P33_end_to_end_throughput.md) |
| 裁决 | [现有方法重叠](reports/P33_novelty_analysis.md) · [判定](reports/P33_decision.md) · [汇总 CSV](reports/P33_experiment_summary.csv) |
| 复查 | [协议](config/user_protocol.md) · [冻结设计](config/design.json) · [所有数据](data/) · [逐请求结果及端点](runs/) · [日志](logs/) · [SHA256](SHA256SUMS) |

运行位于 compute-1 GPU 3，持卡约 0.0748 GPU·h，释放检查通过。无参数更新。适用范围为冻结 MatterGPT eform checkpoint 和本次小规模请求组。端点为 NequIP/原冻结评价口径。
