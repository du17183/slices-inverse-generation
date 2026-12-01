# P53 周期图关系联合预测 CPU 审计

运行于 compute-2，2026 年 11 月 25 日。目标是区分完整周期图等价、因果前缀等价及可学习的关系补全。只读复用了 P20/P29 的历史重构与匹配，P26/P27 的冻结晶体划分。0 GPU·h，无完整模型前向、训练、新结构生成或 DFT。

**CONDITIONAL GO。仅继续 CPU 验证，GPU Pilot 未放行。** 7,788 个认证替代视图均恢复唯一映射，142,645 次后缀扰动中输入零变化。第 8 条边后的 R2 节点对补全宏平均 AP 从 0.6297 升至 0.7648，配对差 +0.1351，95% CI [0.1205, 0.1501]。只有 202/7,788 个视图（2.59%）在预定早期事件之一共享相同已提交边，低于 15% 准入门槛。R1 完整周期关系集合在 235 个留出晶体中无一精确命中。

## 报告

- [最终判定](reports/P53_decision.md) · [预注册门槛](reports/P53_preregistered_cpu_gate.md) · [实验汇总](reports/P53_experiment_summary.csv)
- [历史机制](reports/P53_historical_mechanism_audit.md) · [官方接口](reports/P53_periodic_graph_representation.md) · [历史等价视图](reports/P53_equivalent_serialization_audit.md) · [固定槽位周期证书](reports/P53_periodic_graph_canonicalization.md) · [逐视图统计](reports/P53_equivalence_statistics.csv)
- [关系目标](reports/P53_relation_prediction_objective.md) · [集合损失](reports/P53_relation_loss_design.md) · [机制区别](reports/P53_mechanism_novelty_analysis.md) · [因果前缀](reports/P53_causal_prefix_audit.md) · [标签隔离](reports/P53_future_information_leakage.md) · [一致性](reports/P53_serialization_invariance.md)
- [信息量](reports/P53_relation_information_value.md) · [CPU 探针](reports/P53_cpu_probe_results.md) · [文献证据](reports/P53_literature_audit.md) · [可主张贡献](reports/P53_novelty_audit.md) · [架构准入](reports/P53_candidate_architecture.md)

源 CIF、关系三元组、节点/边槽映射、基与图像变换、历史失败、输入前缀、独立监督、逐候选预测和统计 JSON 集中在 data/。已读冻结件的 [输入 SHA](data/input_sha256.json) 和 [源码版本](data/source_versions.json)另存。原始 [任务](data/protocol.md)、[预检](logs/preflight.log) 与 [交付 SHA256](SHA256SUMS) 可独立核查。失败记录位于 data/attempt_001/ 和 data/attempt_002/。

在 compute-2 复算先 source src/env.sh。依次以环境 Python 运行 src/audit53.py、src/prefix53.py、src/probe53.py 和 src/reports53.py。辅助测试入口为 src/contracts53.py。生成报告后可依次运行 src/sensitivity53.py、src/r3_prior53.py 和 src/verify53.py，前两项追加描述性诊断。参阅 [交付校验](data/verification.json)。脚本重写本目录内的派生数据，历史文件保持只读。
