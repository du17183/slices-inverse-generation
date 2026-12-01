# P100 节点身份与角色条件查询

**机制级 GO，限 NIAM。** 相比同参数控制，独立测试的裸指针 Top‑1 提高 **+0.2140 pp**，95% Seed CI **[+0.1133,+0.3148]**，三个 Seed 的 NLL 都下降。相对直接重训 Q/K 的 B0 为 **+0.5465 pp**。原 Gate 读出几乎没有把增益传到最终端点分布。RCRQ 留出未超过同参数控制，ICRA 的联合开发门未通过。

## 报告

| 项目 | 文件 |
|---|---|
| 总结 | [裁决和 20 问](reports/P100_final_decision.md) · [P101 准入](reports/P100_next_stage_recommendation.md) |
| C2 与原始采集 | [C2 概率流](reports/P100_c2_probability_flow_audit.md) · [数据准入与采集](reports/P100_raw_probability_capture.md) · [捕获清单](reports/P100_probability_manifest.csv) |
| 机制及训练 | [NIAM](reports/P100_node_identity_mechanism.md) · [RCRQ](reports/P100_role_conditioned_query.md) · [冻结训练](reports/P100_frozen_backbone_training.md) |
| 独立结果 | [概率与排序](reports/P100_probability_ranking_analysis.md) · [分层](reports/P100_stratified_mechanism_analysis.md) · [逐 Seed 效应](reports/P100_seed_level_results.csv) |
| 资源与论文 | [成本](reports/P100_compute_cost.md) · [相关工作与创新界线](reports/P100_algorithmic_novelty_assessment.md) |
| 复核 | [配置](manifests/analysis_config.json) · [历史输入 SHA](manifests/input_hashes.csv) · [权重祖先](manifests/ancestry_verification.json) · [源文件 SHA](manifests/source_hashes.csv) · [验证记录](manifests/verification.txt) · [节点身份表](manifests/node_manifest.csv.gz) · [盲测锁](manifests/heldout_lock.json) · [输出 SHA](SHA256SUMS) |

采用 compute-2 物理 GPU 0、6 共享。采集、冻结子模块训练和独立教师前缀测试以外，其余均为 CPU 文件与统计处理。持卡保守累计 0.054123 GPU·h。独立测试每 Seed、每臂 200 个结构，共 16,042 个端点。同一批结构在训练 Seed 间用于配对。
