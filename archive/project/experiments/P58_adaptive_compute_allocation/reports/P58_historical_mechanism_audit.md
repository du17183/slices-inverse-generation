# 历史机制审计

【已直接核查】以 P56 已封存的 P14–P55 阶段清单作目录索引，读取下列直接相邻机制的源码、判定和候选记录。原历史判定保留。其余阶段主要是条件架构、课程、数据、损失、预训练或 MTP 训练，对本研究主要提供已冻结的权重、数据和公平比较约束。 [P14–P55 阶段账本](../../P56_innovation_discovery/historical_audit/stages.tsv) · [核验文件清单](../manifests/coverage_sources.csv)

| 历史 | 代码决策变量 | 和本轮关系 |
|---|---|---|
| P28 FUDGE / DMBR | 下一 Token 的前缀判别器加权，或固定池的结构共识选择 | 动作目标是 logits 或固定池代表，不提供付费后按三维反馈追加 Prefix 的数据。 [判定](../../P28_fudge_mbr/reports/P28_decision.md) |
| P30 C2 | 原生语法、动态端点、覆盖预算和缓存，另测 worker 吞吐 | C0/C2 合法集合是固定对照，24 worker 保留。C2 的几何分布集中是历史护栏边界。 [判定](../../P30_constrained_curriculum/reports/P30_decision.md) |
| P31 DPP / DPO | 既有池质量—多样性矩阵择优，或偏好训练 | DPP 在固定池可作终端强对照，不能决定继续生成的边际供给。 [源码](../../P31_dpp_dpo/src/select31.py) |
| P32 MRT / DBS | 风险目标训练，带组惩罚的多束候选 | 同一步并行维持束并按 token 得分排序。其 64 Token 签名 CPU 门未过。 [判定](../../P32_mrt_graph_dbs/reports/P32_decision.md) |
| P33 投机 | draft 提议、target 精确接受和状态回滚 | 物理 forward 减少、Token/s 增长仍可能输端到端。本轮固定原采样器。 [判定](../../P33_exact_speculative_decoding/reports/P33_decision.md) |
| P34 MAP-Elites / GRPO | 描述子网格归档/变异，或可验证奖励训练 | 现有归档已按结构空间覆盖，本轮既不建网格也不改生成分布。 [源码](../../P34_mapelites_grpo/src/archive34.py) |
| P38/P39 EOS | 预选/自然 EOS 边界的一停一续与 重抽对照 | P38 强制首 token。P39 B1 提供两个天然后缀，不能估计多次反馈或一般 Prefix 效应。 [P38](../../P38_token_level_diversity_attribution/reports/P38_decision.md) · [P39](../../P39_eos_boundary_branching/reports/P39_decision.md) |
| P46/P55 | 标准 K=2 模型与固定逐步约束压力归因 | P46 轨迹是一个请求一个走完的候选，P55 给逐位置状态而不提供新动作或独立成本。P55 不支持预设约束压力为核心信号。 [P46](../../P46_mtp_k2_replication/reports/P46_decision.md) · [P55](../../P55_constraint_triggered_mtp/reports/P55_decision.md) |
| P56 | 固定池重构排序、64 Token 单次续写槽位模拟，另写有继续价值的 C3 | 诊断须超过已有简单成本排序。已有 C3 思路不作为 P58 首创。 [源码](P58_P56_budget_reaudit.md) |
| P57 | GA-SRM 改变预测骨干上的残差记忆，证明工程寻址 | P57-B 已 STOP。本轮 P58 为同编号的新推理课题。P57-B 的固定前缀 microbench 与读取日志不提供对同一前缀开放式生成。 [P57-B](../../P57_grammar_addressed_ssm_memory/P57B/reports/P57B_decision.md) |
