# 相对 C2、K2 和 PRA 的独立性

| 现有机制 | 已直接核查的作用 | 检查潜在重复与区分方式 |
|---|---|---|
| C2 | 推理期限制词法、动态节点引用、图闭合预算及 EOS，原生图检查由后续验收记录 | 结构等价训练可重分配合法序列间的概率。同一 C2 支持内预测一致性才可能新增，单纯惩罚非法质量或补 EOS 无法作为独立增益。 |
| 标准 K2 | t+2 额外训练目标，正式采样继续主头，P83 等时未建立独立普遍收益 | 等价训练关注不同表示，rollout 关注实际前缀。必须使用固定 K2 竞争对照，训练加开销也要在相同计算下比较。 |
| PRA | 从已有历史节点做受合法端点约束的引用评分、同主词表融合 | 对齐的表示可改善被引用对象身份，但任何复做指针或融合 gate 被 P100/P101 先例覆盖。测试需把端点排名改善和最终 E3 产出分离，保持既有 PRA 或放到独立对照。 |
| P96 | 修复断连图的几何后端，区分唯一端点、参数化族、数值或几何失败 | 统一后端。重构变化或同图几何二义性不能给等价/rollout 训练提供直接奖励归因。 |

【已直接核查】P82 形成能大数据/K2 结果仍是 INCONCLUSIVE。P83 等时主结果 K2−MLE +0.33 pp，训练 Seed CI [−28.46,+29.13]，标准 K2 是对照。P93 在冻结 C2 下，PRA-K2 相对 K2 的 ALIGNN-联合差 +1.93 pp，Seed CI [1.65,2.22]，低于历史 +3 pp 主门；该次 P93 交互量 +0.13 pp，Seed CI [−4.89,5.16]。P101 NIAM 的局部指针未传递到冻结融合与最终产出。两类拟议训练目标在定义上都不同于 C2/K2/PRA，当前没有结果证明实际增量独立。

历史 P93 三个训练 Seed 9301/9302/9303，冻结 eform −1.00±0.35 eV/atom，温度 0.9、top-k 50、top-p 0.9、窗口 415。本轮尊重各时间点的 cohort 和固定规则，不把 P29、P82、P93 的检查点、属性及标签合并计算。任何正式比较遵从项目三 Seed 及分解统计要求，保持每臂 C0 和 C2 独立分母。属性代理结论只在冻结评价口径内成立。

[P82](../../P82_large_scale_conditional_control_replication/reports/P82_final_decision.md) · [P83](../../P83_k2_equal_budget_independent_validation/reports/P83_final_decision.md) · [P93 协议](../../P93_pra_k2_synergy_validation/reports/P93_protocol.md) · [P93 裁决](../../P93_pra_k2_synergy_validation/reports/P93_final_decision.md) · [P96](../../P96_component_aware_backend_repair/reports/P96_final_decision.md)
