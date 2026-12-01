# P58 新颖性裁决

【已直接核查】P56 已提出以新增合理唯一产出计算继续价值的 C3 草案，并记录该机制的数据阻塞。它实际部署于历史回放的部分是按前缀估计合理率/成本、静态排序、密度队列和单次固定位置槽位筛选。因此仅比 P56 多写一次分数更新，无法构成第二核心算法。 [P56 源码](../../P56_innovation_discovery/src/adaptive.py) · [P56 C3](../../P56_innovation_discovery/reports/P56_adaptive_search_candidates.md)

【由数据推断】可以区别于既有 P56 实验的研究对象，是保持原始 SLICES 合法动作集合、在实际可恢复前缀上分配新增生成，且用已完成三维重构/匹配返回的即时新增唯一性更新下一轮动作。DORA 已覆盖方向级 rollout 预算，Text2Cypher 已覆盖结构任务的分阶段执行反馈，BMA-GAI 已覆盖昂贵验证动作的效用分配。P58 可诚实描述为面向晶体结构的算法适配和实验假设。现有回放未识别联合生成策略或证明超越强基线的端到端收益，无法立为第二核心创新。 [DORA](https://arxiv.org/abs/2506.15707) · [Text2Cypher](https://arxiv.org/abs/2609.02324) · [BMA-GAI](https://arxiv.org/abs/2609.34322)

【由数据推断】跨前缀的唯一性奖励耦合，缓存占用与批处理使成本依调度而变。固定成本独立臂、静态候选池子模性、GPU token 成本线性都不能直接外推为本问题的最优性或加速保证。 [预注册](P58_preregistered_analysis.md) · [预算回执](P58_budget_policy_comparison.md)
