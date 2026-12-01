# P37 新颖性与证据边界

核查日期为 2026-11-23。在线采集学生自身轨迹并请专家在访问到的状态上给标签，已有 DAgger 和 GKD 先例。P36 已实现冻结 C2 的动态合法分布到无掩码同架构学生的离线蒸馏。P37 将这条监督放到当前学生的 C0 访问分布，在首违例的最后一个合法查询处截断，分别跟踪违法动作与各相位的概率质量。该构造在同初始化下有可审计的教师约束信号。[DAgger](https://proceedings.mlr.press/v15/ross11a.html) · [GKD](https://arxiv.org/html/2306.13649) · [P36](../../P36_constrained_decoding_distillation/reports/P36_soft_distillation_design.md)

最接近的已知研究是 SKIM。其学生 rollouts 仍在 grammar mask 下生成，教师和学生的 KL 都在合法集上归一化，部署保留外部语法。P37 学生按 C0 采样且训练保留非法词概率和梯度，目标是测量去掉外部 mask 后的有效唯一产出。Grammar-Aligned Decoding 还说明局部掩码策略和对完整输出全局合法性的条件分布有区别。P37 蒸馏的是冻结 C2 的逐步策略，合法性范围包括词法、节点寻址和覆盖预算，物理重构需要独立后端。[SKIM §4.2/式 13–16](https://arxiv.org/html/2611.07558v1) · [Grammar-Aligned Decoding](https://arxiv.org/abs/2405.21047)

可归档的技术内容是 SLICES 访问状态、完整学生概率及首犯停止的对齐实现。标准 GKD、JSD、温度蒸馏和语法屏蔽已有先验。K4 与 K3 同时改变轨迹来源和散度；仅相对 K3 的观察不能证明收益来自 exposure bias。普通 GKD 在两端同权重、无外加教师约束且同前缀时初始梯度为零。新颖性若要成立，仍需明确对照可用教师信号、在线 KL、相同 RFT 预算，并验证多 Seed 的端到端和等算力收益。有限文献检索不能证明全球首创。[本阶段结果](P37_decision.md)
