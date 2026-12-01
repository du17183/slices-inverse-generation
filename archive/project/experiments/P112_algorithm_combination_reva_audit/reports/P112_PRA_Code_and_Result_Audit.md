# PRA-MLE 源码与结果

【直接核查】角色表区分元素声明、端点数字、周期平移和 EOS。full_state 从可见前缀累计声明数 n、事件 phase 与合法状态。指针只在 n>0、前缀合法、没有等待周期平移的位置启用。对第 j 个声明位置 d_j，键 k_j=W_k h_{d_j}，查询 q_t=W_q h_t，维度 96。用 q_t k_j/√96 对已声明节点打分。没有 Value 或独立图记忆读出。键在对应声明槽写一次。门 σ(g) 混合指针概率和原始词表概率，按声明序号映射回固定 Token ID。C2 再限制可抽取动作。合法节点选错后，下一步使用所选端点，错误可能传入后续边构建。没有自动纠错分支。

融合后的主头仅使用既有下一 Token CE，没有附加 Pointer loss 或人工标签。PRA-K2 的 t+2 分支从因果融合状态出发，用原词表投影，未来端点角色尚未可见，辅助不启用指针。P112 的 CPU 轨迹按实际视图从头推导 41,694 个端点标签，检查索引与合法集。生成时不存在唯一参考下一边，因此错误诊断限定于已知参考前缀和数值等价测试。[原声明状态与位置](../../P92_structured_transformer_architecture/src/models92.py#L43) · [概率与缓存](../../P92_structured_transformer_architecture/src/models92.py#L159) · [组合](../../P93_pra_k2_synergy_validation/src/combination.py#L8) · [视图端点标签](../data/REVA_pointer_labels_cpu.csv)。

P92 单 Seed 结构和形成能联合指标方向相反。P93 三 Seed 经 P96 复算，固定 C2 下 PRA-MLE 对 MLE 合理唯一 +3.47 pp，Seed 95% [0.92,6.02]；库外 +4.00 pp [1.72,6.28]。P98 同权重开关的融合 Top-1 变化很小，长引用裸头表现弱，开门时 V 位真值概率可能下降。生成收益不能唯一归因于引用预测精准度。P97 多目标 PRA-K2 对 K2 属性联合仅 +0.42 pp，Seed 区间跨零；PRA-MLE 推理时间高约 17.57%，合理唯一每分钟低 11.12%。本轮缓存接线另行计时。

SLICES 的声明槽到数字内容、作用角色和周期图适配比直接复用 MTP 更具体。门控融合接近已有 Pointer-Generator。论文可记为任务适配与消融，独立第二算法仍需在控制成本后证实额外结构信息来源。

[P98 逐 Seed 结构](../../P98_pra_algorithmic_novelty_audit/reports/P98_three_seed_structural_benefit.md) · [端点开关](../../P98_pra_algorithmic_novelty_audit/reports/P98_pointer_functional_analysis.md) · [多目标](../../P97_multitarget_pra_k2_validation/reports/P97_final_decision.md) · [新 B2 CPU 门](../manifests/B2_CPU_gate.json)。
