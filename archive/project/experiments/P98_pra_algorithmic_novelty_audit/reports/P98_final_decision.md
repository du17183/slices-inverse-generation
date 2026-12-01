# P98 最终裁决

**CONDITIONAL GO，将 PRA 保留为 L2 的 SLICES 结构化任务适配。现阶段第二核心算法创新不放行，PRA-K2 保留为组合消融。** P93/P96 的收益出现在固定 C2、结构评价合同和形成能目标的比较中。四目标证据对 K2 的增量较小，P97 的单位推理时间产出更低。

## 表六 第二创新点

| 候选 | 算法原创性 | 实际结构收益 | Seed 稳定性 | 计算成本 | 论文价值 | 裁决 |
|---|---|---|---|---|---|---|
| PRA-MLE | L2，U/V 端点声明映射 | 合理唯一 +3.47 pp，[+0.92,+6.02]；库外 +4.00 pp，[+1.72,+6.28] | P93 三 Seed 同向，P97 分项另报 | P97 +17.57% 时间，合理唯一/分 −11.12% | SLICES 结构化概率读出与消融 | 保留为任务贡献 |
| PRA-K2 | L2＋K2 训练头 | P93 合理唯一 +3.20 pp，[+0.10,+6.30]；库外 +3.60 pp，[+1.32,+5.88]；P97 合理唯一 +1.29 pp，区间跨零 | P93 三 Seed 同向，P97 相同训练 Seed 上增量缩小 | P97 +17.47% 时间，合理唯一/分 −13.69% | 组合比较与权衡 | 不确立为最终模型 |
| V 端点合法质量保持校准 | 待证, 概率校准本身为诊断 | 无新结果 | 无 | 可只用归档检查，实际开销待测 | 区分词表校准与指针收益 | 仅留离线候选，未放行 P99 |
| 第二个改进方向 | — | — | — | — | — | 不入选 |

表一 [算法机制](P98_pra_algorithm_source_audit.md)。表二 [近邻机制对照](P98_mechanism_novelty_comparison.md)。表三 [三 Seed 结构](P98_three_seed_structural_benefit.md)。表四 [指针端点](P98_pointer_functional_analysis.md)。表五 [计算效率](P98_compute_value_analysis.md)。

## 逐项回答

1. **算法流程。** 双条件因果流 → 末层状态 → 词表 logits、声明键、查询与标量 Gate → U/V 可见节点 softmax → 固定编号词表散射融合 → CE 或 C2 后采样。 [源码审计](P98_pra_algorithm_source_audit.md)
2. **标准 Pointer Network。** Ptr-Net 直接输出编码输入的地址并使用加性打分。PRA 从同一序列的因果声明中按缩放点积选节点，映射回固定词表。 [原文](https://arxiv.org/html/1506.03134)
3. **Pointer-Generator。** 概率凸组合相同。PRA 把元素声明位置变换成一个数字词项。Pointer-Generator 复制词项，聚合重复源词，并可扩词表。 [原文](https://aclanthology.org/P17-1099.pdf)
4. **CopyNet。** CopyNet 以同一个归一化项合并 generate/copy 分数，还会把复制位置用于下一步 selective read。PRA 各支分别归一化，声明键没有此反馈。 [原文](https://aclanthology.org/P16-1154.pdf)
5. **节点身份。** 有显式的声明序号和位置映射。不同同元素节点有不同槽。各槽是主干上下文的投影，无独立学习的 ID embedding 或更新机制。 [源码审计](P98_pra_algorithm_source_audit.md)
6. **历史记忆。** 有独立分配的 key cache，增量声明时写一次。后续边不会更新它，无独立 Value。 [数据流](P98_pra_dataflow.md)
7. **动态候选。** 合法前缀中的已声明节点，最多 20 个，只在允许预测 U 或 V 时激活。 [概率审计](P98_pra_algorithm_equations.md)
8. **融合原创性。** 域特异性来自候选路由和声明到编号的映射。混合形式有前例，等级 L2。 [逐机制分级](P98_algorithmic_novelty_assessment.md)
9. **与 C2 的关系。** 有可寻址语义交集。C2 在推理限制合法支持并处理闭合预算，PRA 在模型内改变分布。P92 C0 是单 Seed 探索，三 Seed 存档不足以量化无 C2 的增量。 [C0/三 Seed 证据](P98_three_seed_structural_benefit.md)
10. **P96 后的收益。** 保留。两路合理唯一净增 52、48，库外净增 60、54，来自同一历史请求和几何证据。 [结构复算](P98_three_seed_structural_benefit.md)
11. **主要阶段。** 旧 CIF 净增 54/45 中，断连减少贡献 49/22。原生通过差 −1/+20，连通后端未写出减少 6/3。194 个形状异常是断连子集，修好构造后仍应识别为欠定。 [漏斗分解](P98_three_seed_structural_benefit.md)
12. **E2/E3。** 冻结匹配合同内两路 E2 平均多约 17.00/15.33 类，E3 多约 17.33/16.00 类。几何描述符均距下降。 [E2/E3 结果](P98_three_seed_structural_benefit.md)
13. **长距引用。** >96 Token 的裸 Top‑1 在 PRA-MLE→PRA-K2 为 9.13%→13.70%（按训练 Seed 等权；合并端点为 9.14%→13.70%）。相对于各自无 PRA 基线的融合 Top‑1 变化约 +0.09/+0.03 pp，缺少稳定改善的证据。 [指针复算](P98_pointer_functional_analysis.md)
14. **读出差距。** 裸头较弱，融合准确率整体高于裸头。与此同时，开门相对同权重关门的真值概率平均降低（尤其 V），逆序键也有损失。两项教师前缀诊断不能单独定位自由生成的因果机制。 [概率贡献](P98_pointer_candidate_analysis.csv)
15. **独立于 K2。** PRA-MLE 对 MLE 的合理唯一和库外改善在 3 个训练 Seed 上同向，固定 C2。 [配对结构结果](P98_three_seed_structural_benefit.md)
16. **组合额外收益。** P93 PRA-K2−PRA-MLE 合理唯一 +1.67 pp，[−3.41,+6.74]。ALIGNN 交互 +0.13 pp，[−4.89,+5.16]；合理唯一交互 −0.27 pp，[−5.24,+4.71]。未证实稳定协同。 [因子表](../../P93_pra_k2_synergy_validation/reports/P93_factorial_interaction_analysis.md)
17. **成本。** P97 比 K2 多 17.47% 时间，合理唯一约 556→480/分，库外约 523→452/分。以推理吞吐为目标，当前增量不足以抵消成本。GPU kernel 分项未测。 [成本表](P98_compute_value_analysis.md)
18. **第二创新点。** 现有版本 L2，适合写为任务适配与阶段消融。独立的 L3/L4 节点机制缺少数学与实验证据。 [论文措辞](P98_thesis_contribution_claims.md)
19. **针对性改进。** 先查 V 位在保持合法引用总质量时能否重新分配出可重复的真值概率收益。只保留这一项机制假设。 [候选与停止规则](P98_next_algorithm_recommendation.md)
20. **P99 决定。** 未放行训练或生成，只留一个归档离线候选。若无法精确恢复分量，各 Seed NLL 方向不一致，或无法论证独立机制，关闭该线。 [P99 门槛](P98_next_algorithm_recommendation.md)

P98 为 0 GPU·h。无模型 forward、训练、生成、重构、代理或 DFT。按附件执行的只读 nvidia-smi 查询未能读取当前执行上下文中的 NVIDIA 驱动。输入身份与封存清单见 [README](../README.md)。
