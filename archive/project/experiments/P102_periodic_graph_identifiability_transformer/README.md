# P102 周期晶体结构可识别性

**STOP，P103 准入 0。** 199 个断连周期图的弧方阵全部满秩，仍有 3、6 或 9 个相对平移自由度。真正的几何唯一性缺测。整数周期子群有额外拓扑信息，对部分后端错误有诊断价值，但独立预测门槛未通过。

- 量化工作覆盖 199 参数族、48 回归、P96 历史 8,100 条、P101 7,500 条和 D20000。队列分别分析。
- 在 P101 原生接受留出集上，额外周期子群特征将 Logistic AUROC 从 0.9917 提到 0.9923。连通子集失败稀少，结果限定于 P96。
- 44 篇相关工作归档，包含方法或定理定位、作者、出版状态、实现入口及与本任务的区别。
- CPU 分析，0 GPU·h。

[最终裁决与 20 问](reports/P102_final_decision.md) · [199 图](reports/P102_199_graph_analysis.md) · [基线](reports/P102_identifiability_predictive_validity.md) · [候选](reports/P102_novelty_assessment.md) · [文献](reports/P102_literature_review.md) · [SHA256](SHA256SUMS)
