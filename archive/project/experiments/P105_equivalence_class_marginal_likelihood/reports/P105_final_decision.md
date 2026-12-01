# P105 最终裁决 · STOP

**真实全 E2 的重要性/变分提议 BLOCKED。有限视图边际数学成立，但与 P63 的已测目标重叠，未支持启动 P106。**

固定两视图平均 log mass 差 -0.94764 nats，三个训练 Seed 的 95% CI [-1.36538, -0.52991]。三 Seed 原序仍占主导。算术质量差对少量结构高度敏感，Seed 区间跨零。档案恢复与数值计算在 compute-2 CPU 完成，GPU 0。

## 表一 · 有限概率质量与集中度

| 模型 | 训练 Seed | K | 平均 Z_K（算术） | 平均视图概率 | 平均 r_max | 平均 N_eff |
| --- | --- | --- | --- | --- | --- | --- |
| MLE | 10401 | 1 | 3.365e-06 | 3.365e-06 | 1.000000 | 1.000000 |
| REVA | 10401 | 1 | 3.112e-06 | 3.112e-06 | 1.000000 | 1.000000 |
| MLE | 10402 | 1 | 4.216e-06 | 4.216e-06 | 1.000000 | 1.000000 |
| REVA | 10402 | 1 | 3.387e-06 | 3.387e-06 | 1.000000 | 1.000000 |
| MLE | 10403 | 1 | 4.931e-06 | 4.931e-06 | 1.000000 | 1.000000 |
| REVA | 10403 | 1 | 4.340e-06 | 4.340e-06 | 1.000000 | 1.000000 |
| MLE | 10401 | 2 | 3.365e-06 | 1.682e-06 | 0.998167 | 1.004134 |
| REVA | 10401 | 2 | 3.112e-06 | 1.556e-06 | 0.998637 | 1.003689 |
| MLE | 10402 | 2 | 4.216e-06 | 2.108e-06 | 0.999709 | 1.001203 |
| REVA | 10402 | 2 | 3.387e-06 | 1.693e-06 | 0.999725 | 1.001147 |
| MLE | 10403 | 2 | 4.931e-06 | 2.465e-06 | 0.999585 | 1.001600 |
| REVA | 10403 | 2 | 4.340e-06 | 2.170e-06 | 0.999609 | 1.001525 |
| MLE | 三 Seed | 4/8 | NOT AVAILABLE | — | — | — |
| REVA | 三 Seed | 4/8 | NOT AVAILABLE | — | — | — |

## 表二 · 估计器

| 估计器 | 目标 | q | 无偏/精确 | 方差 | 计算 | 能否训练 |
| --- | --- | --- | --- | --- | --- | --- |
| Exact enumeration | certified finite diagnostic scopes | not needed / finite uniform known | exact with all probabilities | 0 | 24 / 6960 terms | diagnostic only |
| Finite-view sum | known target subset | not needed | exact on K observed, lower bound for full | 0 on subset | K distinct sequence scores | differentiable; P63 prior and concentration |
| Importance Sampling | target with computable full support | P104 two only | unbiased Z with full support; biased log | chi-square per draw / K | K draws and probability scores | full E2 BLOCKED |
| Stratified IS | known disjoint partition | per stratum must be normalized | unbiased Z with full strata | sum of stratum variances / counts | allocation and view scores | true complete strata BLOCKED |
| SIS/SMC | complete prefix state model | no exact real proposal | Z unbiased only under valid kernels/resampling | degeneracy possible | particles*steps | conditional theory |
| AIS | defined bridge and base measure | not certified for full E2 | normalizing ratio for valid kernels | mixing dependent | transition kernels and repeated scores | BLOCKED |
| Variational ECML | full or known finite domain | uniform finite, full unknown | bound lower than log target | score estimator variance | q and model updates | fixed q duplicates REVA; learn q BLOCKED |
| REVA | expected NLL over known training views | uniform within finite group | unbiased estimate of that mean NLL | per-view gradient variability | one sequence/group per update | existing history STOP |

## 表三 · 概率估计质量

| 域 | 方法 | K 抽取 | 平均 ESS | 相对方差 | log 偏差 | 质量覆盖 |
| --- | --- | --- | --- | --- | --- | --- |
| P104_FINITE_TWO_VIEW | Uniform | 8 | 4.038 | 0.12473 | -1.04525 | 1.000e+00 |
| P104_FINITE_TWO_VIEW | Edge-order conditional | 8 | 4.038 | 0.12473 | -1.04525 | 1.000e+00 |
| P104_FINITE_TWO_VIEW | Structure-aware | 8 | 5.846 | 0.04925 | -0.07253 | 1.000e+00 |
| SYNTHETIC_FULL_SCOPED_GL3_MISSING_MODE | Uniform | 64 | 63.277 | 106.57025 | -4.49849 | 1.000e+00 |
| SYNTHETIC_FULL_SCOPED_GL3_MISSING_MODE | Edge order only | 64 | 64.000 | 0.00000 | -11.66120 | 8.622e-06 |
| SYNTHETIC_FULL_SCOPED_GL3_MISSING_MODE | Structure-aware full support | 64 | 56.990 | 71.46324 | -4.49147 | 1.000e+00 |

## 表四 · 训练预算估算

| 方案 | 序列/组 | 前向评分序列 | Token | 更新 CUDA GPU·h/臂 | 显存 |
| --- | --- | --- | --- | --- | --- |
| MLE | 1.000 | 20000 | 2876001 | 0.01398 | 5.33 / 10.13 GiB实测（allocated/reserved） |
| REVA | 1.000 | 20000 | 2876001 | 0.01338 | 5.33 / 10.13 GiB实测（allocated/reserved） |
| FVML_all_known | 1.093 | 21869 | 3147478 | 0.01530 | 未实测 |
| FVML_cap2_with_singleton | 1.092 | 21844 | 3143218 | 0.01528 | 未实测 |
| FVML_K2_only_supported_groups | 2.000 | 3688 | 534434 | 0.00260 | 未实测 |
| IW_ECML_8_hypothetical | 8.000 | 160000 | 23008008 | 0.11182 | 未实测 |
| Variational_fixed_q_1 | 1.000 | 20000 | 2876001 | 0.01398 | 未实测 |
| Variational_learned_q | — | — | — | — | 未实测 |

## 表五 · 算法裁决

| 候选 | 数学正确性 | 估计可靠性 | 训练 | 与 REVA | 原创空间 | 决策 |
| --- | --- | --- | --- | --- | --- | --- |
| FVML | 精确有限和 | 精确但完备度未知 | 已有 P63 | 权重不同 | P63 和已发表排序边际 | STOP |
| IW ECML | 有条件正确 | 全 q 缺失 | 预算无法认证 | 不同 | 周期轨道估计有待证明 | BLOCKED |
| Variational ECML | 合法下界 | 完整 q 未认证 | 固定 q 可训练 | 固定 q 同梯度 | 潜顺序推断已有直接先例 | BLOCKED |
| REVA | 已知集预期 NLL | 结构等权已确认 | 历史已执行 | 基线 | P104 与分子随机表示 | 历史 STOP |

## 二十问

1. 固定首 EOS、有界词表/长度和相同条件下，以严格 E2 电压图等价映射的全部合法序列原像定义。E1 把晶胞图表固定。
2. 不同。E2 计拓扑轨道，E3 计冻结后端对给定三维参照的验收事件。E3 容差非传递，参数化族不获唯一 CIF。
3. REVA 是加权平均 log p；ECML 先对同类互斥 p 求和再取 log。均匀情况下差为 log K+KL(U∥π)。
4. 在独立 log p 坐标上均给 1/K 权重，固定总质量时促进覆盖。共享参数时无法保证每条都增。
5. 会。真实两个已知视图中原序在 714 个结构×Seed 全部占优，每模型族的平均最大份额均约 0.999。
6. 能，归档了含 EOS 的完整似然，跨训练 Seed 的六份权重 SHA 逐一复核。K=1、2 有记录，K=4、8 缺。
7. 能。严格同类、真实长度和 EOS、同一模型条件、文本去重后的非负概率之和是全类下界。
8. 有限和随添加合格项上升，未知覆盖会混入结构排序，平分 K 不校正完整类质量，结构组应等权并限制对照同 K。
9. 能在狭域证明。真实四边固定多重集 24 项，单节点固定头三自环 E2 6,960 项。没有一般真实 E2 的完整枚举。
10. 有限类理论全支持存在，小域可直接用均匀 q；真实全 E2 未认证且有效方差不明。外部语言支持加指标的直接估计通常为稀有事件。
11. 固定整边置换和显式小域能精确计算。真实跨节点/边向/晶胞/代表元 q 与拒绝常数未知。
12. 对所有通向同一去重 Token 串的变换路径概率求和。固定边重数给 ∏c! / m!，拒绝后另除接受总质量。
13. 已知两视图可算而无需 IS。大域合成 K=64 均匀平均 ESS≈63.28，仍漏主模式约 98.85%，实用全类方差不能认证。
14. 不意味着。Jensen 给 E log Zhat≤log Z，无偏线性估计的 log 有下偏。
15. 有，log Z−ELBO=KL(q∥p/Z)。有限固定支撑成立但可很松。
16. 固定 q 时，负 ELBO 等于 REVA 减固定熵，θ 梯度相同。均值 NLL 本身也不等于全类边际。
17. 对象边际、排序后验、自动同构、有限字符串概率求和有直接先例。周期电压是额外域约束，当前做法也与 P63 重叠。
18. 有限和梯度可算，P104 的全已知视图估计多 9.44% Token；全域 IW/学习 q 的真实预算不明，权重集中是实证风险。
19. 不放行。P105 数学成立、只有有限域概率，缺独立机制和可靠生成假设。
20. 当前路线停止；保留精确小域、历史分解和估计失效对照作为可复现研究结果。

[完整日志与复现入口](../README.md) · [38 篇逐篇核查](P105_literature_catalog.csv) · [SHA256](../SHA256SUMS)
