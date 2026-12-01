# P87 · CONDITIONAL GO

三训练 Seed 8701/8702/8703。累计实际 2.55412 GPU·h，硬上限 6 GPU·h。全部正式结论按预先指定的独立选步或完整 120 秒口径。两个形成能评分器均为代理。

| 方法 | 主预算 | ALIGNN 相对 MLE 与 Seed95 | Holm p | 对 K2 及 Seed95 | 护栏与缺口 | 裁决 |
| --- | --- | --- | --- | --- | --- | --- |
| AdaMTP | selected | +5.53 [-17.67, +28.74] | 0.82553 | -0.87 [-1.90, +0.17] | holmed_generation, competitive_K2, structural_NI | CONDITIONAL GO |
| SATFormer | selected | +0.13 [-12.29, +12.56] | 0.96737 | -6.27 [-39.56, +27.03] | holmed_generation, competitive_K2, structural_NI, gate_intervention | STOP |
| MegaEMA | selected | -2.73 [-9.14, +3.67] | 0.96737 | -9.13 [-35.47, +17.20] | holmed_generation, competitive_K2, structural_NI, P0_guard, method_specific | STOP |
| MTPCurriculumReverse | full120 | +5.00 [-34.04, +44.04] | 0.95541 | -0.33 [-25.83, +25.16] | holmed_generation, competitive_K2, structural_NI | CONDITIONAL GO |

## 结论边界

- AdaMTP 的 P86 +10 pp 复验见主比较，K2 与 P0 证据和冷、摊销、实付三种成本分开。等更新时钟只比较更新过程。
- SATFormer 稳定收益、同权重关门与匹配均值静态干预分别由实际准入与机制报告提供。旧 P86/ResFormer 只作背景。
- MegaEMA 查看生成、附加缓存与吞吐。逆向课程以完整 120 秒为主，等 Token 和更新时钟辅助解释。若窗口错过，保留实际快照及时间差。
- C0/C2 的共同请求子集报告差上差与配对区间。三 Seed 的区间较宽时保留不确定性。候选的观测缺陷和可证伪后续方案见下。

## 逐项答复

1. **AdaMTP 对 MLE**　+5.53 [-17.67, +28.74] pp，三 Seed 差 -4.60 / +13.80 / +7.40。

2. **AdaMTP 对 K2**　-0.87 [-1.90, +0.17] pp。强基线护栏 False。

3. **AdaMTP 的 P0**　选步后相对 MLE +0.87 [-18.87, +20.60] pp。ALIGNN 和 P0 均是形成能代理。

4. **AdaMTP 的完整成本**　冷起点等 120 秒 -3.67 [-26.07, +18.74] pp，三 Seed 分摊 +0.67 [-3.13, +4.46] pp，已有缓存 +6.67 [-16.41, +29.75] pp。仅更新时钟 — pp。

5. **SATFormer 的独立生成复验**　+0.13 [-12.29, +12.56] pp，STOP。

6. **动态 value 门**　P87 干预状态 NOT RUN。历史 P86 的训练后干预单列。

7. **MegaEMA**　-2.73 [-9.14, +3.67] pp，STOP。局部核、附加缓存与预测角色误差另报。

8. **逆向课程**　完整 120 秒 +5.00 [-34.04, +44.04] pp，等 Token +11.00 [-13.47, +35.47] pp。严格时钟三 Seed 齐备 True。

9. **C0/C2 差上差**　AdaMTP +10.67 [-27.84, +49.18] pp，SATFormer +6.67 [-24.79, +38.12] pp，MegaEMA +10.67 [-12.81, +34.15] pp，MTPCurriculumReverse +1.00 [-9.83, +11.83] pp。指标为合理唯一率，C2 与 C0 同请求首 100 条。

10. **复验后研究方向**　AdaMTP。仅确认性 GO 可直接进入针对性研发。

11. **成熟方法的缺口**　按实际候选缺失门、结构差异与完整成本表判断，候选筛选与独立创新分开。

12. **下一阶段实验**　做相同未来标签数及距离分布的随机匹配/固定覆盖掩码，分离熵选位和额外监督。只有通过后再比较可见 SLICES 结构事件与原预测跨度。

[三 Seed 完整表](P87_three_seed_results.md) · [等预算](P87_equal_budget_and_cost.md) · [机制](P87_mechanism_and_ablation.md) · [C0/C2](P87_C0_C2_complementarity.md) · [论文方向](P87_second_innovation_recommendation.md) · [完整 CSV](P87_experiment_summary.csv)。
