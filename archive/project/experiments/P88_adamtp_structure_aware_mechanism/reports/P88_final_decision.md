# P88 · GO

8801 单训练 Seed，完成 7/7 个训练臂。设备为 compute-2 的 0、6。实际累计 **0.70042 GPU·h**，上限 4。主要测试每逻辑臂 300 条。

| 候选 | 实际训练臂 | 必需机制比较 | 最低差 pp | 主要门 | 裁决 |
| --- | --- | --- | --- | --- | --- |
| Entropy selection | AdaMTP | RandomMatched/TypeMatchedRandom | 3.33 | K2_point | STOP |
| Role profile | TypeMatchedRandom | RandomMatched | 0.33 | request_gain / P0 / K2_point | STOP |
| Fixed coverage | FixedCoverage | TypeMatchedRandom | 7.67 | — | GO |
| Events and prefix state | StructureAware | TypeMatchedRandom/FixedCoverage/AdaMTP | -4.67 | request_gain / structure / K2_point | STOP |

1. P87 V/周期的历史保留率按原锚点口径复现。按实际辅助目标对齐后的频率在机制表另列。
2. 不同角色熵的分布、合法支持以及计数均可追溯。单一绝对熵排序不足以解释按相邻差切组。
3. AdaMTP 与 K2 联合期辅助标签总数分别为 9,313,982 与 9,134,199。两方法的跨度与归一化不同。
4. AdaMTP − Random-Matched 的 ALIGNN 差为 +3.67 [+0.94, +6.28] pp。
5. AdaMTP − Type-Matched Random 为 +3.33 [+0.23, +5.90] pp。
6. Fixed-Coverage − Type-Matched Random 为 +7.67 [+4.78, +10.12] pp。角色配额变化同时作用于多种事件。
7. 替换掩码对完整边覆盖和教师强制边准确率的影响见机制表。完整边监督和自由生成可靠性分开判断。
8. A6 的前缀评分有因果输入测试。A6 对 A5 同时改变事件组与组内选位，无法独立归因前缀评分。
9. Structure-Aware − Fixed-Coverage 为 -4.67 [-7.01, -2.34] pp。
10. Structure-Aware − AdaMTP 为 -0.33 [-3.79, +2.88] pp。
11. 上面两个对照的 P0 差分别为 +0.00 [-2.33, +2.34] 和 +0.33 [-2.21, +2.79] pp。
12. 库外合理唯一率的两个主要护栏分别为 +0.67 [-1.10, +2.57] 和 -0.33 [-2.11, +1.55] pp。
13. 熵选择与困难标签数的对应由同位置熵与被保留标签分布描述。若无优于随机的生成证据，就不能据此主张因果收益。
14. 角色覆盖对照 Type-Matched − Random-Matched 为 +0.33 [-1.62, +2.38] pp。周期标签单独效应没有被随机化。
15. AdaMTP 完整冷训练成本 0.07262 GPU·h，缓存路径 0.05147 GPU·h。优势还需要同强基线的结果支持。
16. 可进入三 Seed 复验的候选由下表决定。
17. 单 Seed Pilot 最多支持优先验证具体机制，无法独立确认论文贡献。
18. 唯一可提请 P89 的机制为 **Structure-Role Balanced MTP**。使用三新的训练 Seed 和独立测试请求。以相同初始化与数据顺序对照 MLE、标准 K2、原 AdaMTP 和最接近的等预算匹配控制。若需要归因事件完整性，采用固定角色配额的事件分组、只按因果状态评分和二者组合对照。

[生成结果](P88_generation_results.md) · [掩码匹配](P88_mask_budget_matching.md) · [冷成本](P88_training_results.md) · [核心机制](P88_ablation_results.md)。
