# 后续算法取舍

| 候选 | 实际训练臂 | 必需机制比较 | 最低差 pp | 主要门 | 裁决 |
| --- | --- | --- | --- | --- | --- |
| Entropy selection | AdaMTP | RandomMatched/TypeMatchedRandom | 3.33 | K2_point | STOP |
| Role profile | TypeMatchedRandom | RandomMatched | 0.33 | request_gain / P0 / K2_point | STOP |
| Fixed coverage | FixedCoverage | TypeMatchedRandom | 7.67 | — | GO |
| Events and prefix state | StructureAware | TypeMatchedRandom/FixedCoverage/AdaMTP | -4.67 | request_gain / structure / K2_point | STOP |

唯一可提请 P89 的机制为 **Structure-Role Balanced MTP**。使用三新的训练 Seed 和独立测试请求。以相同初始化与数据顺序对照 MLE、标准 K2、原 AdaMTP 和最接近的等预算匹配控制。若需要归因事件完整性，采用固定角色配额的事件分组、只按因果状态评分和二者组合对照。

历史 P45–P55、P83 主要改变未来预测头、目标、任务优化或诊断位置。P88 固定 Ada 头、归一化和逐批监督预算，作用点是训练辅助标签分配。独立贡献仍需要在固定监督下击败直接消融。
