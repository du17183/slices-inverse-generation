# P50 候选排序

分值按冻结的六类权重线性组合。等时间点和等曝光点分别展示，统计放行独立于相对排序。
TOP 用 T4 表示原方法。MuToR 用 R5 表示作者默认随机范围，R4 是本项目固定偏移消融。

|模式|候选及运行臂|生成/综合/新颖多样/计算/专用/复现 (各 0–5)|加权分 /100|判定|
|---|---|---|---:|---|
|clock|MuToR R5_clock|[5, 5, 5, 3, 1, 5]|82.0|STOP|
|exposure|LightMTP L5|[5, 5, 3, 3, 1, 4]|74.0|STOP|
|clock|TOP T4_clock|[2, 3, 3, 3, 1, 5]|53.0|STOP|
|exposure|LightMTP L4|[2, 3, 3, 3, 1, 4]|51.0|STOP|
|clock|LightMTP L4_clock|[2, 3, 3, 3, 1, 4]|51.0|STOP|
|exposure|TOP T4|[2, 3, 2, 3, 1, 5]|50.0|STOP|
|clock|LightMTP L5_clock|[2, 2, 2, 3, 1, 4]|44.0|STOP|
|exposure|MuToR R4|[2, 3, 2, 1, 1, 5]|44.0|STOP|
|exposure|MuToR R5|[2, 3, 2, 1, 1, 5]|44.0|STOP|
|clock|MuToR R4_clock|[1, 0, 5, 3, 1, 5]|42.0|STOP|

[排序规则](../config/ranking_rubric.md) · [逐臂机器读出](../data/ranking.json)
