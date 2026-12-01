# P39 结构护栏与代理指标

| 臂 | 词法 | 解析 | 原生图 | 重构 | 合理/全体 | 分支0合理 | 分支1合理 | 两端均合理/128 | 失败类型 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B0 | 251 | 251 | 246 | 206 | 206/256 | 102 | 104 | 83 | {'FULL_ENDPOINT': 206, 'NATIVE_GRAPH_REJECTED': 5, 'EOS_MISSING': 5, 'RECONSTRUCTION_FAIL': 40} |
| B1 | 256 | 256 | 250 | 237 | 234/256 | 118 | 116 | 115 | {'FULL_ENDPOINT': 237, 'RECONSTRUCTION_FAIL': 11, 'NATIVE_GRAPH_REJECTED': 6, 'NO_REFINED_ENDPOINT': 2} |
| B2 | 256 | 256 | 250 | 235 | 232/256 | 115 | 117 | 113 | {'FULL_ENDPOINT': 235, 'RECONSTRUCTION_FAIL': 13, 'NATIVE_GRAPH_REJECTED': 6, 'NO_REFINED_ENDPOINT': 2} |
| B3 | 252 | 252 | 246 | 221 | 220/256 | 108 | 112 | 95 | {'RECONSTRUCTION_FAIL': 24, 'FULL_ENDPOINT': 221, 'EOS_MISSING': 4, 'NATIVE_GRAPH_REJECTED': 6, 'NO_REFINED_ENDPOINT': 1} |

B2 的分支 0 是 STOP、1 是 CONTINUE，各 128 条。合理率差 B2−B1 为 -0.78 [-2.34, +0.78] 个百分点。护栏以 95% 配对下界 ≥−5 pp 判定为 PASS。合法 EOS 在官方重构仍可能失败，失败数据一直保留。分支同一结构数、配对失效与端点错误均附在逐条记录。

| 臂 | 带形成能目标请求 | 合理且带目标 | MAE 样本数 | 代理 MAE | 命中/带目标请求 | 命中/合理带目标 |
| --- | --- | --- | --- | --- | --- | --- |
| B0 | 170 | 134 | 134 | 0.626 | 29/170 | 29/134 |
| B1 | 170 | 155 | 155 | 0.623 | 39/170 | 39/155 |
| B2 | 170 | 154 | 154 | 0.625 | 40/170 | 40/154 |
| B3 | 170 | 142 | 142 | 0.619 | 37/170 | 37/142 |

【已直接核查】形成能以绝对代理误差≤.35 eV/atom 为命中，只在有形成能条件的任务评价。所有该任务请求参与主要分母，无代理值保持缺失。评价来自冻结后端，不能作为 DFT 结果。[逐端点状态](../data/pilot_v1_s42_per_endpoint.csv) · [评价后端和参考身份](../data/backend_and_references_sha.json)
