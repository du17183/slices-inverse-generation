# 同一 SLICES 的 CPU 后端种子重复

| 案例 | 队列 | 组成 | E2组 | 种子数 | 完整CIF | 合理数 | E3不同数 | 合理重复均距 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| RR01 | natural | Ag3IO4 | 1746 | 3 | 3/3 | 3 | 1 | 0.00000 |
| RR02 | natural | Ag5BiO6 | 1295 | 3 | 3/3 | 3 | 1 | 0.00000 |
| RR03 | natural | AgPBr4 | 2145 | 3 | 3/3 | 3 | 1 | 0.00000 |
| RR04 | natural | AgPS3 | 1781 | 3 | 3/3 | 3 | 1 | 0.00000 |
| RR05 | anchored | Ba2LaNbO6 | 298 | 3 | 3/3 | 3 | 1 | 0.00000 |
| RR06 | anchored | Ba2LaNbO6 | 299 | 3 | 3/3 | 3 | 1 | 0.00000 |
| RR07 | anchored | Ba2LaNbO6 | 300 | 3 | 3/3 | 3 | 1 | 0.00000 |
| RR08 | anchored | Ba2LaNbO6 | 301 | 3 | 3/3 | 3 | 1 | 0.00000 |

Identical SLICES with different P17 CPU-evaluator RNG seeds; frozen built-in embedding; no user-defined initial-coordinate perturbation.

该观察限于冻结初始化。其它初始晶胞和坐标的敏感性未测。

[逐组结果和匹配](../reconstruction/randomness_summary.json) · [冻结种子计划](../manifests/reconstruction_repeats.json)
