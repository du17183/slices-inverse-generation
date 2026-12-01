# P100-H 引用分层

表四与其余分层均为三个独立训练 Seed 等权的裸头 Top‑1 百分率。实际分层端点数量、NLL、熵、错误率与 Brier 可在 CSV 核对。误选同元素节点与没有此元素竞争是不同分母。同一个节点反复被引用时指向一个声明槽，按实际前缀中是否已有该节点的引用分层。所有分层为机制诊断，尚未对特征与结构变量作因果干预。

### distance

| 机制 | 0–32 | 33–64 | 65–96 | 97–128 | >128 |
| --- | --- | --- | --- | --- | --- |
| Original | 51.45 | 38.69 | 27.88 | 12.12 | 8.87 |
| B0 | 67.10 | 66.00 | 61.03 | 50.85 | 35.79 |
| NIAM | 67.44 | 66.58 | 61.86 | 51.23 | 36.35 |
| NIAM_Control | 67.23 | 66.27 | 61.64 | 51.16 | 36.16 |
| RCRQ | 68.04 | 66.18 | 61.46 | 50.67 | 35.90 |
| RCRQ_Control | 67.49 | 66.35 | 61.42 | 51.09 | 36.27 |
| ICRA | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE |

### candidate_count

| 机制 | 1–7 | 8–13 | 14–20 |
| --- | --- | --- | --- |
| Original | 56.09 | 28.10 | 16.36 |
| B0 | 83.69 | 58.31 | 40.62 |
| NIAM | 84.08 | 59.11 | 41.06 |
| NIAM_Control | 84.01 | 58.77 | 40.86 |
| RCRQ | 84.04 | 58.88 | 40.80 |
| RCRQ_Control | 84.04 | 58.88 | 40.87 |
| ICRA | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE |

### role

| 机制 | U | V |
| --- | --- | --- |
| Original | 36.75 | 23.90 |
| B0 | 78.04 | 36.79 |
| NIAM | 78.63 | 37.29 |
| NIAM_Control | 78.51 | 36.98 |
| RCRQ | 78.09 | 37.44 |
| RCRQ_Control | 78.35 | 37.24 |
| ICRA | NOT AVAILABLE | NOT AVAILABLE |

### declaration_position

| 机制 | 0–10 | 11–17 | 18–415 |
| --- | --- | --- | --- |
| Original | 52.92 | 23.52 | 29.96 |
| B0 | 81.42 | 61.18 | 38.02 |
| NIAM | 82.01 | 61.92 | 38.21 |
| NIAM_Control | 81.85 | 61.62 | 38.12 |
| RCRQ | 81.85 | 61.41 | 38.54 |
| RCRQ_Control | 81.68 | 61.64 | 38.34 |
| ICRA | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE |

### element

| 机制 | same_element_competitors | unique_element |
| --- | --- | --- |
| Original | 25.66 | 64.60 |
| B0 | 53.01 | 89.70 |
| NIAM | 53.60 | 89.98 |
| NIAM_Control | 53.38 | 89.77 |
| RCRQ | 53.41 | 89.72 |
| RCRQ_Control | 53.44 | 89.77 |
| ICRA | NOT AVAILABLE | NOT AVAILABLE |

### repeat

| 机制 | first_reference | repeat_reference |
| --- | --- | --- |
| Original | 21.58 | 31.57 |
| B0 | 36.91 | 60.32 |
| NIAM | 37.55 | 60.86 |
| NIAM_Control | 37.28 | 60.65 |
| RCRQ | 38.03 | 60.56 |
| RCRQ_Control | 37.53 | 60.67 |
| ICRA | NOT AVAILABLE | NOT AVAILABLE |

距离、候选、声明位置及 U/V 角色存在相关性。不能将长距离组的退化直接解释为隐藏态本身不含身份，尤其 Q/K 重新优化后表现可能变化。

[距离](P100_distance_stratification.csv) · [候选数量](P100_candidate_count_results.csv) · [完整切片](../manifests/all_heldout_strata.csv)
