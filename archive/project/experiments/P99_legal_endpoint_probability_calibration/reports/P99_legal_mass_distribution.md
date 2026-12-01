# P99-D 合法端点总概率质量

## 表二 P93 逐 Seed V 端点

【已直接核查】每臂 15,788 个 V 节点，完整 C2 支持等于端点集合，全可识别。以下为原词表质量，不含原 Gate 增量。PRA 行由归档混合质量反解，MLE/K2 行直接读取归档。

| 臂 | Seed | 端点 | M 均值 | P5 | P50 | P95 |
| --- | --- | --- | --- | --- | --- | --- |
| MLE | 9301 | 5199 | 99.305% | 97.066% | 99.854% | 99.995% |
| K2 | 9301 | 5199 | 98.715% | 94.757% | 99.604% | 99.968% |
| PRA-MLE | 9301 | 5199 | 99.390% | 97.722% | 99.869% | 99.995% |
| PRA-K2 | 9301 | 5199 | 98.989% | 96.118% | 99.652% | 99.968% |
| MLE | 9302 | 5271 | 99.227% | 96.361% | 99.846% | 99.995% |
| K2 | 9302 | 5271 | 98.608% | 94.493% | 99.525% | 99.962% |
| PRA-MLE | 9302 | 5271 | 99.496% | 98.120% | 99.872% | 99.994% |
| PRA-K2 | 9302 | 5271 | 98.902% | 95.938% | 99.606% | 99.963% |
| MLE | 9303 | 5318 | 99.212% | 95.902% | 99.875% | 99.996% |
| K2 | 9303 | 5318 | 98.742% | 94.631% | 99.652% | 99.965% |
| PRA-MLE | 9303 | 5318 | 99.366% | 97.050% | 99.882% | 99.996% |
| PRA-K2 | 9303 | 5318 | 98.956% | 95.765% | 99.678% | 99.966% |

**U 与 V 分开**

| 臂 | 角色 | 总位置 | 可识别 M | 只知区间 | M 均值 | M 区间边界的均值（仅未知 U） |
| --- | --- | --- | --- | --- | --- | --- |
| MLE | U | 15788 | 9074 | 6714 | 99.918% | 89.458% … 99.965% |
| MLE | V | 15788 | 15788 | 0 | 99.247% | — |
| K2 | U | 15788 | 9074 | 6714 | 99.870% | 87.399% … 99.952% |
| K2 | V | 15788 | 15788 | 0 | 98.688% | — |
| PRA-MLE | U | 15788 | 9074 | 6714 | 99.913% | 89.405% … 99.961% |
| PRA-MLE | V | 15788 | 15788 | 0 | 99.417% | — |
| PRA-K2 | U | 15788 | 9074 | 6714 | 99.865% | 87.439% … 99.950% |
| PRA-K2 | V | 15788 | 15788 | 0 | 98.949% | — |

| 对照 | 角色 | 三 Seed 等权 ΔM (pp) | 未经多重校正 Seed 95% CI (pp) |
| --- | --- | --- | --- |
| PRA-MLE−MLE | V | +0.1696 | [-0.0608, +0.4000] |
| PRA-MLE−MLE | U | -0.0053 | [-0.0098, -0.0008] |
| PRA-K2−K2 | V | +0.2606 | [+0.1566, +0.3646] |
| PRA-K2−K2 | U | -0.0046 | [-0.0168, +0.0076] |
| K2−MLE | V | -0.5593 | [-0.7562, -0.3625] |
| K2−MLE | U | -0.0478 | [-0.0999, +0.0043] |
| PRA-K2−PRA-MLE | V | -0.4683 | [-0.7380, -0.1986] |
| PRA-K2−PRA-MLE | U | -0.0471 | [-0.1085, +0.0143] |

【由数据推断】可识别的 U 仅是完整 C2 无非端点的 9,074 个位置。其余 6,714 个位置只报告 M 上、下界，不纳入精确 M 的平均。两条 PRA 路线 V 端点相对各自基线 M 在每 Seed 都小幅增大；PRA-MLE 的 Seed 区间跨零。K2 比 MLE 的 V 质量更低。U 的增量小且不呈同向改善。三 Seed 配对 t(2) 仅描述，不能将端点数换成训练独立样本数。

【已直接核查】V 位置上历史 Gate 将同一权重的 M 再增加约 +0.053 / +0.114 pp（PRA-MLE / PRA-K2 的端点池化均值）；支持内指针质量几乎 1，符合 ΔM=g(C−M)。这不是训练 PRA 的比较差，也不是固定质量机制产生的变化。全部角色上分位点、均值、标准差、最小值和最大值均保存在 CSV。

## 表四 按引用距离

* MLE/K2 的条件 Top‑1 限 A=L；PRA 的主干排名缺失。两臂的指针条件 Top‑1 使用全部可观测合法端点。条件 NLL 同样需检查对应分母。

| 臂 | 距离 | 位置数 | M 可识别数 | 词表条件 Top‑1* | 指针条件 Top‑1 | Fixed-Mass Top‑1 |
| --- | --- | --- | --- | --- | --- | --- |
| MLE | 0–32 | 6873 | 6322 | 73.19% | NOT AVAILABLE | NOT AVAILABLE |
| MLE | 33–64 | 7627 | 6546 | 74.98% | NOT AVAILABLE | NOT AVAILABLE |
| MLE | 65–96 | 6064 | 4853 | 71.52% | NOT AVAILABLE | NOT AVAILABLE |
| MLE | 97–128 | 3884 | 2811 | 66.60% | NOT AVAILABLE | NOT AVAILABLE |
| MLE | >128 | 7128 | 4330 | 52.91% | NOT AVAILABLE | NOT AVAILABLE |
| K2 | 0–32 | 6873 | 6322 | 73.51% | NOT AVAILABLE | NOT AVAILABLE |
| K2 | 33–64 | 7627 | 6546 | 74.03% | NOT AVAILABLE | NOT AVAILABLE |
| K2 | 65–96 | 6064 | 4853 | 70.74% | NOT AVAILABLE | NOT AVAILABLE |
| K2 | 97–128 | 3884 | 2811 | 64.92% | NOT AVAILABLE | NOT AVAILABLE |
| K2 | >128 | 7128 | 4330 | 51.39% | NOT AVAILABLE | NOT AVAILABLE |
| PRA-MLE | 0–32 | 6873 | 6322 | NOT AVAILABLE | 48.14% | NOT AVAILABLE |
| PRA-MLE | 33–64 | 7627 | 6546 | NOT AVAILABLE | 35.81% | NOT AVAILABLE |
| PRA-MLE | 65–96 | 6064 | 4853 | NOT AVAILABLE | 22.03% | NOT AVAILABLE |
| PRA-MLE | 97–128 | 3884 | 2811 | NOT AVAILABLE | 10.12% | NOT AVAILABLE |
| PRA-MLE | >128 | 7128 | 4330 | NOT AVAILABLE | 8.61% | NOT AVAILABLE |
| PRA-K2 | 0–32 | 6873 | 6322 | NOT AVAILABLE | 49.03% | NOT AVAILABLE |
| PRA-K2 | 33–64 | 7627 | 6546 | NOT AVAILABLE | 30.37% | NOT AVAILABLE |
| PRA-K2 | 65–96 | 6064 | 4853 | NOT AVAILABLE | 19.18% | NOT AVAILABLE |
| PRA-K2 | 97–128 | 3884 | 2811 | NOT AVAILABLE | 15.76% | NOT AVAILABLE |
| PRA-K2 | >128 | 7128 | 4330 | NOT AVAILABLE | 12.58% | NOT AVAILABLE |

## 表五 按当前已声明节点数

| 臂 | 可见节点 | 位置数 | M 均值† | 指针条件熵 | 指针 Top‑1 | Fixed-Mass Top‑1 |
| --- | --- | --- | --- | --- | --- | --- |
| MLE | 1–5 | 3950 | 99.590% | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE |
| MLE | 6–10 | 6970 | 99.591% | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE |
| MLE | 11–15 | 8626 | 99.301% | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE |
| MLE | 16–20 | 12030 | 99.538% | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE |
| K2 | 1–5 | 3950 | 99.244% | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE |
| K2 | 6–10 | 6970 | 98.943% | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE |
| K2 | 11–15 | 8626 | 98.984% | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE |
| K2 | 16–20 | 12030 | 99.267% | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE |
| PRA-MLE | 1–5 | 3950 | 99.608% | 0.843 | 62.71% | NOT AVAILABLE |
| PRA-MLE | 6–10 | 6970 | 99.616% | 1.358 | 32.40% | NOT AVAILABLE |
| PRA-MLE | 11–15 | 8626 | 99.482% | 1.646 | 20.15% | NOT AVAILABLE |
| PRA-MLE | 16–20 | 12030 | 99.661% | 1.968 | 15.88% | NOT AVAILABLE |
| PRA-K2 | 1–5 | 3950 | 99.289% | 0.868 | 54.03% | NOT AVAILABLE |
| PRA-K2 | 6–10 | 6970 | 99.022% | 1.389 | 31.26% | NOT AVAILABLE |
| PRA-K2 | 11–15 | 8626 | 99.219% | 1.716 | 22.61% | NOT AVAILABLE |
| PRA-K2 | 16–20 | 12030 | 99.459% | 1.924 | 17.41% | NOT AVAILABLE |

† M 只汇总 A=L 的可识别位置。随着候选从 1–5 到 16–20，PRA-MLE 指针 Top‑1 从 62.71% 降至 15.88%，熵从 0.843 增到 1.968 nats。PRA-K2 也下降。M 并未按节点数单调下降，历史概率不能支持节点越多、词表越愿意生成非端点这一普遍推论。距离、角色和候选尺寸相互混杂。

## 复杂度切片

| 臂 | 已完成边数 | 位置数 | M 均值† | 指针 Top‑1 |
| --- | --- | --- | --- | --- |
| PRA-MLE | 0–15 | 12050 | 99.516% | 44.12% |
| PRA-MLE | 16–31 | 9332 | 99.667% | 22.54% |
| PRA-MLE | 32–63 | 7868 | 99.685% | 9.15% |
| PRA-MLE | 64–137 | 2326 | 99.536% | 10.45% |
| PRA-K2 | 0–15 | 12050 | 99.187% | 42.56% |
| PRA-K2 | 16–31 | 9332 | 99.333% | 19.35% |
| PRA-K2 | 32–63 | 7868 | 99.409% | 14.12% |
| PRA-K2 | 64–137 | 2326 | 99.297% | 13.41% |

边数使用当前前缀中已经完成的周期边事件，节点数使用已经声明的槽位，不用未来完整图作为输入。高复杂度档的裸指针排序明显更弱，且不同分层的覆盖率和样本权重不同。

[质量 CSV](P99_legal_mass_results.csv) · [距离](P99_probability_by_distance.csv) · [候选数](P99_probability_by_candidate_count.csv) · [同 Seed 差值](P99_seed_level_results.csv)
