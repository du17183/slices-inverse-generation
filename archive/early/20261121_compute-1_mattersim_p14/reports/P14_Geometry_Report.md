# P14 几何评价和失败账本

A 为周期最近邻碰撞，B/C 为体积比越过 0.70/1.30，D 为非有效晶格或条件数 >30，E 为未收敛。F 位移 >0.75 Å，G 超过半数原子的分元素配位向量改变，H 每原子能升幅 >0.10 eV 或偏离 >2 eV，I 力 >20 eV/Å 或应力绝对分量 >20 GPa。A 同时用元素对间距低于两共价半径和的 0.52 倍，或低于该元素对初始最近距的 0.65 倍。最短距包含周期镜像。F–I 仅作为风险标记。终态 RMSD 以原子身份配对并去除整体平移，晶格变化单列。

| 后端 | 固定 A–I 计数 | 联合 A–I 计数 |
| --- | --- | --- |
| MatterSim 1M | A:0 B:0 C:0 D:2 E:8 F:29 G:23 H:0 I:0 | A:0 B:0 C:1 D:0 E:11 F:29 G:31 H:0 I:0 |
| MatterSim 5M | A:0 B:0 C:0 D:2 E:17 F:27 G:26 H:0 I:0 | A:0 B:0 C:0 D:0 E:17 F:29 G:33 H:0 I:0 |
| NequIP OAM-S | A:0 B:0 C:0 D:2 E:4 F:12 G:14 H:0 I:0 | A:0 B:0 C:0 D:0 E:9 F:16 G:17 H:0 I:0 |

| 结构 | 材料 | 后端 | 步骤 | 硬门 | 原因 |
| --- | --- | --- | --- | --- | --- |
| strict_01559 | Mn3O7 | MatterSim 1M | 固定晶胞 | D | hard geometry guard D |
| strict_01559 | Mn3O7 | MatterSim 5M | 固定晶胞 | D | hard geometry guard D |
| strict_01559 | Mn3O7 | NequIP OAM-S | 固定晶胞 | D | hard geometry guard D |
| strict_01843 | Rb | MatterSim 1M | 联合 | C | hard geometry guard C |
| strict_01623 | Na2SnH5Br3 | MatterSim 1M | 固定晶胞 | D | hard geometry guard D |
| strict_01623 | Na2SnH5Br3 | MatterSim 5M | 固定晶胞 | D | hard geometry guard D |
| strict_01623 | Na2SnH5Br3 | NequIP OAM-S | 固定晶胞 | D | hard geometry guard D |

| 势对 | 阶段 | 两侧均收敛 | StructureMatcher 通过 | 体积差 >5% | RMSD >0.25 Å |
| --- | --- | --- | --- | --- | --- |
| 1m–5m | 联合 | 43 | 34 | 3 | 10 |
| 1m–5m | 固定晶胞 | 47 | 41 | 0 | 9 |
| 1m–nequip_s | 联合 | 50 | 32 | 15 | 26 |
| 1m–nequip_s | 固定晶胞 | 55 | 38 | 0 | 24 |
| 5m–nequip_s | 联合 | 44 | 26 | 13 | 18 |
| 5m–nequip_s | 固定晶胞 | 47 | 35 | 0 | 18 |

晶格残差取体积相对偏差除以相应 30% 界和条件数除以 30 中的较大值，便于比较与锁定晶格门的距离。它由记录中的最后安全状态计算，门拒绝的状态另存。StructureMatcher 参数 ltol=0.20、stol=0.30、angle_tol=5°，scale=False，保留原晶胞。只有双侧合格终态计算配对指标，失败对仍列出。

[逐结构几何](../geometry/geometry_metrics.csv) · [终态配对](../geometry/structure_matching.csv) · [异常和原因](../geometry/anomaly_records.csv) · [前序 PBE 终态匹配几何](../../20261121_compute-1_mattersim_p13/dft_comparison/geometry_comparison.csv)
