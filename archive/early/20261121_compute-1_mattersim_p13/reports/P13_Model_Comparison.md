# 四结构模型比较

MatterSim 1M 和 5M 各完成 4 个固定晶胞与 4 个晶胞联合弛豫。NequIP OAM-S 在同输入同优化器下也完成全部 8 项。基准阈值为 0.02 eV/Å 和联合模式最大绝对应力分量 0.5 GPa。联用 ASE FIRE 与 FrechetCellFilter。所有阶段保存逐步 E/F/S 与原子顺序。步数为零表示原始输入已经满足门槛。

| 材料 | 后端 | 固定胞步数 | 联合步数 | 联合状态 | MaxF eV/Å | 应力 GPa | 体积 Å³ | 最短距离 Å | SG |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Si | 1m | 0 | 0 | CONVERGED_INITIAL | 0.0000 | 0.231 | 40.888 | 2.368 | 227 |
| Si | 5m | 0 | 0 | CONVERGED_INITIAL | 0.0000 | 0.020 | 40.888 | 2.368 | 227 |
| Si | nequip_s | 0 | 0 | CONVERGED_INITIAL | 0.0000 | 0.086 | 40.888 | 2.368 | 227 |
| NaCl | 1m | 0 | 0 | CONVERGED_INITIAL | 0.0000 | 0.117 | 46.033 | 2.845 | 225 |
| NaCl | 5m | 0 | 0 | CONVERGED_INITIAL | 0.0000 | 0.137 | 46.033 | 2.845 | 225 |
| NaCl | nequip_s | 0 | 5 | CONVERGED | 0.0000 | 0.401 | 44.451 | 2.812 | 225 |
| BaS | 1m | 0 | 3 | CONVERGED | 0.0000 | 0.367 | 66.361 | 3.213 | 225 |
| BaS | 5m | 0 | 3 | CONVERGED | 0.0000 | 0.452 | 66.460 | 3.215 | 225 |
| BaS | nequip_s | 0 | 0 | CONVERGED_INITIAL | 0.0000 | 0.399 | 64.647 | 3.185 | 225 |
| Ag2S2 | 1m | 36 | 41 | CONVERGED | 0.0141 | 0.113 | 89.294 | 2.171 | 8 |
| Ag2S2 | 5m | 46 | 26 | CONVERGED | 0.0188 | 0.205 | 86.746 | 2.159 | 8 |
| Ag2S2 | nequip_s | 16 | 27 | CONVERGED | 0.0117 | 0.133 | 83.299 | 2.133 | 8 |

5M 的实质收益随指标变化。Si 的同 PBE 几何应力最大误差由 1M 的 0.262 降至 0.051 GPa。NaCl 与 BaS 的同状态应力误差由 0.052、0.426 升至 0.072、0.570 GPa。BaS 的 PBE 终态体积偏差 1M 更小。Ag₂S₂ 联合步骤从 41 降到 26，固定胞步骤从 36 升到 46。Ag₂S₂ 缺 PBE 终态，数值差异无需假定哪一势更准。

[逐轨迹](../relaxation/summary.csv) · [三类势同几何配对力](../dft_comparison/force_comparison.csv) · [配位/晶格配对](../dft_comparison/geometry_comparison.csv)

每原子的首配位壳按最近距离的 1.10 倍定义，统计所有周期像，涵盖 Si–Si、Na–Cl、Ba–S 的配位与距离，以及 Ag₂S₂ 两种元素的邻居组成。 [配位逐项](../dft_comparison/coordination_summary.csv)
