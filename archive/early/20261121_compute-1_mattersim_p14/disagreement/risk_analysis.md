# 模型分歧、人为风险阈值和分层差异

相同状态上的力向量 RMSE 用每原子三分量平方和取均方，单位 eV/Å。应力用 3×3 分量 RMSE，单位 GPa。归一分歧分数为 hypot(F_RMSE/0.10, S_RMSE/0.50)。双收敛终态再看体积、RMSD、配位和 StructureMatcher。训练来源可能交叠，势间分歧衡量风险。绝对能量没有进入分数。

| 1M 结果 | 高分歧 | 低分歧 | Fisher 双侧 p |
| --- | --- | --- | --- |
| hard | 1/16 | 1/16 | 1.0000 |
| cell_fail | 6/16 | 1/16 | 0.0829 |
| flag_fghi | 11/16 | 8/16 | 0.4725 |

| 势对 | 结构 | 材料 | 层 | 力 RMSE | 应力 RMSE | 左联合 | 右联合 | 合格终态风险 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1m–5m | strict_02203 | Tl2C | high_disagreement | 0.512 | 1.054 | CONVERGED | CONVERGED | — |
| 1m–5m | strict_00449 | Cs3Br7 | high_disagreement | 0.544 | 0.310 | CONVERGED | CONVERGED | 是 |
| 1m–5m | strict_02106 | Ta8N5 | high_disagreement | 0.401 | 1.678 | CONVERGED | CONVERGED | 是 |
| 1m–5m | strict_00182 | BeN | high_disagreement | 0.450 | 0.819 | CONVERGED | CONVERGED | — |
| 1m–5m | strict_01623 | Na2SnH5Br3 | complex_1 | 0.458 | 0.318 | SKIPPED | SKIPPED | — |
| 1m–nequip_s | strict_00449 | Cs3Br7 | high_disagreement | 2.617 | 1.152 | CONVERGED | CONVERGED | 是 |
| 1m–nequip_s | strict_00182 | BeN | high_disagreement | 1.344 | 6.625 | CONVERGED | CONVERGED | 是 |
| 1m–nequip_s | strict_02408 | ZrPd3O4 | high_disagreement | 1.135 | 6.601 | CONVERGED | CONVERGED | 是 |
| 1m–nequip_s | strict_02106 | Ta8N5 | high_disagreement | 0.690 | 4.959 | CONVERGED | CONVERGED | 是 |
| 1m–nequip_s | strict_00816 | K2Rb2(NO)3 | high_disagreement | 0.975 | 0.679 | STEP_CAP | STEP_CAP | — |
| 5m–nequip_s | strict_00449 | Cs3Br7 | high_disagreement | 2.902 | 1.384 | CONVERGED | CONVERGED | 是 |
| 5m–nequip_s | strict_00182 | BeN | high_disagreement | 1.121 | 6.392 | CONVERGED | CONVERGED | 是 |
| 5m–nequip_s | strict_02408 | ZrPd3O4 | high_disagreement | 1.040 | 6.467 | CONVERGED | CONVERGED | 是 |
| 5m–nequip_s | strict_01936 | Rb6AgPbO6 | high_disagreement | 0.896 | 0.750 | CONVERGED | STEP_CAP | — |
| 5m–nequip_s | strict_02106 | Ta8N5 | high_disagreement | 0.460 | 3.798 | CONVERGED | CONVERGED | 是 |

| 势对 | 分层 | n | 分数中位 | 力 RMSE 中位 | 应力 RMSE 中位 |
| --- | --- | --- | --- | --- | --- |
| 1m–5m | 少见优先层 | 8 | 1.849 | 0.183 | 0.194 |
| 1m–5m | 其余层 | 56 | 1.814 | 0.161 | 0.219 |
| 1m–nequip_s | 少见优先层 | 8 | 3.828 | 0.355 | 0.776 |
| 1m–nequip_s | 其余层 | 56 | 3.009 | 0.293 | 0.591 |
| 5m–nequip_s | 少见优先层 | 8 | 3.781 | 0.309 | 0.789 |
| 5m–nequip_s | 其余层 | 56 | 3.644 | 0.342 | 0.626 |

以下是两种 MatterSim 都与 OAM-S 高单点分歧或共同触发终态风险的描述性示例。归一分数 5 仅作表排序后容易阅读的展示切点。

| 结构 | 材料 | 1M vs S | 5M vs S | 1M 终态风险 | 5M 终态风险 |
| --- | --- | --- | --- | --- | --- |
| strict_00014 | AgP2H4O3 | 7.444 | 7.247 | — | — |
| strict_00182 | BeN | 18.874 | 17.005 | True | True |
| strict_00449 | Cs3Br7 | 26.273 | 29.154 | True | True |
| strict_00505 | CsAgF3 | 5.986 | 6.174 | True | True |
| strict_00639 | DyPO2 | 7.995 | 7.473 | True | True |
| strict_00816 | K2Rb2(NO)3 | 9.843 | 8.695 | — | — |
| strict_01388 | LiCrO2 | 6.565 | 6.831 | True | True |
| strict_01559 | Mn3O7 | 8.898 | 8.854 | — | — |
| strict_01582 | MnO2 | 6.713 | 7.161 | True | — |
| strict_01608 | Na2Cu3Si7O8 | 7.712 | 7.378 | — | — |
| strict_01820 | PbO2 | 5.872 | 6.132 | — | — |
| strict_01936 | Rb6AgPbO6 | 7.490 | 9.088 | — | — |
| strict_01985 | Si2O3 | 8.610 | 7.177 | True | True |
| strict_02106 | Ta8N5 | 12.084 | 8.880 | True | True |
| strict_02408 | ZrPd3O4 | 17.408 | 16.600 | True | True |
| strict_00738 | K(AgCl2)3 | 1.575 | 1.528 | True | True |
| strict_00849 | K3AsCl6 | 1.520 | 1.302 | True | True |
| strict_01056 | La7Te9 | 1.462 | 1.707 | True | True |
| strict_00067 | Ba2CuO4 | 4.210 | 4.248 | True | True |
| strict_00792 | K2MoWCl6 | 5.201 | 5.172 | False | False |
| strict_01129 | Li14Sb2Te3 | 2.238 | 1.838 | True | True |
| strict_01291 | Li4VFe(SbS4)2 | 4.310 | 4.006 | True | True |
| strict_01363 | Li9CoO5 | 3.003 | 2.622 | True | True |
| strict_00890 | K4AsSe5 | 2.661 | 2.380 | True | True |
| strict_00977 | KLaTe6 | 3.883 | 4.224 | True | True |
| strict_01959 | RbUO4 | 5.178 | 5.017 | — | — |
| strict_01597 | Na(ZrSe2)2 | 2.147 | 2.206 | True | True |
| strict_01753 | NaS | 2.130 | 2.644 | True | True |
| strict_02074 | SrBiO3 | 5.415 | 5.017 | — | — |
| strict_01216 | Li3Br7 | 2.714 | 2.383 | True | True |

高低分歧组的事件检查为探索性，三个 p 值未经校正，样本在同一档案内预先富集。建议用分歧、1M 收敛和风险码联合路由。当前不能按元素从单个高风险案例推出元素造成误差。

[全部配对](model_disagreement.csv) · [高低组事件](high_low_tests.csv) · [路由标签](routing_labels.csv)
