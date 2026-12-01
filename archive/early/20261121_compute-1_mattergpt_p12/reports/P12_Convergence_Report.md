# 固定阈值的收敛检查

基准与加密截断以及相邻 k 网格在同一输入几何比较。每例终态晶格参数来自自由晶胞 BFGS。
绝对差门槛为 0.010 eV/atom、0.020 eV/Å、0.5 GPa、0.05 eV。终态同时核查最大力、最大绝对应力与周期距离。
最终谱为两套更密 NSCF 均匀网格。代表性 Si 路径和加权 Gaussian DOS 用于检查，不给实验光学隙或完整布里渊区数学严格界。
两次 Si 同输入 SCF 的复跑身份可由基准和主流程日志回查。收敛数值保留全量。

| 结构 | cutoff | k 网格 | 终态力/应力 | NSCF 隙 | 异常 |
|---|---|---|---|---|---|
| Si | 通过 | 通过 | 通过 | 通过 |  |
| NaCl | 通过 | 通过 | 通过 | 通过 |  |
| BaS | 通过 | 通过 | 通过 | 通过 |  |
| AgS | 未测 | 未测 | 未通过 | 未通过 | RuntimeError('DFT job failed: AgS_cutoff_120') |

[cutoff 配对](../convergence/Cutoff_Convergence.csv) · [k 点和谱](../convergence/Kpoint_Convergence.csv) · [全部 SCF](../convergence/SCF_Convergence.csv) · [合同](../audit/technical_contract.md)
补充检查从已弛豫的晶格降低到预先比较中过关的低 cutoff，记录同一局部起点的晶格变化。 [晶格敏感性](../convergence/Cutoff_Lattice_Sensitivity.csv)
