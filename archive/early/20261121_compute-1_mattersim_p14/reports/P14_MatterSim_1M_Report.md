# MatterSim 1M 64 结构配对

| 阶段 | 通过 | 分母 | Wilson 95% | 达步数上限 | 跳过 | 硬异常 | P95 秒 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 单点 | 64 | 64 | — | 0 | 0 | 0 | 0.23 |
| 固定晶胞 | 56 | 64 | 77.2% / 93.5% | 6 | 0 | 2 | 8.85 |
| 联合 | 53 | 64 | 71.8% / 90.1% | 8 | 2 | 1 | 8.03 |

固定晶胞的通过标准为最大原子力 ≤0.02 eV/Å。联合另要求应力张量最大绝对分量 ≤0.5 GPa。统一使用 FIRE 最多 150 步，固定与联合都由同一原始结构开始。收敛分母保留原始 64。几何门 A–D 为硬停止。保留的中间或最后安全结构只用于诊断。





[单点原始张量](../single_point) · [弛豫和步骤日志](../relaxation) · [几何总表](../geometry/geometry_metrics.csv) · [模型锁](../audit/model_lock.json) · [PBE 力和应力](../geometry/pbe_control_errors.csv) · [1M／5M 收敛翻转](../disagreement/5m_convergence_flips.csv)
