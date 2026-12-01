# PGCD P3 执行摘要

**STOP 于第 3 步周期秩策略准入。** 在 415-token 条件下，正的全域精确秩目标 (r^*=1,2,3) 都会剪掉一条官方严格接受的秩 0 完成路径。统一规则将秩目标设为 0 后，P2 的 A2/A0、A3/A1 屏蔽逻辑分别等价。现有条件数据没有通过其它非预言式秩目标的准入。 [具体反例和范围](reports/Prefix_Safety_Report.md)

| 阶段 | 结果 |
| --- | --- |
| 1 资源 | compute-1 宿主只读确认 GPU 3 空闲，UUID 2039727b，GPU 4 未访问 |
| 2 固定数据／词表 | PASS，1,903／238／238，183／415 |
| 3 策略 | STOP，正硬秩导致误剪，零目标失去因子差异 |
| 4–12 | BLOCKED，未训练、未启用 CUDA 上下文、未生成、未重建或评价 |

CPU 已验证共享 EOS/PAD 的训练 loss 测试。P0/P1/P2 原清单复核通过。 [训练](reports/Baseline_Training_Report.md) · [四臂状态](reports/Four_Arm_Results.md) · [统计](reports/Statistical_Analysis.md) · [最终结论](reports/GO_STOP_Decision.md) · [封存清单](FILES_SHA256SUMS)
